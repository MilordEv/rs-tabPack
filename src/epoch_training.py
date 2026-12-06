"""Controlled execution experiment: packed minibatches or one model's epoch at a time.

Both modes use the same initialization, per-model permutation/dropout streams,
common padding bounds, optimizer math and epoch-boundary selection. Sequential
training deliberately keeps padded singleton models, rather than compact MLPs:
this isolates execution order, not a simultaneous change of tensor geometry.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time

import torch
from torch import nn

from own_training import _sync, train_own
from tabpack_own import PackedMLP, PackedMuonAdamW


def _tensor_digest(values):
    digest = hashlib.sha256()
    for value in values:
        value = value.detach().cpu().contiguous()
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class _EpochModel(nn.Module):
    """Expose the same checkpoint interface for a pack and singleton models."""

    def __init__(self, models, generators, *, packed):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.generators = generators
        self.packed = packed
        self.shape_bounds = copy.deepcopy(models[0].shape_bounds)
        self.hyperparameters = [hp for model in models for hp in model.hyperparameters]

    def forward(self, features):
        if self.packed:
            generators = self.generators if self.training else None
            return self.models[0](features, dropout_generators=generators)
        return torch.cat([model(features) for model in self.models], dim=0)

    def export_member(self, index):
        return (
            self.models[0].export_member(index)
            if self.packed
            else self.models[index].export_member(0)
        )

    def parameter_count(self, *, logical=True):
        return sum(model.parameter_count(logical=logical) for model in self.models)


class _EpochEngine:
    def __init__(self, initial_model, hyperparameters, muon_dtype, *, seed, execution):
        self.execution = execution
        self.ids = list(range(initial_model.n_models))
        self.initial_hash = _tensor_digest(initial_model.state_dict().values())
        self.bounds = copy.deepcopy(initial_model.shape_bounds)
        self.steps = {model_id: 0 for model_id in self.ids}
        self.epoch_orders = []
        self.epoch_seconds = []
        self.epoch_memory = []
        device = next(initial_model.parameters()).device
        # Keep permutations and dropout separate: the number of hidden layers or
        # batches cannot silently change the next epoch's data order.
        self.seeds = {
            model_id: {
                'permutation': (int(seed) + 1_000_003 * (model_id + 1)) % (2**63 - 1),
                'dropout': (int(seed) + 2_000_033 * (model_id + 1)) % (2**63 - 1),
            }
            for model_id in self.ids
        }
        self.permutations = {
            model_id: torch.Generator(device=device).manual_seed(values['permutation'])
            for model_id, values in self.seeds.items()
        }
        self.dropout = {
            model_id: torch.Generator(device=device).manual_seed(values['dropout'])
            for model_id, values in self.seeds.items()
        }
        if execution == 'packed':
            models = [initial_model]
            self.optimizers = [
                PackedMuonAdamW(initial_model, hyperparameters, muon_dtype=muon_dtype)
            ]
        else:
            # subset copies exact padded state; it does not reinitialize a model.
            models = [initial_model.subset([index]) for index in self.ids]
            self.optimizers = [
                PackedMuonAdamW(model, [hp], muon_dtype=muon_dtype)
                for model, hp in zip(models, hyperparameters)
            ]
        self.model = _EpochModel(
            models,
            [self.dropout[i] for i in self.ids],
            packed=execution == 'packed',
        )
        # The shared selection loop never calls this optimizer in custom mode;
        # it is retained as a hook for the original trainer's local variables.
        self.optimizer = self.optimizers

    def train_epoch(self, features, targets, batch_size):
        device = features.device
        _sync(device)
        start = time.perf_counter()
        memory = {}
        if device.type == 'cuda':
            memory.update(
                allocated_at_start=torch.cuda.memory_allocated(device),
                reserved_at_start=torch.cuda.memory_reserved(device),
            )
        self.model.train()
        permutations = [
            torch.randperm(len(features), device=features.device, generator=self.permutations[i])
            for i in self.ids
        ]
        batch_steps = math.ceil(len(features) / batch_size)
        last_losses = []
        if self.execution == 'packed':
            permutation = torch.stack(permutations)
            optimizer = self.optimizers[0]
            for offset in range(0, len(features), batch_size):
                indices = permutation[:, offset : offset + batch_size]
                optimizer.zero_grad(set_to_none=True)
                prediction = self.model(features[indices])
                loss = (prediction - targets[indices]).square().flatten(1).mean(1)
                loss.sum().backward()
                optimizer.step()
            last_losses = loss.detach().unbind()
        else:
            # Model-outer order is essential: finish the entire epoch before
            # advancing to the next model, not just one minibatch per model.
            for local_id, model_id in enumerate(self.ids):
                model, optimizer = self.model.models[local_id], self.optimizers[local_id]
                for offset in range(0, len(features), batch_size):
                    indices = permutations[local_id][offset : offset + batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(
                        features[indices], dropout_generators=[self.dropout[model_id]]
                    )
                    loss = (prediction[0] - targets[indices]).square().mean()
                    loss.backward()
                    optimizer.step()
                last_losses.append(loss.detach())
        for model_id in self.ids:
            self.steps[model_id] += batch_steps
        self.epoch_orders.append(self.ids.copy())
        _sync(device)
        self.epoch_seconds.append(time.perf_counter() - start)
        if device.type == 'cuda':
            # Do not reset counters here: the runner also measures lifecycle
            # peaks, including initialization, validation and checkpointing.
            memory.update(
                allocated_at_end=torch.cuda.memory_allocated(device),
                reserved_at_end=torch.cuda.memory_reserved(device),
                lifecycle_peak_allocated=torch.cuda.max_memory_allocated(device),
                lifecycle_peak_reserved=torch.cuda.max_memory_reserved(device),
            )
        self.epoch_memory.append(memory)
        return torch.stack(list(last_losses)).mean(), batch_steps

    def subset(self, keep):
        if self.execution == 'packed':
            old_model, old_optimizer = self.model.models[0], self.optimizers[0]
            model = old_model.subset(keep)
            self.optimizers = [old_optimizer.subset(keep, model)]
            models = [model]
        else:
            models = [self.model.models[i] for i in keep]
            self.optimizers = [self.optimizers[i] for i in keep]
        self.ids = [self.ids[i] for i in keep]
        self.model = _EpochModel(
            models,
            [self.dropout[i] for i in self.ids],
            packed=self.execution == 'packed',
        )
        self.optimizer = self.optimizers

    def audit(self):
        return {
            'execution': self.execution,
            'shared_padding_bounds': self.bounds,
            'initial_state_sha256': self.initial_hash,
            'model_ids': self.ids.copy(),
            'rng_seeds': copy.deepcopy(self.seeds),
            'random_stream_states_sha256': {
                model_id: _tensor_digest(
                    [self.permutations[model_id].get_state(), self.dropout[model_id].get_state()]
                )
                for model_id in self.seeds
            },
            'optimizer_steps_by_model': self.steps.copy(),
            'epoch_orders': self.epoch_orders.copy(),
            'training_epoch_seconds': self.epoch_seconds.copy(),
            'epoch_memory_observations': copy.deepcopy(self.epoch_memory),
        }


def train_epoch_mode(
    datasets,
    hyperparameters,
    *,
    seed,
    device,
    execution='packed',
    **training_kwargs,
):
    """Train with controlled randomness and the unchanged online selection loop.

    ``packed`` updates all active models in one batched operation per minibatch.
    ``sequential`` finishes each model's full epoch before starting the next one.
    Model validation, checkpoint selection and pruning happen after the full
    epoch in both cases. Floating-point kernels can still produce small differences.
    """
    if execution not in ('packed', 'sequential'):
        raise ValueError('execution must be packed or sequential')
    if torch.device(device).type not in ('cpu', 'cuda'):
        raise ValueError('Controlled generators currently support CPU and CUDA only')

    def factory(model, hps, muon_dtype):
        return _EpochEngine(model, hps, muon_dtype, seed=seed, execution=execution)

    return train_own(
        datasets,
        hyperparameters,
        seed=seed,
        device=device,
        _epoch_engine_factory=factory,
        **training_kwargs,
    )
