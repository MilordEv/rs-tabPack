"""Independent online TabPack training and greedy checkpoint selection.

This module uses ordinary PyTorch and our own model/optimizer. The reference
package is not imported. Test labels are never used during fitting or selection.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import torch
from torch import nn

from tabpack_own import PackedMLP, PackedMuonAdamW


def greedy_ensemble(
    predictions: torch.Tensor, target: torch.Tensor, max_size: int = 32
) -> tuple[list[int], float]:
    """Select checkpoints without replacement; accept only strict improvements."""
    if predictions.ndim != 3 or predictions.shape[1:] != target.shape:
        raise ValueError('Expected predictions [models, objects, outputs] and matching targets')
    if not len(predictions) or max_size < 1:
        raise ValueError('A nonempty candidate pool and positive ensemble size are required')
    if not torch.isfinite(predictions).all() or not torch.isfinite(target).all():
        raise ValueError('Candidate predictions and labels must be finite')
    errors = (predictions - target).square().flatten(1).mean(1)
    first = int(errors.argmin())
    chosen, total = [first], predictions[first].clone()
    best_mse = float(errors[first])
    available = torch.ones(len(predictions), dtype=torch.bool, device=predictions.device)
    available[first] = False
    for size in range(2, min(max_size, len(predictions)) + 1):
        candidate_predictions = (predictions + total[None]) / size
        mse = (candidate_predictions - target).square().flatten(1).mean(1)
        mse = mse.masked_fill(~available, float('inf'))
        index = int(mse.argmin())
        score = float(mse[index])
        if not score < best_mse:
            break
        chosen.append(index)
        available[index] = False
        total.add_(predictions[index])
        best_mse = score
    return chosen, math.sqrt(best_mse)


class EnsemblePredictor(nn.Module):
    """Packed prediction over selected checkpoints, including repeated model IDs."""

    def __init__(self, model_pack):
        super().__init__()
        self.model_pack = model_pack

    def forward(self, x):
        return self.model_pack(x).mean(dim=0)


@dataclass
class Checkpoint:
    model_id: int
    step: int
    hyperparameters: dict
    module: nn.Module
    predictions: torch.Tensor
    validation_rmse: float

    @property
    def key(self):
        return self.model_id, self.step


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


@torch.inference_mode()
def _pack_predictions(model, features, batch_size):
    return torch.cat([model(x) for x in features.split(batch_size)], dim=1)


def train_own(
    datasets: dict,
    hyperparameters: list[dict],
    *,
    seed: int,
    device: torch.device | str,
    width: int | list[int] | None = 384,
    activation: str | list[str] | None = 'relu',
    max_epochs: int | None = None,
    shape_bounds: dict | None = None,
    single: bool = False,
    batch_size: int = 256,
    eval_batch_size: int = 512,
    patience: int = 16,
    ensemble_patience: int = 32,
    max_ensemble_size: int = 32,
    muon_dtype: str = 'bfloat16',
    print_progress: bool = True,
    reset_peak_memory: bool = True,
    _epoch_engine_factory=None,
) -> dict:
    """Train independently initialized models and rebuild the ensemble each epoch.

    Finished base models contribute their individual best checkpoints. Running
    models contribute their current checkpoints; previous ensemble members remain
    eligible. Validation determines both early stopping and ensemble membership.
    """
    device = torch.device(device)
    if single and len(hyperparameters) != 1:
        raise ValueError('The single-network control requires exactly one model')
    if max_epochs is not None and max_epochs < 1:
        raise ValueError('max_epochs must be positive or None')
    if min(batch_size, eval_batch_size, max_ensemble_size) < 1:
        raise ValueError('Batch and ensemble sizes must be positive')
    if patience < 0 or ensemble_patience < 0:
        raise ValueError('Patience must be nonnegative')
    # Deliberately ignore every split except train and validation.
    train = {k: v.to(device) for k, v in datasets['train'].items()}
    val = {k: v.to(device) for k, v in datasets['val'].items()}
    train_features, train_targets, validation_features, validation_targets = (
        train['x_num'],
        train['y'],
        val['x_num'],
        val['y'],
    )
    if train_targets.ndim != 2 or validation_targets.ndim != 2 or train_targets.shape[1] != 1:
        raise ValueError('This experiment expects regression labels [objects, 1]')
    if not all(
        torch.isfinite(t).all()
        for t in (train_features, train_targets, validation_features, validation_targets)
    ):
        raise ValueError('Training and validation tensors must be finite')
    cuda_devices = [device.index or torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        return _fit(
            train_features,
            train_targets,
            validation_features,
            validation_targets,
            copy.deepcopy(hyperparameters),
            device=device,
            width=width,
            activation=activation,
            max_epochs=max_epochs,
            shape_bounds=shape_bounds,
            single=single,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            patience=patience,
            ensemble_patience=ensemble_patience,
            max_ensemble_size=max_ensemble_size,
            muon_dtype=muon_dtype,
            print_progress=print_progress,
            reset_peak_memory=reset_peak_memory,
            epoch_engine_factory=_epoch_engine_factory,
        )


def _fit(
    train_features,
    train_targets,
    validation_features,
    validation_targets,
    hyperparameters,
    *,
    device,
    width,
    activation,
    max_epochs,
    shape_bounds,
    single,
    batch_size,
    eval_batch_size,
    patience,
    ensemble_patience,
    max_ensemble_size,
    muon_dtype,
    print_progress,
    reset_peak_memory,
    epoch_engine_factory=None,
):
    _sync(device)
    start = time.perf_counter()
    if device.type == 'cuda' and reset_peak_memory:
        torch.cuda.reset_peak_memory_stats(device)
    model = PackedMLP(
        hyperparameters,
        n_features=train_features.shape[1],
        d_out=1,
        width=width,
        activation=activation,
        shape_bounds=shape_bounds,
    ).to(device)
    engine = None
    if epoch_engine_factory is None:
        optimizer = PackedMuonAdamW(model, hyperparameters, muon_dtype=muon_dtype)
    else:
        engine = epoch_engine_factory(model, hyperparameters, muon_dtype)
        model, optimizer = engine.model, engine.optimizer
    original_bounds = copy.deepcopy(model.shape_bounds)
    total_parameter_count = model.parameter_count(logical=True)
    normalized_hp = copy.deepcopy(model.hyperparameters)
    original_ids = list(range(len(hyperparameters)))
    # IDs stay tied to the initial HP pool when finished models leave the pack.
    model_steps = {i: 0 for i in original_ids}
    bad_epochs = {i: 0 for i in original_ids}
    best_base: dict[int, Checkpoint] = {}
    finished: dict[int, Checkpoint] = {}
    ensemble: list[Checkpoint] = []
    best_ensemble_rmse, bad_ensemble_epochs = float('inf'), 0
    history, model_history = [], []
    train_steps, epoch = 0, 0

    def capture(local_id, prediction, score):
        model_id = original_ids[local_id]
        # Exporting a checkpoint must not change subsequent dropout/batch RNGs.
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
            member = model.export_member(local_id).cpu().eval()
        member.requires_grad_(False)
        return Checkpoint(
            model_id,
            model_steps[model_id],
            copy.deepcopy(normalized_hp[model_id]),
            member,
            prediction.detach().cpu().clone(),
            score,
        )

    while original_ids and (max_epochs is None or epoch < max_epochs):
        epoch += 1
        if engine is not None:
            last_loss, steps = engine.train_epoch(train_features, train_targets, batch_size)
            train_steps += steps
            for model_id in original_ids:
                model_steps[model_id] += steps
        else:
            # Each member gets its own permutation; losses are summed across members.
            model.train()
            permutations = torch.stack(
                [torch.randperm(len(train_features), device=device) for _ in original_ids]
            )
            last_loss = None
            for offset in range(0, len(train_features), batch_size):
                indices = permutations[:, offset : offset + batch_size]
                optimizer.zero_grad(set_to_none=True)
                prediction = model(train_features[indices])
                per_model_loss = (prediction - train_targets[indices]).square().flatten(1).mean(1)
                if device.type != 'cuda' and not torch.isfinite(per_model_loss).all():
                    raise ArithmeticError('Non-finite training loss in our implementation')
                per_model_loss.sum().backward()
                optimizer.step()
                train_steps += 1
                for model_id in original_ids:
                    model_steps[model_id] += 1
                last_loss = per_model_loss.detach().mean()
        model.eval()
        with torch.inference_mode():
            current = _pack_predictions(model, validation_features, eval_batch_size)
            scores = (current - validation_targets).square().flatten(1).mean(1).sqrt().tolist()
        if not all(math.isfinite(s) for s in scores):
            raise ArithmeticError('Non-finite validation error in our implementation')
        last_loss = float(last_loss)
        if not math.isfinite(last_loss):
            raise ArithmeticError('Non-finite training loss in our implementation')
        # Individual early stopping keeps the best checkpoint of each base MLP.
        current_records = {}
        for local_id, (model_id, score) in enumerate(zip(original_ids, scores)):
            if model_id not in best_base or score < best_base[model_id].validation_rmse:
                best_base[model_id] = capture(local_id, current[local_id], score)
                current_records[model_id] = best_base[model_id]
                bad_epochs[model_id] = 0
            else:
                bad_epochs[model_id] += 1
        stop_local = [
            i
            for i, model_id in enumerate(original_ids)
            if bad_epochs[model_id] > patience or (max_epochs is not None and epoch >= max_epochs)
        ]
        for i in stop_local:
            model_id = original_ids[i]
            finished[model_id] = best_base[model_id]
        model_history.append(
            {
                'epoch': epoch,
                'training_steps': train_steps,
                'ids': original_ids.copy(),
                'validation_rmse': scores,
                'mean_training_loss': last_loss,
            }
        )
        if single:
            ensemble = [best_base[0]]
            best_ensemble_rmse = ensemble[0].validation_rmse
        else:
            # Keep previous ensemble checkpoints eligible alongside current models.
            # A member is identified by both its initial model ID and training step.
            records, predictions, unique = [], [], set()
            for record in [*ensemble, *finished.values()]:
                if record.key not in unique:
                    unique.add(record.key)
                    records.append(record)
                    predictions.append(record.predictions.to(device))
            stopped = set(stop_local)
            for local_id, model_id in enumerate(original_ids):
                if local_id not in stopped:
                    key = (model_id, model_steps[model_id])
                    if key not in unique:
                        unique.add(key)
                        records.append((local_id, model_id))
                        predictions.append(current[local_id])
            candidate_predictions = torch.stack(predictions)
            chosen, proposed_rmse = greedy_ensemble(
                candidate_predictions, validation_targets, max_ensemble_size
            )
            if proposed_rmse < best_ensemble_rmse:
                proposed_ensemble = []
                for index in chosen:
                    item = records[index]
                    if isinstance(item, Checkpoint):
                        record = item
                    else:
                        local_id, model_id = item
                        record = current_records.get(model_id)
                        if record is None:
                            record = capture(local_id, current[local_id], scores[local_id])
                            current_records[model_id] = record
                    proposed_ensemble.append(record)
                ensemble = proposed_ensemble
                best_ensemble_rmse, bad_ensemble_epochs = proposed_rmse, 0
                history.append(
                    {
                        'epoch': epoch,
                        'training_steps': train_steps,
                        'validation_rmse': best_ensemble_rmse,
                        'members': [{'id': c.model_id, 'step': c.step} for c in ensemble],
                    }
                )
            else:
                bad_ensemble_epochs += 1
        if print_progress:
            print(
                f'Своя реализация: эпоха {epoch}, моделей {len(original_ids)}, '
                f'ошибка ансамбля {best_ensemble_rmse:.6f}',
                flush=True,
            )
        if not single and bad_ensemble_epochs > ensemble_patience:
            break
        keep = [i for i in range(len(original_ids)) if i not in set(stop_local)]
        if not keep:
            break
        if len(keep) != len(original_ids):
            # Shrink weights and optimizer state together, preserving padding bounds.
            if engine is None:
                old_optimizer = optimizer
                model = model.subset(keep)
                optimizer = old_optimizer.subset(keep, model)
                del old_optimizer
            else:
                engine.subset(keep)
                model, optimizer = engine.model, engine.optimizer
            original_ids = [original_ids[i] for i in keep]

    if not ensemble:
        raise ArithmeticError('Training did not produce a valid ensemble')
    if single:
        predictor = copy.deepcopy(ensemble[0].module).eval()
    else:
        pack = PackedMLP.from_members([c.module for c in ensemble], shape_bounds=original_bounds)
        predictor = EnsemblePredictor(pack).eval()
    predictor.requires_grad_(False)
    final_parameter_count = sum(sum(p.numel() for p in c.module.parameters()) for c in ensemble)
    selected_hp = [copy.deepcopy(c.hyperparameters) for c in ensemble]
    _sync(device)
    elapsed = time.perf_counter() - start
    result = {
        'predictor': predictor,
        'selected_hyperparameters': selected_hp,
        'shape_bounds': original_bounds,
        'selected_indices': [c.model_id for c in ensemble],
        'member_steps': [c.step for c in ensemble],
        'history': history,
        'model_history': model_history,
        'train_steps': train_steps,
        'n_epochs': epoch,
        'parameter_count': total_parameter_count,
        'final_parameter_count': final_parameter_count,
        'train_seconds': elapsed,
        'validation_rmse': best_ensemble_rmse,
        'muon_dtype': muon_dtype,
        'single': single,
        'peak_memory': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'peak_memory_reserved': (
            torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None
        ),
    }
    if engine is not None:
        result['execution_audit'] = engine.audit()
    return result
