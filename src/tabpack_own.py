"""Independent PyTorch implementation of packed tabular MLPs and their optimizer.

This is an implementation with reference-code access, not a clean-room reproduction.
No TabPackage objects are used at runtime. The default numerical recipe follows the
published package: padded model packs, cosine embeddings and Muon + AdamW.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _per_member(value, n: int, name: str) -> list:
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f'{name} must have one entry per model')
        return list(value)
    return [value] * n


def _indices(indices, n: int, device) -> Tensor:
    index = torch.as_tensor(indices, device=device)
    if index.ndim != 1 or index.numel() == 0 or index.dtype not in (torch.int32, torch.int64):
        raise ValueError('indices must be a nonempty one-dimensional integer sequence')
    index = index.long()
    if not ((index >= 0) & (index < n)).all().item():
        raise IndexError('A model index is out of range')
    return index


def _activation_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError('activation must be a string')
    name = name.lower().replace('-', '_')
    if name not in {'relu', 'gelu', 'silu', 'tanh', 'leaky_relu', 'elu', 'sigmoid', 'identity'}:
        raise ValueError(f'Unsupported activation: {name}')
    return name


def _activate(x: Tensor, name: str) -> Tensor:
    if name == 'identity':
        return x
    if name == 'tanh':
        return torch.tanh(x)
    if name == 'sigmoid':
        return torch.sigmoid(x)
    return getattr(F, name)(x)


class CosineEmbeddings(nn.Module):
    """Compact single-model embedding; the first coordinate is the raw feature."""

    def __init__(self, n_features: int, d_embedding: int, init_scale: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_embedding - 1))
        self.bias = nn.Parameter(torch.zeros_like(self.weight))
        self.affine_weight = nn.Parameter(torch.zeros(n_features, d_embedding))
        self.affine_bias = nn.Parameter(torch.zeros_like(self.affine_weight))
        nn.init.trunc_normal_(self.weight, a=-3.0, b=3.0)
        with torch.no_grad():
            self.weight.mul_(init_scale)

    def forward(self, x: Tensor) -> Tensor:
        phase = torch.addcmul(2 * math.pi * self.bias, 2 * math.pi * self.weight, x[..., None])
        features = torch.cat((x[..., None], torch.cos(phase)), dim=-1)
        return torch.addcmul(self.affine_bias, self.affine_weight, features).flatten(-2)


class _PackedEmbeddings(nn.Module):
    def __init__(self, specs: list[dict], n_features: int, max_dim: int):
        super().__init__()
        n = len(specs)
        self.weight = nn.Parameter(torch.empty(n, n_features, max_dim - 1))
        self.bias = nn.Parameter(torch.zeros_like(self.weight))
        self.affine_weight = nn.Parameter(torch.zeros(n, n_features, max_dim))
        self.affine_bias = nn.Parameter(torch.zeros_like(self.affine_weight))
        dims = torch.tensor([s['d_embedding'] for s in specs])
        self.register_buffer(
            'coordinate_mask', (torch.arange(max_dim)[None, :] < dims[:, None])[:, None, :]
        )
        self.register_buffer('init_scales', torch.tensor([s['init_scale'] for s in specs]))
        nn.init.trunc_normal_(self.weight, a=-3.0, b=3.0)
        with torch.no_grad():
            self.weight.mul_(self.init_scales[:, None, None])

    def forward(self, x: Tensor) -> Tensor:
        phase = torch.addcmul(
            2 * math.pi * self.bias[:, None], 2 * math.pi * self.weight[:, None], x[..., None]
        )
        values = torch.cat((x[..., None], torch.cos(phase)), dim=-1)
        scale = self.affine_weight * self.coordinate_mask
        shift = self.affine_bias * self.coordinate_mask
        return torch.addcmul(shift[:, None], scale[:, None], values).flatten(-2)


class _PackedLinear(nn.Module):
    def __init__(self, inputs: list[int], outputs: list[int], max_in: int, max_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(len(inputs), max_out, max_in))
        self.bias = nn.Parameter(torch.empty(len(inputs), max_out))
        self.register_buffer('input_sizes', torch.tensor(inputs, dtype=torch.int64))
        self.register_buffer('output_sizes', torch.tensor(outputs, dtype=torch.int64))
        self.register_buffer(
            'output_mask', (torch.arange(max_out)[None] < self.output_sizes[:, None])[:, None]
        )
        with torch.no_grad():
            scale = self.input_sizes.to(self.weight.dtype).rsqrt()
            for parameter in (self.weight, self.bias):
                view = scale.view(-1, *([1] * (parameter.ndim - 1)))
                parameter.copy_(
                    torch.lerp(
                        -view.expand_as(parameter),
                        view.expand_as(parameter),
                        torch.rand_like(parameter),
                    )
                )

    def forward(self, x: Tensor) -> Tensor:
        return torch.baddbmm(self.bias[:, None], x, self.weight.mT) * self.output_mask


class _MemberMLP(nn.Module):
    """A compact, independently trainable MLP exported from a pack."""

    def __init__(self, spec: dict, hyperparameters: dict, n_features: int, d_out: int):
        super().__init__()
        self.spec = copy.deepcopy(spec)
        self.hyperparameters = copy.deepcopy(hyperparameters)
        self.n_features, self.d_out = n_features, d_out
        dim, width = spec['d_embedding'], spec['width']
        self.embeddings = CosineEmbeddings(n_features, dim, spec['init_scale']) if dim else None
        first_in = n_features * dim if dim else n_features
        self.blocks = nn.ModuleList(
            [nn.Linear(first_in if i == 0 else width, width) for i in range(spec['n_blocks'])]
        )
        self.head = nn.Linear(width, d_out)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[-1] != self.n_features:
            raise ValueError('A single model expects [batch, n_features]')
        if self.embeddings is not None:
            x = self.embeddings(x)
        for block in self.blocks:
            x = F.dropout(
                _activate(block(x), self.spec['activation']),
                p=self.spec['dropout'],
                training=self.training,
            )
        return self.head(x)


class PackedMLP(nn.Module):
    """Many independent heterogeneous MLPs evaluated by batched matrix products.

    ``width=None`` and ``activation=None`` read their values from each HP dictionary;
    explicit arguments override those values. Shared inputs have shape [B,F], and
    independent training batches have shape [M,B,F]. Both produce [M,B,d_out].
    """

    def __init__(
        self,
        hyperparameters: list[dict],
        *,
        n_features: int,
        d_out: int = 1,
        width: int | list[int] | None = 384,
        activation: str | list[str] | None = 'relu',
        shape_bounds: dict | None = None,
    ):
        super().__init__()
        if not hyperparameters:
            raise ValueError('At least one model is required')
        self.n_models = len(hyperparameters)
        self.n_features = _positive_int(n_features, 'n_features')
        self.d_out = _positive_int(d_out, 'd_out')
        widths = _per_member(width, self.n_models, 'width')
        activations = _per_member(activation, self.n_models, 'activation')
        self.specs, self.hyperparameters = [], copy.deepcopy(hyperparameters)
        for i, hp in enumerate(self.hyperparameters):
            config = hp.setdefault('model', {})
            embedding = config.get('numerical_embeddings')
            dim = (
                _positive_int(embedding['d_embedding'], 'd_embedding')
                if embedding is not None
                else 0
            )
            scale = float(embedding['init_scale']) if embedding is not None else 0.0
            dropout = float(config.get('dropout', 0.0))
            if not math.isfinite(scale) or (dim and scale <= 0):
                raise ValueError('Embedding init_scale must be finite and positive')
            if not math.isfinite(dropout) or not 0 <= dropout < 1:
                raise ValueError('dropout must be in [0,1)')
            member_width = _positive_int(
                config.get('d_block', 384) if widths[i] is None else widths[i], 'width'
            )
            act = _activation_name(
                config.get('activation', 'relu') if activations[i] is None else activations[i]
            )
            self.specs.append(
                {
                    'n_blocks': _positive_int(config.get('n_blocks', 1), 'n_blocks'),
                    'width': member_width,
                    'dropout': dropout,
                    'd_embedding': dim,
                    'init_scale': scale,
                    'activation': act,
                }
            )
            config['d_block'], config['activation'] = member_width, act
        has_embeddings = [s['d_embedding'] > 0 for s in self.specs]
        if any(has_embeddings) and not all(has_embeddings):
            raise ValueError('A pack cannot mix models with and without feature embeddings')
        required = {
            'n_blocks': max(s['n_blocks'] for s in self.specs),
            'width': max(s['width'] for s in self.specs),
            'd_embedding': max(s['d_embedding'] for s in self.specs),
        }
        self.shape_bounds = required | ({} if shape_bounds is None else copy.deepcopy(shape_bounds))
        if set(self.shape_bounds) != set(required):
            raise ValueError('shape_bounds keys must be n_blocks, width and d_embedding')
        for key, minimum in required.items():
            bound = self.shape_bounds[key]
            if isinstance(bound, bool) or not isinstance(bound, int) or bound < minimum:
                raise ValueError(f'shape_bounds[{key}] is smaller than a model requires')
        depth, max_width, max_dim = (
            self.shape_bounds[k] for k in ('n_blocks', 'width', 'd_embedding')
        )
        self.embeddings = (
            _PackedEmbeddings(self.specs, n_features, max_dim) if all(has_embeddings) else None
        )
        inputs = [
            n_features * s['d_embedding'] if s['d_embedding'] else n_features for s in self.specs
        ]
        member_widths = [s['width'] for s in self.specs]
        first_max_in = n_features * max_dim if self.embeddings is not None else n_features
        self.blocks = nn.ModuleList(
            [
                _PackedLinear(
                    inputs if i == 0 else member_widths,
                    member_widths,
                    first_max_in if i == 0 else max_width,
                    max_width,
                )
                for i in range(depth)
            ]
        )
        self.head = _PackedLinear(member_widths, [d_out] * self.n_models, max_width, d_out)
        self.register_buffer(
            'depths', torch.tensor([s['n_blocks'] for s in self.specs], dtype=torch.int64)
        )
        self.register_buffer(
            'keep_probabilities',
            torch.tensor([1.0 - s['dropout'] for s in self.specs])[:, None, None],
        )
        self._activation_groups = [
            (name, tuple(i for i, spec in enumerate(self.specs) if spec['activation'] == name))
            for name in dict.fromkeys(s['activation'] for s in self.specs)
        ]

    def forward(self, x: Tensor, *, dropout_generators=None) -> Tensor:
        if dropout_generators is not None and len(dropout_generators) != self.n_models:
            raise ValueError('Provide one dropout generator per model')
        if x.ndim == 2:
            x = x.unsqueeze(0).expand(self.n_models, -1, -1)
        if x.ndim != 3 or x.shape[0] != self.n_models or x.shape[-1] != self.n_features:
            raise ValueError('Expected [batch, features] or [n_models, batch, features]')
        if self.embeddings is not None:
            x = self.embeddings(x)
        for layer, block in enumerate(self.blocks):
            output = block(x)
            if len(self._activation_groups) == 1:
                output = _activate(output, self._activation_groups[0][0])
            else:
                activated = torch.empty_like(output)
                for name, members in self._activation_groups:
                    index = torch.tensor(members, device=x.device)
                    activated = activated.index_copy(
                        0, index, _activate(output.index_select(0, index), name)
                    )
                output = activated
            # Re-mask after activation: sigmoid, for example, maps padded zeros to 0.5.
            output = output * block.output_mask
            if self.training:
                keep = self.keep_probabilities
                if dropout_generators is None:
                    output = (
                        output * torch.empty_like(output).bernoulli_(keep.expand_as(output)) / keep
                    )
                else:
                    # Independent streams make execution order irrelevant to dropout.
                    mask = torch.stack(
                        [
                            torch.empty_like(output[i]).bernoulli_(
                                keep[i].expand_as(output[i]), generator=generator
                            )
                            for i, generator in enumerate(dropout_generators)
                        ]
                    )
                    output = output * mask / keep
            x = (
                output
                if layer == 0
                else torch.where((self.depths > layer)[:, None, None], output, x)
            )
        return self.head(x)

    def parameter_count(self, i: int | None = None, logical: bool = True) -> int:
        """Count useful model parameters, or allocated padded tensors if requested."""
        if i is not None and not 0 <= i < self.n_models:
            raise IndexError('A model index is out of range')
        if not logical:
            total = sum(p.numel() for p in self.parameters())
            return total if i is None else total // self.n_models
        specs = self.specs if i is None else [self.specs[i]]
        total = 0
        for spec in specs:
            depth, width, dim = (spec[k] for k in ('n_blocks', 'width', 'd_embedding'))
            inputs = self.n_features * dim if dim else self.n_features
            total += self.n_features * (4 * dim - 2) if dim else 0
            total += width * inputs + width + (depth - 1) * (width * width + width)
            total += self.d_out * (width + 1)
        return total

    def _first_input_indices(self, spec: dict, device) -> Tensor:
        if self.embeddings is None:
            return torch.arange(self.n_features, device=device)
        dim, max_dim = spec['d_embedding'], self.shape_bounds['d_embedding']
        return (
            torch.arange(self.n_features, device=device)[:, None] * max_dim
            + torch.arange(dim, device=device)[None]
        ).flatten()

    @torch.no_grad()
    def export_member(self, i: int) -> nn.Module:
        if not 0 <= i < self.n_models:
            raise IndexError('A model index is out of range')
        spec = self.specs[i]
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            member = _MemberMLP(spec, self.hyperparameters[i], self.n_features, self.d_out)
        member.to(self.head.weight)
        if member.embeddings is not None:
            dim = spec['d_embedding']
            for name in ('weight', 'bias'):
                getattr(member.embeddings, name).copy_(
                    getattr(self.embeddings, name)[i, :, : dim - 1]
                )
            for name in ('affine_weight', 'affine_bias'):
                getattr(member.embeddings, name).copy_(getattr(self.embeddings, name)[i, :, :dim])
        width = spec['width']
        inputs = self._first_input_indices(spec, self.head.weight.device)
        for layer, block in enumerate(member.blocks):
            source = self.blocks[layer]
            weight = source.weight[i, :width]
            block.weight.copy_(weight.index_select(1, inputs) if layer == 0 else weight[:, :width])
            block.bias.copy_(source.bias[i, :width])
        member.head.weight.copy_(self.head.weight[i, :, :width])
        member.head.bias.copy_(self.head.bias[i])
        return member.train(self.training)

    @torch.no_grad()
    def load_member(self, i: int, member: nn.Module) -> None:
        if not 0 <= i < self.n_models:
            raise IndexError('A model index is out of range')
        if (
            member.spec != self.specs[i]
            or member.n_features != self.n_features
            or member.d_out != self.d_out
        ):
            raise ValueError('The exported model does not match the destination specification')
        for parameter in self.parameters():
            parameter[i].zero_()
        spec, width = self.specs[i], self.specs[i]['width']
        if self.embeddings is not None:
            dim = spec['d_embedding']
            for name in ('weight', 'bias'):
                getattr(self.embeddings, name)[i, :, : dim - 1].copy_(
                    getattr(member.embeddings, name)
                )
            for name in ('affine_weight', 'affine_bias'):
                getattr(self.embeddings, name)[i, :, :dim].copy_(getattr(member.embeddings, name))
        inputs = self._first_input_indices(spec, self.head.weight.device)
        for layer, source in enumerate(member.blocks):
            destination = self.blocks[layer]
            if layer == 0:
                destination.weight[i, :width].index_copy_(
                    1, inputs, source.weight.to(destination.weight)
                )
            else:
                destination.weight[i, :width, :width].copy_(source.weight)
            destination.bias[i, :width].copy_(source.bias)
        self.head.weight[i, :, :width].copy_(member.head.weight)
        self.head.bias[i].copy_(member.head.bias)

    @classmethod
    def from_members(
        cls, members: list[nn.Module], *, shape_bounds: dict | None = None
    ) -> 'PackedMLP':
        if not members:
            raise ValueError('At least one exported model is required')
        first = members[0]
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            pack = cls(
                [m.hyperparameters for m in members],
                n_features=first.n_features,
                d_out=first.d_out,
                width=[m.spec['width'] for m in members],
                activation=[m.spec['activation'] for m in members],
                shape_bounds=shape_bounds,
            )
        pack.to(next(first.parameters()))
        for i, member in enumerate(members):
            pack.load_member(i, member)
        return pack.train(first.training)

    @torch.no_grad()
    def subset(self, indices: Tensor | list[int]) -> 'PackedMLP':
        """Drop finished members without changing the surviving tensor layout."""
        index = _indices(indices, self.n_models, self.head.weight.device)
        ids = index.tolist()
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            result = type(self)(
                [self.hyperparameters[i] for i in ids],
                n_features=self.n_features,
                d_out=self.d_out,
                width=[self.specs[i]['width'] for i in ids],
                activation=[self.specs[i]['activation'] for i in ids],
                shape_bounds=self.shape_bounds,
            )
        result.to(self.head.weight)
        result.load_state_dict(
            {
                name: value.index_select(0, index.to(value.device)).clone()
                for name, value in self.state_dict().items()
            }
        )
        return result.train(self.training)


def muon_orthogonalize(gradient: Tensor, *, dtype: torch.dtype, steps: int = 5) -> Tensor:
    """Batched quintic Newton–Schulz iteration, with the package's normalization."""
    x = gradient.to(dtype)
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
        x = torch.baddbmm(x, polynomial, x, beta=3.4445)
    return x.mT if transpose else x


class PackedMuonAdamW(torch.optim.Optimizer):
    """Independent per-model optimizer states, including freezeable AdamW clocks.

    Muon is applied only to backbone matrices. Biases and cosine frequencies have
    no weight decay; cosine affine scales and the output matrix do have decay.
    Move the model to its final device before constructing this optimizer.
    """

    def __init__(self, model: PackedMLP, hps: list[dict], muon_dtype='bfloat16'):
        if len(hps) != model.n_models:
            raise ValueError('Provide one optimizer configuration per model')
        if muon_dtype not in ('bfloat16', 'float32', torch.bfloat16, torch.float32):
            raise ValueError('muon_dtype must be bfloat16 or float32')
        self.muon_dtype = (
            torch.bfloat16 if muon_dtype in ('bfloat16', torch.bfloat16) else torch.float32
        )
        self.model = model
        self.hyperparameters = copy.deepcopy(hps)
        settings = [hp.get('optimizer', {}) for hp in hps]
        parameter = next(model.parameters())

        def values(name, default=None):
            raw = [s[name] if default is None else s.get(name, default) for s in settings]
            if any(not math.isfinite(float(v)) or float(v) < 0 for v in raw):
                raise ValueError(f'{name} must be finite and nonnegative')
            return torch.tensor(raw, device=parameter.device, dtype=parameter.dtype)

        adam_lr, muon_lr, decay = (values(k) for k in ('adamw_lr', 'muon_lr', 'weight_decay'))
        groups = []
        for name, p in model.named_parameters():
            is_muon = name.startswith('blocks.') and name.endswith('.weight')
            skip_decay = name.endswith('bias') or name == 'embeddings.weight'
            group = {
                'params': [p],
                'name': name,
                'algorithm': 'muon' if is_muon else 'adamw',
                'lr': (muon_lr if is_muon else adam_lr).clone(),
                'weight_decay': torch.zeros_like(decay) if skip_decay else decay.clone(),
            }
            if is_muon:
                layer = int(name.split('.')[1])
                linear = model.blocks[layer]
                group['update_scale'] = (
                    (linear.output_sizes / linear.input_sizes).clamp_min(1).sqrt().to(p)
                )
            groups.append(group)
        super().__init__(groups, defaults={})

    @torch.no_grad()
    def step(self, active_mask: Tensor | list[bool] | None = None):
        reference = next(self.model.parameters())
        if active_mask is None:
            active = torch.ones(self.model.n_models, dtype=torch.bool, device=reference.device)
        else:
            active = torch.as_tensor(active_mask, device=reference.device)
            if active.dtype != torch.bool or active.shape != (self.model.n_models,):
                raise ValueError('active_mask must contain one boolean per model')
        if active_mask is not None and not active.any().item():
            return
        for group in self.param_groups:
            parameter = group['params'][0]
            if parameter.grad is None:
                continue
            if parameter.grad.is_sparse:
                raise RuntimeError('Sparse gradients are not supported')
            mask = active.view(-1, *([1] * (parameter.ndim - 1)))
            gradient = torch.where(mask, parameter.grad, 0.0)

            def view(value):
                # Broadcast a vector of per-model settings over this parameter.
                return value.view(-1, *([1] * (parameter.ndim - 1)))

            lr, decay = view(group['lr']), view(group['weight_decay'])
            state = self.state[parameter]
            if group['algorithm'] == 'muon':
                if not state:
                    state['momentum_buffer'] = torch.zeros_like(parameter)
                momentum = state['momentum_buffer']
                updated = torch.lerp(momentum, gradient, 0.05)
                momentum.copy_(torch.where(mask, updated, momentum))
                direction = torch.where(mask, torch.lerp(gradient, updated, 0.95), 0.0)
                direction = muon_orthogonalize(direction, dtype=self.muon_dtype)
                delta = direction.to(parameter.dtype) * view(group['update_scale']) * lr
            else:
                if not state:
                    state['step'] = torch.zeros(
                        self.model.n_models, dtype=torch.int64, device=parameter.device
                    )
                    state['exp_avg'] = torch.zeros_like(parameter)
                    state['exp_avg_sq'] = torch.zeros_like(parameter)
                state['step'].add_(active.to(torch.int64))
                first, second = state['exp_avg'], state['exp_avg_sq']
                next_first = torch.lerp(first, gradient, 0.1)
                next_second = second * 0.999 + gradient.square() * 0.001
                first.copy_(torch.where(mask, next_first, first))
                second.copy_(torch.where(mask, next_second, second))
                # MPS has no float64 tensors. Compute the small vector of Adam
                # bias corrections on CPU in float64, then return it to MPS.
                clocks = state['step'].clamp_min(1)
                if parameter.device.type == 'mps':
                    clocks = clocks.cpu()
                clocks = clocks.to(torch.float64)
                correction1 = view(
                    (1 - 0.9**clocks).to(device=parameter.device, dtype=parameter.dtype)
                )
                correction2 = view(
                    (1 - 0.999**clocks).sqrt().to(device=parameter.device, dtype=parameter.dtype)
                )
                denominator = second.sqrt() / correction2 + 1e-8
                delta = (first / denominator) * (lr / correction1)
            parameter.copy_(torch.where(mask, parameter * (1 - lr * decay) - delta, parameter))

    def subset(self, indices: Tensor | list[int], new_model: PackedMLP) -> 'PackedMuonAdamW':
        reference = next(self.model.parameters())
        index = _indices(indices, self.model.n_models, reference.device)
        if new_model.n_models != len(index):
            raise ValueError('The new model must contain the selected members')
        if new_model.shape_bounds != self.model.shape_bounds or new_model.specs != [
            self.model.specs[i] for i in index.tolist()
        ]:
            raise ValueError(
                'The destination pack must preserve the selected specifications and padding bounds'
            )
        result = type(self)(
            new_model, [self.hyperparameters[i] for i in index.tolist()], self.muon_dtype
        )
        for old_group, new_group in zip(self.param_groups, result.param_groups, strict=True):
            if old_group['name'] != new_group['name']:
                raise ValueError('The destination model has a different parameter structure')
            old_parameter, new_parameter = old_group['params'][0], new_group['params'][0]
            for key, value in old_group.items():
                if key != 'params':
                    if isinstance(value, Tensor):
                        selected_value = value.index_select(0, index.to(value.device)).clone()
                        new_group[key] = selected_value.to(new_parameter.device)
                    else:
                        new_group[key] = copy.deepcopy(value)
            for key, value in self.state.get(old_parameter, {}).items():
                if isinstance(value, Tensor):
                    selected_value = value.index_select(0, index.to(value.device)).clone()
                    result.state[new_parameter][key] = selected_value.to(new_parameter.device)
                else:
                    result.state[new_parameter][key] = copy.deepcopy(value)
        return result
