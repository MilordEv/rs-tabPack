"""Experiment glue for the unchanged, pinned upstream TabPackage implementation."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

import tabpackage


def verify_learned_embeddings(predictor) -> bool:
    """The upstream cosine affine scales start at zero; nonzero scales prove updates."""
    scales = [
        p for name, p in predictor.named_parameters() if name.endswith('elementwise_affine_weight')
    ]
    if not scales or not any(torch.count_nonzero(p).item() for p in scales):
        raise AssertionError('The initially zero embedding scales did not update')
    return True


def to_json(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(to_json(value), indent=2, allow_nan=False) + '\n')


def validate_sources(root: Path) -> dict:
    """Check downloaded bytes and upstream code before any training."""
    source = json.loads((root / 'vendor/SOURCE.json').read_text())
    for item in source['files']:
        raw = (root / 'vendor/tabpack' / item['path']).read_bytes()
        blob = b'blob ' + str(len(raw)).encode() + b'\0' + raw
        if hashlib.sha1(blob).hexdigest() != item['git_blob_sha1']:
            raise ValueError(f"Upstream source differs: {item['path']}")
    data_source = json.loads((root / 'data/california/SOURCE.json').read_text())
    for item in data_source['files']:
        name = Path(item['path']).name
        raw = (root / 'data/california' / name).read_bytes()
        if len(raw) != item['size'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError(f'Data checksum differs: {name}')
    return {'code_commit': source['commit'], 'data_revision': data_source['hf_revision']}


def load_raw(root: Path, *, include_test: bool) -> dict:
    out = {}
    sizes = {'train': 13209, 'val': 3303, 'test': 4128}
    for split in ('train', 'val', 'test') if include_test else ('train', 'val'):
        data_dir = root / 'data/california'
        x = np.load(data_dir / f'X_num_{split}.npy', allow_pickle=False)
        y = np.load(data_dir / f'Y_{split}.npy', allow_pickle=False)
        if x.shape != (sizes[split], 8) or y.shape != (sizes[split],):
            raise ValueError(f'Unexpected original split dimensions: {split}')
        if x.dtype != np.float32 or y.dtype != np.float32:
            raise ValueError(f'Unexpected dtype: {split}')
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Non-finite original data: {split}')
        out[split] = {'x_num': x, 'y': y[:, None]}
    return out


def preprocess(raw: dict, *, seed: int = 0) -> tuple[dict, dict]:
    """Inherited TabM noisy-quantile setup, fitted only on this run's train rows.

    TabPack's exact paper configs are not public at the pinned commit. This recipe
    follows the published TabM California config, as inherited by TabPack F.1.
    """
    x_train = raw['train']['x_num']
    transformer = QuantileTransformer(
        n_quantiles=max(min(len(x_train) // 30, 1000), 10),
        output_distribution='normal',
        subsample=1_000_000_000,
        random_state=seed,
    )
    noise = np.random.RandomState(seed).normal(0, 1e-5, x_train.shape).astype(np.float32)
    transformer.fit(x_train + noise)
    y_mean = float(raw['train']['y'].mean())
    y_std = float(raw['train']['y'].std(ddof=0))
    if not math.isfinite(y_std) or y_std <= 0:
        raise ValueError('Training labels must have a finite nonzero variance')
    features = {
        split: np.nan_to_num(transformer.transform(data['x_num'])).astype(np.float32)
        for split, data in raw.items()
    }
    keep = features['train'].min(axis=0) != features['train'].max(axis=0)
    out = {
        split: {
            'x_num': torch.from_numpy(x[:, keep].copy()),
            'y': torch.from_numpy(((raw[split]['y'] - y_mean) / y_std).astype(np.float32)),
        }
        for split, x in features.items()
    }
    state = {
        'transformer': transformer,
        'keep_features': keep,
        'y_mean': y_mean,
        'y_std': y_std,
        'seed': seed,
        'n_quantiles': transformer.n_quantiles,
    }
    return out, state


def sample_hyperparameters(n_models: int, seed: int) -> list[dict]:
    rng = random.Random(seed)

    def loguniform(a: float, b: float) -> float:
        return math.exp(rng.uniform(math.log(a), math.log(b)))

    return [
        {
            'model': {
                'numerical_embeddings': {
                    'd_embedding': rng.choice(list(range(8, 33, 4))),
                    'init_scale': loguniform(0.01, 10.0),
                },
                'n_blocks': rng.randint(1, 3),
                'dropout': rng.uniform(0, 0.5) if rng.randint(0, 1) else 0.0,
            },
            'optimizer': {
                'adamw_lr': loguniform(0.0001, 0.005),
                'weight_decay': loguniform(0.001, 1.0),
                'muon_lr': loguniform(0.001, 0.1),
            },
        }
        for _ in range(n_models)
    ]


def mse_loss_pack(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (prediction - target).square().flatten(1).mean(1)


def rmse_pack(*, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return tabpackage.metrics.mse_pack(y_true=y_true, y_pred=y_pred).sqrt()


def rmse_ensemble(*, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return rmse_pack(y_true=y_true, y_pred=y_pred[None])[0]


def train_pack(
    datasets: dict,
    hyperparameters: list[dict],
    *,
    seed: int,
    device: torch.device,
    max_epochs: int | None,
    max_ensemble_size: int = 32,
    common_model: dict | None = None,
) -> tabpackage.TrainedTabPack:
    criterion = tabpackage.EvalCriterionConfig(
        dataset='val', metric='rmse', metric_direction=tabpackage.MetricDirection.MINIMIZE
    )
    return tabpackage.train(
        datasets={
            split: {k: v.to(device) for k, v in data.items()}
            for split, data in datasets.items()
            if split in ('train', 'val')
        },
        model=common_model
        or {
            'd_out': 1,
            'categorical_cardinalities': [],
            'd_block': 384,
            'numerical_embeddings': {'type': tabpackage.nn.CosineEmbeddingsPack},
        },
        prediction_transform=None,
        loss_fn=mse_loss_pack,
        optimizer={'type': tabpackage.optim.MuonAdamWPack},
        batch_size=256,
        max_epochs=max_epochs,
        early_stopping_patience=16,
        per_model_hyperparameters=hyperparameters,
        eval_metrics={'val': {'rmse': rmse_pack}},
        eval_criterion=criterion,
        eval_batch_size=512,
        ensembles={
            'greedy': tabpackage.EnsembleConfig(
                algorithm={
                    'type': tabpackage.ensemble.greedy_ensemble,
                    'max_ensemble_size': max_ensemble_size,
                    'with_replacement': False,
                },
                online=True,
                prediction_transform=None,
                early_stopping_patience=32,
                algorithm_metric=rmse_pack,
                algorithm_metric_direction=tabpackage.MetricDirection.MINIMIZE,
                algorithm_dataset='val',
                algorithm_device=device,
            )
        },
        ensemble_eval_metrics={'val': {'rmse': rmse_ensemble}},
        ensemble_eval_criterion=criterion,
        stop_when_all_ensembles_are_finalized=True,
        seed=seed,
        device=device,
        aux_device='cpu',
        autocast_dtype=None,
        print_progress=True,
        show_progress_bar=False,
    )


@torch.inference_mode()
def predict(predictor, features: torch.Tensor, device: torch.device) -> np.ndarray:
    batches = []
    for x in features.split(512):
        _, ensembles = predictor(x.to(device), None)
        batches.append(ensembles['greedy'].cpu().numpy())
    return np.concatenate(batches).reshape(-1)
