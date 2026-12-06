"""Higgs Small: train-only preprocessing and the author's classification API."""

import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer
import tabpackage

SPLIT_SIZES = {'train': 62751, 'val': 15688, 'test': 19610}


def load_data(root: Path):
    """Check all downloaded bytes before reading the predefined data splits."""
    directory = root / 'data' / 'higgs'
    source = json.loads((directory / 'SOURCE.json').read_text())
    for file in source['files']:
        path = directory / Path(file['path']).name
        data = path.read_bytes()
        if len(data) != file['size'] or hashlib.sha256(data).hexdigest() != file['sha256']:
            raise ValueError(f'Data checksum mismatch: {path.name}')
    splits = {}
    for split, size in SPLIT_SIZES.items():
        x = np.load(directory / f'X_num_{split}.npy', allow_pickle=False)
        y = np.load(directory / f'Y_{split}.npy', allow_pickle=False)
        if x.shape != (size, 28) or y.shape != (size,):
            raise ValueError(f'Unexpected {split} shape')
        if x.dtype != np.float32 or y.dtype != np.int64 or not np.isfinite(x).all():
            raise ValueError(f'Unexpected {split} dtype or non-finite values')
        if not np.isin(y, [0, 1]).all():
            raise ValueError(f'Unexpected {split} class label')
        splits[split] = {'x_num': x, 'y': y}
    return splits, source


def preprocess(raw, seed=0):
    """Fit the project’s TabM-style noisy quantile transform on train only."""
    train = raw['train']['x_num']
    transform = QuantileTransformer(
        n_quantiles=max(min(len(train) // 30, 1000), 10),
        output_distribution='normal',
        subsample=1_000_000_000,
        random_state=seed,
    )
    noise = np.random.RandomState(seed).normal(0, 1e-5, train.shape).astype(np.float32)
    transform.fit(train + noise)
    features = {
        name: np.nan_to_num(transform.transform(split['x_num'])).astype(np.float32)
        for name, split in raw.items()
    }
    keep = features['train'].min(0) != features['train'].max(0)
    result = {
        name: {
            'x_num': torch.from_numpy(x[:, keep].copy()),
            'y': torch.from_numpy(raw[name]['y'].copy()),
        }
        for name, x in features.items()
    }
    return result, {'transformer': transform, 'keep_features': keep, 'seed': seed}


def loss_pack(logits, target):
    """Average object losses separately for each independent packed model."""
    return torch.nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction='none').mean(
        1
    )


def accuracy_pack(*, y_true, y_pred):
    return tabpackage.metrics.accuracy_pack(y_true=y_true, y_pred=y_pred.argmax(-1))


def accuracy_ensemble(*, y_true, y_pred):
    return accuracy_pack(y_true=y_true, y_pred=y_pred[None])[0]


def train(datasets, hyperparameters, *, seed, device, max_epochs=None, common_model=None):
    """Fit candidates on train; select checkpoints using validation only."""
    criterion = tabpackage.EvalCriterionConfig(
        dataset='val', metric='accuracy', metric_direction=tabpackage.MetricDirection.MAXIMIZE
    )
    return tabpackage.train(
        datasets={
            name: {k: v.to(device) for k, v in split.items()}
            for name, split in datasets.items()
            if name in ('train', 'val')
        },
        model=common_model
        or {
            'd_out': 2,
            'categorical_cardinalities': [],
            'd_block': 384,
            'numerical_embeddings': {'type': tabpackage.nn.CosineEmbeddingsPack},
        },
        prediction_transform=partial(torch.softmax, dim=-1),
        loss_fn=loss_pack,
        optimizer={'type': tabpackage.optim.MuonAdamWPack},
        batch_size=512,
        max_epochs=max_epochs,
        early_stopping_patience=16,
        per_model_hyperparameters=hyperparameters,
        eval_metrics={'val': {'accuracy': accuracy_pack}},
        eval_criterion=criterion,
        eval_batch_size=512,
        ensembles={
            'greedy': tabpackage.EnsembleConfig(
                algorithm={
                    'type': tabpackage.ensemble.greedy_ensemble,
                    'max_ensemble_size': 32,
                    'with_replacement': False,
                },
                online=True,
                prediction_transform=partial(torch.clamp_max, max=1.0),
                early_stopping_patience=32,
                algorithm_metric=accuracy_pack,
                algorithm_metric_direction=tabpackage.MetricDirection.MAXIMIZE,
                algorithm_dataset='val',
                algorithm_device=device,
            )
        },
        ensemble_eval_metrics={'val': {'accuracy': accuracy_ensemble}},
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
def predict(predictor, x, device):
    probabilities = []
    for batch in x.split(512):
        _, ensemble = predictor(batch.to(device), None)
        probabilities.append(ensemble['greedy'].cpu().numpy())
    return np.concatenate(probabilities)
