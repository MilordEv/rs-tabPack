#!/usr/bin/env python3
"""Verify and replay a frozen Higgs run without fitting or changing its models."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/tabpack/src'), str(ROOT / 'scripts')]
import numpy as np
import torch

from higgs_experiment import load_data, predict

TOLERANCE = 1e-5


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def check_sources(root: Path) -> int:
    records = json.loads((root / 'SOURCE_SHA256SUMS.json').read_text())
    if not records:
        raise ValueError('Empty frozen source/data manifest')
    for name, expected in records.items():
        path = root / name
        if path.resolve().is_relative_to(root.resolve()) is False or not path.is_file():
            raise ValueError(f'Invalid frozen input path: {name}')
        if digest(path) != expected:
            raise ValueError(f'Frozen input changed: {name}')
    return len(records)


def checked_attempt(parent: Path, fingerprint: str, selection_sha: str | None = None) -> Path:
    markers = sorted(parent.glob('attempt-*/complete.json'))
    if len(markers) != 1:
        raise ValueError(f'Expected exactly one completed attempt: {parent}')
    marker = json.loads(markers[0].read_text())
    if marker['fingerprint'] != fingerprint:
        raise ValueError(f'Fingerprint mismatch: {markers[0]}')
    if selection_sha is not None and marker.get('selection_sha256') != selection_sha:
        raise ValueError(f'Selection mismatch: {markers[0]}')
    for name, expected in marker['files'].items():
        path = markers[0].parent / name
        if (
            not path.resolve().is_relative_to(markers[0].parent.resolve())
            or digest(path) != expected
        ):
            raise ValueError(f'Artifact hash/path mismatch: {path}')
    return markers[0].parent


def verify(root: Path, device: str, smoke: bool = False) -> dict:
    torch.set_num_threads(4)
    target = torch.device(device)
    source_count = check_sources(root)
    raw, _ = load_data(root)
    expected_sizes = [2] if smoke else [16, 64]
    expected_seeds = [1] if smoke else [1, 2, 3]
    candidates = []
    for path in sorted((root / 'results/higgs-runs').glob('*/config.json')):
        config = json.loads(path.read_text())
        if (
            config['smoke'] == smoke
            and config['main_seed'] == 10
            and config['n_models'] in expected_sizes
        ):
            candidates.append((path.parent, config))
    if sorted(config['n_models'] for _, config in candidates) != expected_sizes:
        raise ValueError('Missing, duplicate or unexpected configurations')
    records, pools, checked = [], {}, []
    for directory, config in candidates:
        if (
            config['evaluation_seeds'] != expected_seeds
            or config['batch_size'] != 512
            or config['preprocessing_seed'] != 0
        ):
            raise ValueError('Configuration does not match bounded protocol')
        if config['max_epochs'] != (1 if smoke else None):
            raise ValueError('Unexpected epoch cap')
        for name, expected in config['source_sha256'].items():
            if digest(root / name) != expected:
                raise ValueError(f'Run source differs from frozen input: {name}')
        fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
        if directory.name != fingerprint:
            raise ValueError('Run fingerprint does not match configuration')
        common = checked_attempt(directory / 'common', fingerprint)
        main = checked_attempt(directory / 'main', fingerprint)
        checked.extend([str(common.relative_to(root)), str(main.relative_to(root))])
        pools[config['n_models']] = json.loads(
            (common / 'initial_hyperparameters.json').read_text()
        )
        preprocessing = torch.load(
            common / 'preprocessing.pt', map_location='cpu', weights_only=False
        )
        test = raw['test']
        if smoke:
            subset = json.loads((common / 'subset_indices.json').read_text())
            test = {key: value[np.asarray(subset['test'])] for key, value in test.items()}
        elif json.loads((common / 'subset_indices.json').read_text()) is not None:
            raise ValueError('Full run unexpectedly used a data subset')
        transformed = np.nan_to_num(preprocessing['transformer'].transform(test['x_num'])).astype(
            np.float32
        )
        x = torch.from_numpy(transformed[:, preprocessing['keep_features']].copy())
        y = test['y']
        summary = json.loads((directory / 'summary.json').read_text())
        if (
            summary['status'] != 'complete'
            or summary['fingerprint'] != fingerprint
            or summary['smoke'] != smoke
        ):
            raise ValueError('Invalid summary')
        eval_rows = []
        for seed in expected_seeds:
            attempt = checked_attempt(
                directory / f'seed-{seed}', fingerprint, digest(main / 'selection.pt')
            )
            checked.append(str(attempt.relative_to(root)))
            row = json.loads((attempt / 'result.json').read_text())
            if row['seed'] != seed:
                raise ValueError('Evaluation seed mismatch')
            with np.load(attempt / 'test_predictions.npz', allow_pickle=False) as saved:
                probabilities = saved['probabilities'].copy()
                if not np.array_equal(saved['y_true'], y):
                    raise ValueError('Test labels do not match canonical split')
            if probabilities.shape != (len(y), 2) or not np.isfinite(probabilities).all():
                raise ValueError('Invalid prediction array')
            accuracy = float(np.mean(probabilities.argmax(-1) == y))
            loss = float(-np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1)).mean())
            if not np.isclose(accuracy, row['accuracy'], rtol=0, atol=1e-12):
                raise ValueError('Accuracy mismatch')
            loss_tolerance = 1e-7 if probabilities.dtype == np.float32 else 1e-12
            if not np.isclose(loss, row['log_loss'], rtol=0, atol=loss_tolerance):
                raise ValueError('Log-loss mismatch')
            predictor = (
                torch.load(attempt / 'predictor.pt', map_location='cpu', weights_only=False)
                .to(target)
                .eval()
            )
            replayed = predict(predictor, x, target)
            difference = float(np.max(np.abs(replayed - probabilities)))
            if not np.isfinite(replayed).all() or difference > TOLERANCE:
                raise ValueError(f'Predictor replay mismatch: {difference}')
            records.append(
                {
                    'n_models': config['n_models'],
                    'evaluation_seed': seed,
                    'rows': len(y),
                    'accuracy': accuracy,
                    'log_loss': loss,
                    'replay_max_abs_difference': difference,
                    'replayed_accuracy': float(np.mean(replayed.argmax(-1) == y)),
                    'predictor': str((attempt / 'predictor.pt').relative_to(root)),
                }
            )
            eval_rows.append(row)
            del predictor
        if summary['evaluation'] != eval_rows:
            raise ValueError('Summary rows differ from verified evaluation records')
        values = [row['accuracy'] for row in eval_rows]
        if not np.isclose(
            summary['mean_accuracy'], np.mean(values), rtol=0, atol=1e-12
        ) or not np.isclose(summary['std_accuracy_ddof0'], np.std(values), rtol=0, atol=1e-12):
            raise ValueError('Aggregate summary mismatch')
    from seminar_tabpack import sample_hyperparameters

    for size, pool in pools.items():
        if pool != sample_hyperparameters(size, 10):
            raise ValueError('Initial HP pool mismatch')
    if not smoke and pools[16] != pools[64][:16]:
        raise ValueError('HP pools are not nested')
    return {
        'status': 'passed',
        'verified_utc': datetime.now(timezone.utc).isoformat(),
        'device': str(target),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'smoke': smoke,
        'prediction_absolute_tolerance': TOLERANCE,
        'frozen_input_files_checked': source_count,
        'completed_attempts': checked,
        'predictors_verified': len(records),
        'predictions': records,
        'hp_prefix_pairing': 'not applicable to smoke' if smoke else True,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(ROOT, args.device, args.smoke)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(
        json.dumps(
            {
                'status': result['status'],
                'predictors_verified': result['predictors_verified'],
                'device': args.device,
            }
        ),
        flush=True,
    )
