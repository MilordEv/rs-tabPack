#!/usr/bin/env python3
"""Check trusted epoch-study manifests and replay archived checkpoints without training.

Uses the archived model sources and canonical data by default. Pickles must come
from trusted project runs. A paired-seed archive may be verified independently.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from verify_activation_study import (
    check_close,
    fingerprint,
    read_json,
    replay,
    require,
    rmse,
    safe_path,
    sha256,
    validate_source_and_data,
    verify_marker,
)

MODES = ('packed', 'sequential')
RUN_FILES = (
    'row.json',
    'predictor.pt',
    'predictions.npz',
    'ensemble_history.json',
    'model_history.json',
    'execution_audit.json',
)


def load_rows(run, seed=None):
    """Validate complete per-condition artifacts, including one-seed bundles."""
    config = read_json(run / 'config.json')
    require(
        config['artifact_schema'] == 1 and config['study'] == 'epoch_execution',
        'Wrong study schema',
    )
    fp = fingerprint(config)
    markers = [
        verify_marker(
            run,
            'inputs',
            ('preprocessing.pt', 'initial_hyperparameters.json', 'data_shapes.json'),
            fp,
        )
    ]
    bundle_path = run / 'bundle-manifest.json'
    if bundle_path.exists():
        bundle = read_json(bundle_path)
        require(
            bundle['fingerprint'] == fp and bundle['study'] == 'epoch_execution', 'Foreign bundle'
        )
        for name, digest in bundle['files'].items():
            require(sha256(safe_path(run, name)) == digest, f'Changed bundled artifact: {name}')
        conditions = [
            c for c in config['execution_order'] if c['selection_seed'] == bundle['selection_seed']
        ]
    elif seed is not None:
        require(seed in config['selection_seeds'], 'Unknown requested seed')
        conditions = [c for c in config['execution_order'] if c['selection_seed'] == seed]
    else:
        conditions = config['execution_order']
        markers.append(
            verify_marker(run, 'experiment', ('config.json', 'summary.json', 'metrics.csv'), fp)
        )
        summary = read_json(run / 'summary.json')
        require(
            summary['status'] == 'complete' and summary['config'] == config, 'Incomplete summary'
        )
    rows = {}
    for condition in conditions:
        seed, phase, mode = condition['selection_seed'], condition['phase'], condition['execution']
        require(mode in MODES and phase in ('selection', 'benchmark'), 'Unknown condition')
        directory = run / f'seed-{seed}' / phase / mode
        markers.append(verify_marker(directory, 'run', RUN_FILES, fp))
        row = read_json(directory / 'row.json')
        require(
            row['fingerprint'] == fp and all(row[k] == v for k, v in condition.items()),
            'Foreign row',
        )
        key = seed, phase, mode
        require(key not in rows, 'Duplicate condition')
        rows[key] = row
    if not bundle_path.exists() and seed is None:
        require(summary['rows'] == list(rows.values()), 'Summary differs from immutable run rows')
    return config, fp, rows, markers


def verify(args, evidence):
    run = args.run_dir.resolve()
    config, fp, rows, markers = load_rows(run, args.seed)
    evidence.update(
        fingerprint=fp,
        quick=config['quick'],
        manifests=markers,
        run_dir=str(run),
        completed_runs=len(rows),
    )
    source_root = (args.source_root or run / 'source_snapshot').resolve()
    data_root = (args.data_root or run / 'canonical_data').resolve()
    sources, data_files = validate_source_and_data(run, config, source_root, data_root)
    module = importlib.import_module('epoch_training')
    require(
        Path(module.__file__).resolve().is_relative_to(source_root),
        'Unverified epoch engine loaded',
    )
    evidence.update(source_files_checked=sources, canonical_data_files_checked=data_files)
    from seminar_tabpack import sample_hyperparameters

    pools = read_json(run / 'initial_hyperparameters.json')
    for seed in config['selection_seeds']:
        require(
            pools[str(seed)] == sample_hyperparameters(config['n_models'], seed),
            'Candidate pool differs',
        )
    preprocessing = torch.load(run / 'preprocessing.pt', map_location='cpu', weights_only=False)
    require(preprocessing['seed'] == config['preprocessing_seed'], 'Preprocessing seed differs')
    shapes = read_json(run / 'data_shapes.json')
    canonical = {}
    for split in ('val', 'test'):
        x = np.load(data_root / f'X_num_{split}.npy', allow_pickle=False)
        y = np.load(data_root / f'Y_{split}.npy', allow_pickle=False).reshape(-1)
        if config['quick']:
            ids = np.random.default_rng(0).permutation(len(y))[: shapes[split]['y'][0]]
            x, y = x[ids], y[ids]
        transformed = np.nan_to_num(preprocessing['transformer'].transform(x)).astype(np.float32)
        features = torch.from_numpy(transformed[:, preprocessing['keep_features']].copy())
        require(list(features.shape) == shapes[split]['x_num'], 'Feature dimensions differ')
        canonical[split] = features, y
    device = torch.device(args.device)
    require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable')
    torch.set_num_threads(args.threads)
    atol = (
        args.prediction_atol
        if args.prediction_atol is not None
        else (1e-6 if device.type == 'cuda' else 1e-5)
    )
    audits = {}
    for (seed, phase, mode), row in rows.items():
        directory = run / f'seed-{seed}' / phase / mode
        audit = read_json(directory / 'execution_audit.json')
        audits[(seed, phase, mode)] = audit
        require(audit['execution'] == mode, 'Execution audit mode differs')
        require(
            len(audit['training_epoch_seconds']) == row['n_epochs'], 'Epoch timing count differs'
        )
        require(len(audit['epoch_orders']) == row['n_epochs'], 'Epoch audit count differs')
        require(all(value > 0 for value in audit['training_epoch_seconds']), 'Invalid epoch timing')
        check_close(
            sum(audit['training_epoch_seconds']),
            row['training_only_seconds'],
            'Training-only timing',
        )
        require(
            sum(audit['optimizer_steps_by_model'].values()) == row['model_updates'],
            'Update count differs',
        )
        require(
            row['initial_hyperparameters_sha256'] == fingerprint(pools[str(seed)]),
            'Candidate hash differs',
        )
        require(row['train_seconds'] > 0 and row['n_epochs'] > 0, 'Invalid lifecycle measurement')
        saved = torch.load(directory / 'predictor.pt', map_location='cpu', weights_only=False)
        require(
            saved['selected_indices'] == row['selected_indices']
            and saved['member_steps'] == row['member_steps'],
            'Saved selection differs',
        )
        require(len(saved['selected_indices']) == row['ensemble_members'], 'Selected count differs')
        for index, hp in zip(saved['selected_indices'], saved['hyperparameters'], strict=True):
            expected = json.loads(json.dumps(pools[str(seed)][index]))
            expected['model'].update(d_block=config['width'], activation='relu')
            require(hp == expected, 'Selected hyperparameters differ')
        with np.load(directory / 'predictions.npz', allow_pickle=False) as arrays:
            require(
                set(arrays.files)
                == {
                    f'{name}_{split}'
                    for name in ('y_true', 'y_pred', 'member_pred')
                    for split in ('val', 'test')
                },
                'Prediction fields differ',
            )
            for split, (features, y) in canonical.items():
                prediction, members = arrays[f'y_pred_{split}'], arrays[f'member_pred_{split}']
                require(np.array_equal(arrays[f'y_true_{split}'], y), 'Canonical labels differ')
                require(
                    members.shape == (len(y), row['ensemble_members']), 'Member dimensions differ'
                )
                check_close(rmse(y, prediction), row[f'rmse_{split}'], 'Recorded RMSE')
                check_close(members.mean(axis=1), prediction, 'Ensemble average', atol=1e-5)
                repeated, repeated_members = replay(saved, features, preprocessing, device)
                difference = float(np.max(np.abs(repeated.astype(float) - prediction)))
                member_difference = float(np.max(np.abs(repeated_members.astype(float) - members)))
                require(
                    difference <= atol and member_difference <= atol,
                    f'Replay differs: {seed}/{phase}/{mode}/{split}',
                )
                evidence['predictions'].append(
                    dict(
                        selection_seed=seed,
                        phase=phase,
                        execution=mode,
                        split=split,
                        rows=len(y),
                        recorded_rmse=row[f'rmse_{split}'],
                        replayed_rmse=rmse(y, repeated),
                        replay_max_abs_difference=difference,
                        member_replay_max_abs_difference=member_difference,
                    )
                )
        del saved
    for seed, phase in sorted({(seed, phase) for seed, phase, mode in rows}):
        left, right = (audits[(seed, phase, mode)] for mode in MODES)
        for field in ('initial_state_sha256', 'rng_seeds', 'shared_padding_bounds'):
            require(left[field] == right[field], f'Paired {field} differs for {seed}/{phase}')
        if phase == 'benchmark':
            require(
                left['optimizer_steps_by_model'] == right['optimizer_steps_by_model'],
                'Benchmark work differs',
            )
            require(
                left['random_stream_states_sha256'] == right['random_stream_states_sha256'],
                'Benchmark RNG consumption differs',
            )
            expected_epochs = config['benchmark_epochs']
            require(
                all(rows[(seed, phase, mode)]['n_epochs'] == expected_epochs for mode in MODES),
                'Benchmark stopped early',
            )
        evidence['pairs'].append(
            dict(
                selection_seed=seed,
                phase=phase,
                matching_initial_weights=True,
                matching_rng_seeds=True,
                matching_padding_bounds=True,
                matching_model_update_counts=left['optimizer_steps_by_model']
                == right['optimizer_steps_by_model'],
            )
        )
    evidence.update(
        status='passed',
        prediction_atol=atol,
        split_prediction_arrays_checked=len(evidence['predictions']),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument(
        '--seed', type=int, help='Verify one completed seed before the full run finishes'
    )
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--prediction-atol', type=float)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.threads < 1 or (
        args.prediction_atol is not None
        and (not np.isfinite(args.prediction_atol) or args.prediction_atol < 0)
    ):
        parser.error('Invalid threads or prediction tolerance')
    output = args.output or args.run_dir / f'verification-{args.device}.json'
    if output.resolve().is_relative_to(args.run_dir.resolve()) and not output.name.startswith(
        'verification'
    ):
        parser.error('Verification output must not overwrite experiment artifacts')
    evidence = dict(
        status='failed',
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        device=args.device,
        torch=torch.__version__,
        predictions=[],
        pairs=[],
    )
    try:
        verify(args, evidence)
    except Exception as error:
        evidence['error'] = f'{type(error).__name__}: {error}'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)
    print(
        json.dumps(
            {
                key: value
                for key, value in evidence.items()
                if key not in ('predictions', 'manifests')
            }
        )
    )
    return 0 if evidence['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
