#!/usr/bin/env python3
"""Verify trusted comparison artifacts and replay saved predictors; no training.

Predictor and preprocessing files are Python pickles. Use this only for trusted
project runs. The verifier checks archived/current source bytes before loading
models. Pass --source-root RUN/source_snapshot to use the archived Python code
when the working source has changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative_file(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), f'Path escapes artifact root: {name}')
    return path


def verify_marker(directory, phase, expected_names, fingerprint, evidence):
    marker = directory / f'{phase}-complete.json'
    saved = read_json(marker)
    require(saved.get('fingerprint') == fingerprint, f'Fingerprint mismatch: {marker}')
    require(set(saved.get('files', {})) == set(expected_names), f'Wrong artifact set: {marker}')
    for name, digest in saved['files'].items():
        path = relative_file(directory, name)
        require(path.is_file() and sha256(path) == digest, f'Missing or altered artifact: {path}')
    evidence['manifests'].append({'path': str(marker), 'files_checked': len(expected_names)})


def check_close(actual, expected, name, *, atol=1e-12, rtol=0):
    require(np.all(np.isfinite(actual)) and np.all(np.isfinite(expected)), f'Nonfinite {name}')
    require(
        np.allclose(actual, expected, atol=atol, rtol=rtol),
        f'{name} differs: recomputed={actual}, recorded={expected}',
    )


def rmse(y, prediction):
    return float(np.sqrt(np.mean((y.astype(np.float64) - prediction.astype(np.float64)) ** 2)))


def validate_sources(run, config, source_root, data_root, evidence):
    snapshot = run / 'source_snapshot'
    for name, expected in config['source_hashes'].items():
        archived = relative_file(snapshot, name)
        current = relative_file(source_root, name)
        require(sha256(archived) == expected, f'Archived source mismatch: {name}')
        require(
            current.is_file() and sha256(current) == expected,
            f'Imported source differs: {name}; use --source-root {snapshot}',
        )
    upstream = read_json(snapshot / 'vendor/SOURCE.json')
    require(upstream['commit'] == config['sources']['code_commit'], 'Upstream commit mismatch')
    for entry in upstream['files']:
        name = 'vendor/tabpack/' + entry['path']
        archived = relative_file(snapshot, name)
        raw = archived.read_bytes()
        blob = b'blob ' + str(len(raw)).encode() + b'\0' + raw
        require(
            hashlib.sha1(blob).hexdigest() == entry['git_blob_sha1'],
            f'Archived upstream source mismatch: {name}',
        )
        current = relative_file(source_root, name)
        require(
            current.is_file() and sha256(current) == sha256(archived),
            f'Imported upstream source differs: {name}; use --source-root {snapshot}',
        )
    provenance = read_json(snapshot / 'data/california/SOURCE.json')
    require(
        provenance['hf_revision'] == config['sources']['data_revision'], 'Data revision mismatch'
    )
    for entry in provenance['files']:
        path = data_root / Path(entry['path']).name
        require(
            path.stat().st_size == entry['size'] and sha256(path) == entry['sha256'],
            f'Canonical data checksum mismatch: {path}',
        )
    require((run / 'environment-pip-freeze.txt').is_file(), 'Missing pip freeze')
    evidence['source_files_checked'] = len(config['source_hashes']) + len(upstream['files'])
    evidence['canonical_data_files_checked'] = len(provenance['files'])

    # Model pickle imports must resolve to exactly the verified code tree.
    sys.path[:0] = [
        str(source_root / 'src'),
        str(source_root / 'vendor/tabpack/src'),
        str(source_root / 'scripts'),
    ]
    for module_name in ('tabpack_own', 'own_training', 'tabpackage.nn', 'tabpackage._training'):
        module = importlib.import_module(module_name)
        module_path = Path(module.__file__).resolve()
        require(
            module_path.is_relative_to(source_root.resolve()),
            f'Module already imported from another source tree: {module_name}',
        )


@torch.inference_mode()
def replay_predictor(path, features, preprocessing, device, upstream):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    predictor = saved['predictor'].eval().to(device)
    outputs = []
    for batch in features.split(512):
        prediction = predictor(batch.to(device), None) if upstream else predictor(batch.to(device))
        if upstream:
            prediction = prediction[1]['greedy']
        require(
            prediction.ndim == 2 and prediction.shape[1] == 1,
            f'Unexpected prediction shape in {path}',
        )
        outputs.append(prediction.detach().cpu().numpy().reshape(-1))
    prediction = np.concatenate(outputs)
    prediction = prediction * preprocessing['y_std'] + preprocessing['y_mean']
    require(np.isfinite(prediction).all(), f'Nonfinite replay predictions: {path}')
    metadata = {name: saved[name] for name in ('selected_indices', 'member_steps')}
    del predictor, saved
    return prediction, metadata


def verify(args, evidence):
    run = args.run_dir.resolve()
    config = read_json(run / 'config.json')
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    evidence.update(fingerprint=fingerprint, quick=config['quick'], run_dir=str(run))
    require(config.get('artifact_schema') == 2, 'Expected artifact schema 2')
    seeds, methods = config['seeds'], config['expected_methods']
    require(
        seeds and len(seeds) == len(set(seeds)) and all(type(s) is int and s > 0 for s in seeds),
        'Seeds must be distinct positive integers',
    )
    require(methods and len(methods) == len(set(methods)), 'Methods must be unique')
    if config['suite'] == 'reproduction':
        require(
            methods == ['upstream', 'own_relu'],
            'Reproduction suite must include both implementations',
        )
    verify_marker(
        run,
        'inputs',
        ['preprocessing.pt', 'initial_hyperparameters.json', 'data_shapes.json'],
        fingerprint,
        evidence,
    )
    verify_marker(
        run,
        'experiment',
        ['config.json', 'summary.json', 'comparison.csv', 'per_seed.csv', 'report.md'],
        fingerprint,
        evidence,
    )
    for method in methods:
        directory = relative_file(run, method)
        verify_marker(
            directory,
            'main',
            [
                'selection.pt',
                'main.json',
                'main-predictor.pt',
                'main_ensemble_history.json',
                'main_model_history.json',
            ],
            fingerprint,
            evidence,
        )
        expected_prediction_files = {f'seed-{seed}-predictions.npz' for seed in seeds}
        require(
            {p.name for p in directory.glob('seed-*-predictions.npz')} == expected_prediction_files,
            f'Unexpected or missing prediction seed files: {method}',
        )
        for seed in seeds:
            verify_marker(
                directory,
                f'seed-{seed}',
                [
                    f'seed-{seed}.json',
                    f'seed-{seed}-predictions.npz',
                    f'seed-{seed}-history.json',
                    f'seed-{seed}-predictor.pt',
                ],
                fingerprint,
                evidence,
            )
    validate_sources(run, config, args.source_root, args.data_root, evidence)
    from seminar_tabpack import sample_hyperparameters

    require(
        read_json(run / 'initial_hyperparameters.json')
        == sample_hyperparameters(config['n_models'], config['main_seed']),
        'Initial hyperparameters differ',
    )

    device = torch.device(args.device)
    require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA is unavailable')
    torch.set_num_threads(args.threads)
    tolerance = (
        args.prediction_atol
        if args.prediction_atol is not None
        else (1e-6 if device.type == 'cuda' else 1e-5)
    )
    evidence['prediction_atol'] = tolerance
    preprocessing = torch.load(run / 'preprocessing.pt', map_location='cpu', weights_only=False)
    require(preprocessing['seed'] == config['preprocessing_seed'], 'Preprocessing seed mismatch')
    x = np.load(args.data_root / 'X_num_test.npy', allow_pickle=False)
    y = np.load(args.data_root / 'Y_test.npy', allow_pickle=False).reshape(-1)
    if config['quick']:
        indices = np.random.default_rng(0).permutation(len(y))[:128]
        x, y = x[indices], y[indices]
    features = np.nan_to_num(preprocessing['transformer'].transform(x)).astype(np.float32)
    features = torch.from_numpy(features[:, preprocessing['keep_features']].copy())
    shapes = read_json(run / 'data_shapes.json')
    require(
        shapes['test']['x_num'] == list(features.shape) and shapes['test']['y'] == [len(y), 1],
        'Recorded test dimensions differ',
    )
    summary = read_json(run / 'summary.json')
    require(
        summary['status'] == 'complete' and summary['config'] == config,
        'Incomplete or foreign summary',
    )
    summary_methods = summary['methods']
    require(
        len(summary_methods) == len(methods)
        and {r['method'] for r in summary_methods} == set(methods),
        'Summary method count differs',
    )
    by_method = {r['method']: r for r in summary_methods}
    rows = {}
    for method in methods:
        scores = []
        for seed in seeds:
            directory = run / method
            row = read_json(directory / f'seed-{seed}.json')
            require(
                row['seed'] == seed and row['method'] == method, f'Foreign result: {method}/{seed}'
            )
            with np.load(directory / f'seed-{seed}-predictions.npz', allow_pickle=False) as saved:
                prediction = saved['y_pred'].reshape(-1)
                require(
                    np.array_equal(saved['y_true'].reshape(-1), y),
                    f'Test labels differ: {method}/{seed}',
                )
            require(prediction.shape == y.shape, f'Prediction dimensions differ: {method}/{seed}')
            score = rmse(y, prediction)
            check_close(score, row['test_rmse'], f'RMSE {method}/{seed}', rtol=1e-12, atol=0)
            replay, metadata = replay_predictor(
                directory / f'seed-{seed}-predictor.pt',
                features,
                preprocessing,
                device,
                method == 'upstream',
            )
            require(
                metadata['selected_indices'] == row['selected_indices']
                and metadata['member_steps'] == row['member_steps'],
                f'Predictor metadata differs: {method}/{seed}',
            )
            require(
                len(metadata['selected_indices']) == row['ensemble_members'],
                f'Member count differs: {method}/{seed}',
            )
            maximum = float(
                np.max(np.abs(replay.astype(np.float64) - prediction.astype(np.float64)))
            )
            replay_score = rmse(y, replay)
            evidence['predictions'].append(
                {
                    'method': method,
                    'seed': seed,
                    'rows': len(y),
                    'recorded_rmse': row['test_rmse'],
                    'recomputed_rmse': score,
                    'replayed_rmse': replay_score,
                    'replay_rmse_delta': replay_score - score,
                    'replay_max_abs_difference': maximum,
                    'replay_within_tolerance': maximum <= tolerance,
                }
            )
            require(
                maximum <= tolerance,
                f'Predictor replay differs: {method}/{seed}: {maximum} > {tolerance}',
            )
            scores.append(score)
            rows[(method, seed)] = row
        recorded = by_method[method]
        require(recorded['n_seeds'] == len(seeds), f'Summary seed count differs: {method}')
        check_close(float(np.mean(scores)), recorded['mean_rmse'], f'Mean {method}')
        check_close(float(np.std(scores, ddof=0)), recorded['std_rmse'], f'SD {method}')
        main = read_json(run / method / 'main.json')
        total = main['train_seconds'] + sum(rows[(method, s)]['train_seconds'] for s in seeds)
        check_close(total, recorded['total_train_seconds'], f'Total time {method}', rtol=1e-12)
    with (run / 'per_seed.csv').open(newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    keys = [(r['method'], int(r['seed'])) for r in csv_rows]
    require(
        len(keys) == len(rows) and len(keys) == len(set(keys)) and set(keys) == set(rows),
        'Per-seed CSV has wrong methods/seeds',
    )
    for key, csv_row in zip(keys, csv_rows):
        check_close(float(csv_row['test_rmse']), rows[key]['test_rmse'], f'CSV RMSE {key}')
    with (run / 'comparison.csv').open(newline='') as handle:
        csv_summary = list(csv.DictReader(handle))
    require(
        len(csv_summary) == len(methods) and {r['method'] for r in csv_summary} == set(methods),
        'Comparison CSV has wrong methods',
    )
    for row in csv_summary:
        for field in ('mean_rmse', 'std_rmse', 'total_train_seconds'):
            check_close(
                float(row[field]), by_method[row['method']][field], f'CSV {row["method"]}/{field}'
            )
    if {'upstream', 'own_relu'}.issubset(methods):
        paired = summary['paired_comparison']
        ordered = sorted(seeds)
        require(paired['seeds'] == ordered, 'Paired summary has wrong seeds')
        differences = [
            rows[('own_relu', s)]['test_rmse'] - rows[('upstream', s)]['test_rmse'] for s in ordered
        ]
        ratios = [
            rows[('own_relu', s)]['train_seconds'] / rows[('upstream', s)]['train_seconds']
            for s in ordered
        ]
        check_close(differences, paired['quality_differences'], 'RMSE differences')
        check_close(float(np.mean(differences)), paired['mean_rmse_gap'], 'Mean RMSE difference')
        check_close(ratios, paired['evaluation_time_ratios'], 'Evaluation time ratios')
        check_close(
            by_method['own_relu']['total_train_seconds']
            / by_method['upstream']['total_train_seconds'],
            paired['total_training_time_ratio'],
            'Total training time ratio',
        )
        require(
            paired['statistical_equivalence_established'] is False, 'Unexpected equivalence claim'
        )
        evidence['comparison'] = {
            'quality_differences': differences,
            'mean_rmse_gap': float(np.mean(differences)),
        }
    evidence.update(
        status='passed',
        prediction_files_checked=len(rows),
        expected_prediction_files=len(methods) * len(seeds),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--source-root', type=Path, default=ROOT)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/california')
    parser.add_argument('--prediction-atol', type=float)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or (
        args.prediction_atol is not None
        and (not np.isfinite(args.prediction_atol) or args.prediction_atol < 0)
    ):
        parser.error('Threads must be positive and prediction-atol finite and nonnegative')
    args.source_root = args.source_root.resolve()
    args.data_root = args.data_root.resolve()
    output = args.output or args.run_dir / 'verification.json'
    # Verification must never replace a recorded experiment artifact.
    if output.resolve().is_relative_to(args.run_dir.resolve()) and not output.name.startswith(
        'verification'
    ):
        parser.error('An output inside the run directory must start with verification')
    evidence = {
        'status': 'failed',
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'device': args.device,
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'sklearn': sklearn.__version__,
        'manifests': [],
        'predictions': [],
    }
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
                'status': evidence['status'],
                'output': str(output),
                'predictions_checked': len(evidence['predictions']),
                'error': evidence.get('error'),
            }
        )
    )
    return 0 if evidence['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
