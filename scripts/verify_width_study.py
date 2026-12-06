#!/usr/bin/env python3
"""Validate trusted width-study artifacts and replay saved models, without training.

Model/preprocessing files are Python pickles: use only trusted project archives.
The default source tree is the exact source snapshot stored with the run.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import sklearn
import torch

WIDTHS = (256, 384, 512)
RUN_FILES = [
    'row.json',
    'predictor.pt',
    'predictions.npz',
    'ensemble_history.json',
    'model_history.json',
]


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), f'Path escapes artifact directory: {name}')
    return path


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def verify_marker(directory, phase, names, expected_fingerprint):
    marker = directory / f'{phase}-complete.json'
    content = read_json(marker)
    require(content['fingerprint'] == expected_fingerprint, f'Foreign fingerprint: {marker}')
    require(set(content['files']) == set(names), f'Wrong completion file set: {marker}')
    for name, digest in content['files'].items():
        path = safe_path(directory, name)
        require(path.is_file() and sha256(path) == digest, f'Missing or changed artifact: {path}')
    return {'path': str(marker), 'files_checked': len(names)}


def rmse(y, prediction):
    y, prediction = np.asarray(y, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    require(
        y.shape == prediction.shape and np.isfinite(y).all() and np.isfinite(prediction).all(),
        'RMSE needs equal finite arrays',
    )
    return float(np.sqrt(np.mean((prediction - y) ** 2)))


def diversity(y, prediction, members):
    """Descriptive diagnostics of the selected checkpoints, not the initial pool."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    members = np.asarray(members, dtype=np.float64)
    require(
        members.ndim == 2 and members.shape[0] == len(y) and members.shape[1] > 0,
        'Expected member predictions [objects, selected checkpoints]',
    )
    require(np.isfinite(members).all(), 'Nonfinite member predictions')
    individual = np.sqrt(np.mean((members - y[:, None]) ** 2, axis=0))
    residuals = members - y[:, None]
    centered = residuals - residuals.mean(axis=0)
    norms = np.sqrt(np.sum(centered**2, axis=0))
    valid = norms > 0
    correlations = []
    for left in range(members.shape[1]):
        for right in range(left + 1, members.shape[1]):
            if valid[left] and valid[right]:
                value = float(centered[:, left] @ centered[:, right] / (norms[left] * norms[right]))
                correlations.append(float(np.clip(value, -1.0, 1.0)))
    ensemble_rmse = rmse(y, np.asarray(prediction).reshape(-1))
    return {
        'ensemble_rmse': ensemble_rmse,
        'individual_rmse': individual.tolist(),
        'mean_individual_rmse': float(individual.mean()),
        'ensemble_gain_vs_mean_individual_rmse': float(individual.mean()) - ensemble_rmse,
        'mean_pairwise_residual_correlation': (
            float(np.mean(correlations)) if correlations else None
        ),
        'valid_correlation_pairs': len(correlations),
        'total_checkpoint_pairs': members.shape[1] * (members.shape[1] - 1) // 2,
        'constant_residual_members': int((~valid).sum()),
        'mean_prediction_disagreement_std': float(members.std(axis=1, ddof=0).mean()),
        'ensemble_members': int(members.shape[1]),
    }


def check_close(actual, expected, description, atol=1e-12):
    require(
        np.isfinite(actual).all()
        and np.isfinite(expected).all()
        and np.allclose(actual, expected, rtol=0, atol=atol),
        f'{description} differs',
    )


def validate_source_and_data(run, config, source_root, data_root):
    snapshot = run / 'source_snapshot'
    for name, digest in config['source_hashes'].items():
        require(sha256(safe_path(snapshot, name)) == digest, f'Changed archived source: {name}')
        require(sha256(safe_path(source_root, name)) == digest, f'Imported source differs: {name}')
    upstream = read_json(snapshot / 'vendor/SOURCE.json')
    require(upstream['commit'] == config['sources']['code_commit'], 'Upstream commit differs')
    for item in upstream['files']:
        name = 'vendor/tabpack/' + item['path']
        archived = safe_path(snapshot, name)
        raw = archived.read_bytes()
        blob = b'blob ' + str(len(raw)).encode() + b'\0' + raw
        require(
            hashlib.sha1(blob).hexdigest() == item['git_blob_sha1'],
            f'Upstream blob differs: {name}',
        )
        require(
            sha256(safe_path(source_root, name)) == sha256(archived),
            f'Imported upstream differs: {name}',
        )
    provenance = read_json(snapshot / 'data/california/SOURCE.json')
    require(
        provenance['hf_revision'] == config['sources']['data_revision'], 'Data revision differs'
    )
    for item in provenance['files']:
        path = data_root / Path(item['path']).name
        require(
            path.stat().st_size == item['size'] and sha256(path) == item['sha256'],
            f'Canonical data differs: {path.name}',
        )
    require((run / 'environment-pip-freeze.txt').is_file(), 'Missing package snapshot')
    sys.path[:0] = [
        str(source_root / 'src'),
        str(source_root / 'vendor/tabpack/src'),
        str(source_root / 'scripts'),
    ]
    for name in ('tabpack_own', 'own_training', 'seminar_tabpack'):
        module = importlib.import_module(name)
        require(
            Path(module.__file__).resolve().is_relative_to(source_root.resolve()),
            f'Module loaded from an unverified tree: {name}',
        )
    return len(config['source_hashes']) + len(upstream['files']), len(provenance['files'])


@torch.inference_mode()
def replay(saved, features, preprocessing, device):
    predictor = saved['predictor'].to(device).eval()
    require(hasattr(predictor, 'model_pack'), 'Expected own packed ensemble predictor')
    ensemble, members = [], []
    for batch in features.split(512):
        outputs = predictor.model_pack(batch.to(device))
        require(outputs.ndim == 3 and outputs.shape[-1] == 1, 'Unexpected member output shape')
        ensemble.append(outputs.mean(dim=0).detach().cpu().numpy().reshape(-1))
        members.append(outputs[..., 0].T.detach().cpu().numpy())
    scale, shift = preprocessing['y_std'], preprocessing['y_mean']
    return np.concatenate(ensemble) * scale + shift, np.concatenate(members) * scale + shift


def validate_protocol_grid(config):
    require(config['widths'] == list(WIDTHS) and config['activation'] == 'relu', 'Wrong width grid')
    require(config['preprocessing_seed'] == 0, 'Wrong preprocessing seed')
    require(config['selection_seeds'] == [10, 20, 30], 'Expected frozen seeds 10/20/30')
    require(config['n_models'] == (2 if config['quick'] else 16), 'Wrong candidate count')
    require(config['max_epochs'] == (2 if config['quick'] else None), 'Wrong epoch cap')
    require(config['batch_size'] == 256 and config['eval_batch_size'] == 512, 'Wrong batch sizes')
    require(
        config['individual_patience'] == 16
        and config['ensemble_patience'] == 32
        and config['max_ensemble_size'] == 32,
        'Wrong stopping or ensemble configuration',
    )


def load_config_and_markers(run):
    config = read_json(run / 'config.json')
    require(
        config['artifact_schema'] == 1 and config['study'] == 'width_full_selection',
        'Wrong study schema',
    )
    require(
        config['widths'] == list(WIDTHS) and config['activation'] == 'relu',
        'Expected ReLU widths 256/384/512',
    )
    seeds = config['selection_seeds']
    validate_protocol_grid(config)
    require(
        seeds and len(set(seeds)) == len(seeds) and all(type(s) is int and s >= 0 for s in seeds),
        'Invalid selection seeds',
    )
    fp = fingerprint(config)
    markers = [
        verify_marker(
            run,
            'inputs',
            ['preprocessing.pt', 'initial_hyperparameters.json', 'data_shapes.json'],
            fp,
        ),
        verify_marker(run, 'experiment', ['config.json', 'summary.json', 'metrics.csv'], fp),
    ]
    for width in WIDTHS:
        for seed in seeds:
            markers.append(
                verify_marker(run / f'width-{width}' / f'seed-{seed}', 'run', RUN_FILES, fp)
            )
    summary = read_json(run / 'summary.json')
    require(
        summary['status'] == 'complete' and summary['config'] == config,
        'Incomplete or foreign summary',
    )
    rows = {(row['width'], row['selection_seed']): row for row in summary['rows']}
    expected_keys = {(width, seed) for width in WIDTHS for seed in seeds}
    require(
        set(rows) == expected_keys and len(rows) == len(summary['rows']),
        'Missing or duplicate summary runs',
    )
    for key, row in rows.items():
        require(
            row == read_json(run / f'width-{key[0]}' / f'seed-{key[1]}' / 'row.json'),
            f'Summary row differs: {key}',
        )
        require(row['fingerprint'] == fp, f'Foreign run: {key}')
    expected_order = [
        {'selection_seed': seed, 'width': WIDTHS[(position + index) % 3]}
        for index, seed in enumerate(seeds)
        for position in range(3)
    ]
    require(config['execution_order'] == expected_order, 'Unbalanced execution order')
    for position, condition in enumerate(expected_order, 1):
        row = rows[(condition['width'], condition['selection_seed'])]
        require(row['execution_position'] == position, 'Execution position differs')
        require(row['activation'] == 'relu', 'Wrong row activation')
        require(len(row['initial_parameter_sha256']) == 64, 'Missing initialization hash')
    require(
        summary['completed_training_runs'] == len(rows)
        and summary['expected_training_runs'] == len(rows),
        'Wrong completed training count',
    )
    require(
        config['conditional_retrainings'] == summary['conditional_retrainings'] == 0,
        'Unexpected conditional retraining',
    )
    with (run / 'metrics.csv').open(newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    require(len(csv_rows) == len(rows), 'CSV row count differs')
    csv_keys = [(int(r['width']), int(r['selection_seed'])) for r in csv_rows]
    require(
        set(csv_keys) == expected_keys and len(set(csv_keys)) == len(csv_keys),
        'CSV run keys differ',
    )
    for key, csv_row in zip(csv_keys, csv_rows, strict=True):
        for field in (
            'rmse_test',
            'rmse_val',
            'train_seconds',
            'initial_logical_parameters',
            'initial_physical_parameters',
            'final_logical_parameters',
            'final_physical_parameters',
        ):
            check_close(float(csv_row[field]), rows[key][field], f'CSV {key} {field}')
    return config, fp, rows, markers


def validate_model_width(pack, width):
    require(pack.n_models > 0 and len(pack.specs) == pack.n_models, 'Empty or malformed model pack')
    require(
        all(spec['width'] == width and spec['activation'] == 'relu' for spec in pack.specs),
        'Saved model width or activation differs',
    )
    require(pack.shape_bounds['width'] == width, 'Physical width bound differs')


def initialization_audit(hyperparameters, seed, width, features):
    """Independently reconstruct CPU initialization; different widths need not match."""
    from tabpack_own import PackedMLP

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        pack = PackedMLP(
            hyperparameters, n_features=features, d_out=1, width=width, activation='relu'
        )
        digest = hashlib.sha256()
        for name, parameter in pack.named_parameters():
            array = parameter.detach().cpu().numpy()
            digest.update(name.encode())
            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())
        return {
            'sha256': digest.hexdigest(),
            'logical': pack.parameter_count(logical=True),
            'physical': sum(p.numel() for p in pack.parameters()),
        }


def verify(args, evidence):
    run = args.run_dir.resolve()
    config, fp, rows, markers = load_config_and_markers(run)
    evidence.update(fingerprint=fp, quick=config['quick'], manifests=markers, run_dir=str(run))
    source_root = (args.source_root or run / 'source_snapshot').resolve()
    source_count, data_count = validate_source_and_data(run, config, source_root, args.data_root)
    evidence.update(source_files_checked=source_count, canonical_data_files_checked=data_count)
    from seminar_tabpack import sample_hyperparameters

    hps = read_json(run / 'initial_hyperparameters.json')
    require(set(hps) == {str(seed) for seed in config['selection_seeds']}, 'Wrong initial HP seeds')
    for seed in config['selection_seeds']:
        require(
            hps[str(seed)] == sample_hyperparameters(config['n_models'], seed),
            f'HP pool differs: {seed}',
        )
    device = torch.device(args.device)
    require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable')
    torch.set_num_threads(args.threads)
    atol = 1e-5
    require(
        args.prediction_atol is None or args.prediction_atol == atol,
        'Frozen replay tolerance is 1e-5',
    )
    evidence['prediction_atol'] = atol
    preprocessing = torch.load(run / 'preprocessing.pt', map_location='cpu', weights_only=False)
    require(preprocessing['seed'] == config['preprocessing_seed'], 'Preprocessing seed differs')
    shapes = read_json(run / 'data_shapes.json')
    canonical = {}
    for split in ('val', 'test'):
        x = np.load(args.data_root / f'X_num_{split}.npy', allow_pickle=False)
        y = np.load(args.data_root / f'Y_{split}.npy', allow_pickle=False).reshape(-1)
        if config['quick']:
            size = shapes[split]['y'][0]
            indices = np.random.default_rng(0).permutation(len(y))[:size]
            x, y = x[indices], y[indices]
        features = np.nan_to_num(preprocessing['transformer'].transform(x)).astype(np.float32)
        features = torch.from_numpy(features[:, preprocessing['keep_features']].copy())
        require(
            shapes[split]['x_num'] == list(features.shape) and shapes[split]['y'] == [len(y), 1],
            f'Wrong {split} dimensions',
        )
        canonical[split] = features, y
    for (width, seed), row in rows.items():
        directory = run / f'width-{width}' / f'seed-{seed}'
        saved = torch.load(directory / 'predictor.pt', map_location='cpu', weights_only=False)
        pack = saved['predictor'].model_pack
        validate_model_width(pack, width)
        initial = initialization_audit(hps[str(seed)], seed, width, canonical['val'][0].shape[1])
        same_initialization_environment = (
            config['environment'].get('system') == platform.system()
            and config['environment'].get('machine') == platform.machine()
            and config['environment']['torch'] == torch.__version__
        )
        if same_initialization_environment:
            require(
                row['initial_parameter_sha256'] == initial['sha256'],
                'Initial parameter hash differs',
            )
        evidence.setdefault('initialization_checks', []).append(
            {
                'width': width,
                'selection_seed': seed,
                'hash_reconstruction_checked': same_initialization_environment,
                'reason': (
                    'same OS, architecture and PyTorch'
                    if same_initialization_environment
                    else 'cross-platform or PyTorch-version initialization bytes are not guaranteed identical'
                ),
                'recorded_sha256': row['initial_parameter_sha256'],
                'locally_reconstructed_sha256': initial['sha256'],
                'logical_and_physical_counts_checked': True,
            }
        )
        require(
            row['initial_hyperparameters_sha256'] == fingerprint(hps[str(seed)]),
            'HP pool hash differs',
        )
        require(
            row['initial_logical_parameters'] == initial['logical'] == row['parameter_count'],
            'Initial logical count differs',
        )
        require(
            row['initial_physical_parameters'] == initial['physical'],
            'Initial physical count differs',
        )
        require(
            row['final_logical_parameters']
            == pack.parameter_count(logical=True)
            == row['final_parameter_count'],
            'Final logical count differs',
        )
        require(
            row['final_physical_parameters'] == sum(p.numel() for p in pack.parameters()),
            'Final physical count differs',
        )

        require(
            saved['selected_indices'] == row['selected_indices']
            and saved['member_steps'] == row['member_steps'],
            f'Predictor selection differs: {width}/{seed}',
        )
        require(
            len(saved['selected_indices']) == row['ensemble_members'],
            'Selected member count differs',
        )
        for index, selected_hp in zip(
            saved['selected_indices'], saved['hyperparameters'], strict=True
        ):
            expected_hp = json.loads(json.dumps(hps[str(seed)][index]))
            expected_hp['model'].update(d_block=width, activation='relu')
            require(
                selected_hp == expected_hp,
                f'Selected hyperparameters differ: {width}/{seed}/{index}',
            )
        with np.load(directory / 'predictions.npz', allow_pickle=False) as arrays:
            expected_names = {
                f'{name}_{split}'
                for split in ('val', 'test')
                for name in ('y_true', 'y_pred', 'member_pred')
            }
            require(set(arrays.files) == expected_names, 'Prediction archive fields differ')
            for split, (features, y) in canonical.items():
                require(
                    np.array_equal(arrays[f'y_true_{split}'].reshape(-1), y),
                    f'Canonical {split} labels differ',
                )
                prediction = arrays[f'y_pred_{split}'].reshape(-1)
                members = arrays[f'member_pred_{split}']
                require(
                    members.shape == (len(y), row['ensemble_members']),
                    'Member prediction dimensions differ',
                )
                check_close(
                    rmse(y, prediction), row[f'rmse_{split}'], f'RMSE {width}/{seed}/{split}'
                )
                check_close(
                    members.mean(axis=1),
                    prediction,
                    f'Ensemble mean {width}/{seed}/{split}',
                    atol=1e-5,
                )
                repeated, repeated_members = replay(saved, features, preprocessing, device)
                max_diff = float(np.max(np.abs(repeated.astype(np.float64) - prediction)))
                max_member_diff = float(
                    np.max(np.abs(repeated_members.astype(np.float64) - members))
                )
                require(
                    max_diff <= atol and max_member_diff <= atol,
                    f'Replay differs: {width}/{seed}/{split}: ensemble={max_diff}, members={max_member_diff}, tolerance={atol}',
                )
                evidence['predictions'].append(
                    {
                        'width': width,
                        'selection_seed': seed,
                        'split': split,
                        'rows': len(y),
                        'recorded_rmse': row[f'rmse_{split}'],
                        'recomputed_rmse': rmse(y, prediction),
                        'replayed_rmse': rmse(y, repeated),
                        'replay_max_abs_difference': max_diff,
                        'member_replay_max_abs_difference': max_member_diff,
                        'diversity': diversity(y, prediction, members),
                    }
                )
        del saved
    evidence.update(
        initialization_hashes_reconstructed=sum(
            item['hash_reconstruction_checked'] for item in evidence['initialization_checks']
        )
    )
    evidence.update(
        status='passed',
        completed_runs=len(rows),
        prediction_files_checked=len(rows),
        split_prediction_arrays_checked=len(evidence['predictions']),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument(
        '--data-root', type=Path, default=Path(__file__).resolve().parents[1] / 'data/california'
    )
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prediction-atol', type=float)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or (
        args.prediction_atol is not None
        and (not np.isfinite(args.prediction_atol) or args.prediction_atol < 0)
    ):
        parser.error('Threads must be positive and tolerance finite and nonnegative')
    output = args.output or args.run_dir / f'verification-{args.device}.json'
    if output.resolve().is_relative_to(args.run_dir.resolve()) and not output.name.startswith(
        'verification'
    ):
        parser.error('Verification must not overwrite experiment artifacts')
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
                'completed_runs': evidence.get('completed_runs', 0),
                'split_arrays_checked': len(evidence['predictions']),
                'output': str(output),
                'error': evidence.get('error'),
            }
        )
    )
    return 0 if evidence['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
