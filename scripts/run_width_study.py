#!/usr/bin/env python3
"""Run a bounded width study: three complete selections per hidden width.

Each seed defines one common hyperparameter pool for widths 256/384/512. The
selected ensemble is evaluated directly; there is no conditional retraining.
Run --quick on CPU to check the pipeline, not to obtain research results.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/tabpack/src')]

import numpy as np
import sklearn
import torch

from run_comparison import (
    Tee,
    check_muon,
    comparison_lock,
    file_sha256,
    inference_time,
    load_raw,
    mark_complete,
    preprocess,
    preserve_sources,
    rmse,
    sample_hyperparameters,
    save_json,
    save_predictor,
    save_torch,
    sync,
    train_method,
    validate_sources,
    verify_complete,
    write_csv,
)
from tabpack_own import PackedMLP

WIDTHS = (256, 384, 512)
INPUT_FILES = ('preprocessing.pt', 'initial_hyperparameters.json', 'data_shapes.json')
RUN_FILES = (
    'row.json',
    'predictor.pt',
    'predictions.npz',
    'ensemble_history.json',
    'model_history.json',
)
EXPERIMENT_FILES = ('config.json', 'summary.json', 'metrics.csv')
SOURCE_FILES = (
    'scripts/run_width_study.py',
    'scripts/run_comparison.py',
    'scripts/verify_width_study.py',
    'scripts/summarize_width_study.py',
    'docs/WIDTH_PROTOCOL.md',
    'scripts/run_colab_reproduction.py',
    'src/own_training.py',
    'src/tabpack_own.py',
    'src/seminar_tabpack.py',
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def execution_order(seeds):
    """Rotate width order so each occupies each position once for three seeds."""
    return [
        {'selection_seed': seed, 'width': WIDTHS[(position + index) % 3]}
        for index, seed in enumerate(seeds)
        for position in range(3)
    ]


def phase_complete(directory, phase, filenames, fingerprint):
    if not verify_complete(directory, phase, fingerprint):
        return False
    marker = json.loads((directory / f'{phase}-complete.json').read_text())
    if set(marker['files']) != set(filenames):
        raise ValueError(f'Wrong artifact set in {directory}/{phase}-complete.json')
    return True


def initial_parameter_audit(hyperparameters, seed, width, features, device):
    """Record initialization and packing without changing the training RNG state.

    Different widths have different shapes and parameter tensors. Their hashes
    are intentionally not expected to match; hyperparameter pools are paired.
    """
    cuda_devices = [device.index or 0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        model = PackedMLP(
            hyperparameters, n_features=features, d_out=1, width=width, activation='relu'
        )
        digest = hashlib.sha256()
        for name, parameter in model.named_parameters():
            array = parameter.detach().cpu().numpy()
            digest.update(name.encode())
            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())
        return {
            'sha256': digest.hexdigest(),
            'logical_parameters': model.parameter_count(logical=True),
            'physical_parameters': sum(p.numel() for p in model.parameters()),
        }


def initial_parameter_hash(hyperparameters, seed, width, activation, features, device):
    """Compatibility wrapper for the shared initialization audit signature."""
    if activation != 'relu':
        raise ValueError('The width study fixes activation to ReLU')
    return initial_parameter_audit(hyperparameters, seed, width, features, device)['sha256']


@torch.inference_mode()
def predict_members(predictor, features, preprocessing, device):
    """Return ensemble [rows] and selected-checkpoint [rows, members] outputs."""
    ensemble, members = [], []
    for batch in features.split(512):
        packed = predictor.model_pack(batch.to(device))
        if packed.ndim != 3 or packed.shape[2] != 1:
            raise ValueError(f'Unexpected packed predictions: {packed.shape}')
        ensemble.append(packed.mean(dim=0).cpu().numpy().reshape(-1))
        members.append(packed[:, :, 0].cpu().numpy().T)
    scale, mean = preprocessing['y_std'], preprocessing['y_mean']
    ensemble = np.concatenate(ensemble) * scale + mean
    members = np.concatenate(members) * scale + mean
    if not np.isfinite(ensemble).all() or not np.isfinite(members).all():
        raise ArithmeticError('Non-finite held-out predictions')
    return ensemble, members


def save_predictions(path, arrays):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def save_summary(output, config, rows, *, complete):
    summary = {
        'status': 'complete' if complete else 'incomplete',
        'config': config,
        'fingerprint': json_hash(config),
        'rows': rows,
        'completed_training_runs': len(rows),
        'expected_training_runs': len(config['execution_order']),
        'conditional_retrainings': 0,
        'statistical_equivalence_established': False,
        'interpretation': 'Exploratory complete-selection comparisons at three matched pool seeds; not an equivalence test.',
    }
    save_json(output / 'summary.json', summary)
    write_csv(output / 'metrics.csv', rows)


def execute(args):
    sources = validate_sources(ROOT)
    device = torch.device(
        'cuda'
        if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto' else args.device
    )
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: select a GPU runtime before the full run')
    torch.set_num_threads(args.threads)
    compatibility = check_muon(device)
    warmup = torch.ones(64, 64, device=device)
    warmup @ warmup
    sync(device)
    del warmup

    config = {
        'artifact_schema': 1,
        'study': 'width_full_selection',
        'quick': args.quick,
        'widths': list(WIDTHS),
        'activation': 'relu',
        'selection_seeds': args.seeds,
        'preprocessing_seed': 0,
        'n_models': 2 if args.quick else args.n_models,
        'max_epochs': 2 if args.quick else None,
        'batch_size': 256,
        'eval_batch_size': 512,
        'individual_patience': 16,
        'ensemble_patience': 32,
        'max_ensemble_size': 32,
        'conditional_retrainings': 0,
        'quick_split_limits': {'train': 256, 'val': 64, 'test': 128} if args.quick else None,
        'execution_order': execution_order(args.seeds),
        'sources': sources,
        'muon': compatibility,
        'source_hashes': {name: file_sha256(ROOT / name) for name in SOURCE_FILES},
        'environment': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'system': platform.system(),
            'machine': platform.machine(),
            'numpy': np.__version__,
            'sklearn': sklearn.__version__,
            'device': str(device),
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'cuda': torch.version.cuda,
            'threads': args.threads,
        },
        'seed_interpretation': 'Same sampled hyperparameter pool and nominal training seed within each comparison; width changes parameter shapes and initialization. RNG streams and stopping can diverge.',
        'timing_boundary': 'Train/val device transfer, training, progress logging and predictor materialization; excludes preprocessing, initialization audit, evaluation and post-training serialization.',
        'diversity_scope': 'Selected checkpoints only, not the full initial candidate pool; compute separately for validation and test.',
    }
    fingerprint = json_hash(config)
    output = (args.run_dir or ROOT / 'results/width' / fingerprint[:20]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Output directory belongs to another configuration')
    save_json(config_path, config)
    preserve_sources(output, config)

    raw = load_raw(ROOT, include_test=True)
    if args.quick:
        for split, limit in config['quick_split_limits'].items():
            indices = np.random.default_rng(0).permutation(len(raw[split]['y']))[:limit]
            raw[split] = {key: value[indices] for key, value in raw[split].items()}
    datasets, preprocessing = preprocess(raw, seed=config['preprocessing_seed'])
    pools = {str(seed): sample_hyperparameters(config['n_models'], seed) for seed in args.seeds}
    if not phase_complete(output, 'inputs', INPUT_FILES, fingerprint):
        save_torch(output / 'preprocessing.pt', preprocessing)
        save_json(output / 'initial_hyperparameters.json', pools)
        save_json(
            output / 'data_shapes.json',
            {
                split: {key: list(value.shape) for key, value in values.items()}
                for split, values in datasets.items()
            },
        )
        mark_complete(output, 'inputs', INPUT_FILES, fingerprint)

    # Only train and validation are passed into the fitting function.
    fitting_data = {split: datasets[split] for split in ('train', 'val')}
    rows = []
    with (output / 'run.log').open('a') as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        for position, condition in enumerate(config['execution_order'], start=1):
            seed, width = condition['selection_seed'], condition['width']
            directory = output / f'width-{width}' / f'seed-{seed}'
            directory.mkdir(parents=True, exist_ok=True)
            hps = pools[str(seed)]
            initial = initial_parameter_audit(
                hps, seed, width, datasets['train']['x_num'].shape[1], device
            )
            initial_hash = initial['sha256']
            if phase_complete(directory, 'run', RUN_FILES, fingerprint):
                row = json.loads((directory / 'row.json').read_text())
                if (
                    row['width'] != width
                    or row['activation'] != 'relu'
                    or row['selection_seed'] != seed
                    or row['initial_parameter_sha256'] != initial_hash
                ):
                    raise ValueError(f'Foreign saved result in {directory}')
                print(f'Reusing verified phase: seed {seed}, width {width}', flush=True)
            else:
                print(
                    f'[{position}/{len(config["execution_order"])}] seed {seed}, width {width}: complete selection',
                    flush=True,
                )
                started = utc_now()
                trained = train_method(
                    'own',
                    fitting_data,
                    hps,
                    device=device,
                    seed=seed,
                    max_epochs=config['max_epochs'],
                    width=width,
                    activation='relu',
                    bounds=None,
                    single=False,
                    muon_dtype=compatibility['effective_dtype'],
                )
                training_finished = utc_now()
                predictor = trained['predictor'].eval()
                arrays = {}
                for split in ('val', 'test'):
                    ensemble, members = predict_members(
                        predictor, datasets[split]['x_num'], preprocessing, device
                    )
                    arrays[f'y_true_{split}'] = raw[split]['y'].reshape(-1)
                    arrays[f'y_pred_{split}'] = ensemble
                    arrays[f'member_pred_{split}'] = members
                row = {
                    **condition,
                    'activation': 'relu',
                    'fingerprint': fingerprint,
                    'execution_position': position,
                    'started_utc': started,
                    'finished_training_utc': training_finished,
                    'initial_parameter_sha256': initial_hash,
                    'initial_hyperparameters_sha256': json_hash(hps),
                    'rmse_val': rmse(arrays['y_true_val'], arrays['y_pred_val']),
                    'rmse_test': rmse(arrays['y_true_test'], arrays['y_pred_test']),
                    **trained['measurement'],
                    'n_epochs': int(trained['n_epochs']),
                    'train_steps': int(trained['train_steps']),
                    'ensemble_members': len(trained['selected_indices']),
                    'selected_indices': trained['selected_indices'],
                    'member_steps': trained['member_steps'],
                    'initial_logical_parameters': int(initial['logical_parameters']),
                    'initial_physical_parameters': int(initial['physical_parameters']),
                    'final_logical_parameters': predictor.model_pack.parameter_count(logical=True),
                    'final_physical_parameters': sum(
                        p.numel() for p in predictor.model_pack.parameters()
                    ),
                    'parameter_count': int(trained['parameter_count']),
                    'final_parameter_count': int(trained['final_parameter_count']),
                    **inference_time(
                        predictor, datasets['test']['x_num'], device, False, 5 if args.quick else 20
                    ),
                }
                if (
                    row['initial_logical_parameters'] != row['parameter_count']
                    or row['final_logical_parameters'] != row['final_parameter_count']
                ):
                    raise ValueError('Logical parameter audit disagrees with training')
                save_predictor(directory / 'predictor.pt', trained)
                save_predictions(directory / 'predictions.npz', arrays)
                save_json(directory / 'ensemble_history.json', trained['history'])
                save_json(directory / 'model_history.json', trained['model_history'])
                save_json(directory / 'row.json', row)
                mark_complete(directory, 'run', RUN_FILES, fingerprint)
                del predictor, trained, arrays
                gc.collect()
            rows.append(row)
            save_summary(output, config, rows, complete=False)
        save_summary(output, config, rows, complete=True)
        mark_complete(output, 'experiment', EXPERIMENT_FILES, fingerprint)
        print(f'Complete: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--n-models', type=int, default=16)
    parser.add_argument('--seeds', type=int, nargs='+', default=[10, 20, 30])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    if args.n_models < 1 or args.threads < 1 or len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error('Use positive model/thread counts and exactly three distinct selection seeds')
    if any(seed < 0 for seed in args.seeds):
        parser.error('Selection seeds must be nonnegative')
    if args.seeds != [10, 20, 30] or (not args.quick and args.n_models != 16):
        parser.error('The frozen width protocol requires N=16 and seeds 10 20 30 in this order')
    # Shares the comparison checkout lock, so the earlier comparison cannot overlap.
    with comparison_lock():
        execute(args)


if __name__ == '__main__':
    main()
