#!/usr/bin/env python3
"""Compare base architectures using independent, paired full TabPack runs.

The final test set is evaluated once per fitted variant. Single-network candidates
are selected using validation RMSE, never test RMSE. This evaluates the complete
selection procedure, unlike the paper's conditional re-training protocol.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'vendor/tabpack/src'))

import numpy as np
import sklearn
import torch

from seminar_tabpack import load_raw, preprocess, sample_hyperparameters, validate_sources
from run_colab_reproduction import check_muon
from run_comparison import (
    inference_time,
    matched_single,
    predict,
    rmse,
    save_json,
    save_torch,
    train_method,
)


VARIANTS = {
    'relu': (384, 'relu'),
    'gelu': (384, 'gelu'),
    'silu': (384, 'silu'),
    'width_256': (256, 'relu'),
    'width_512': (512, 'relu'),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(directory, names, fingerprint):
    """Write the completion record last; only complete directories are reusable."""
    save_json(
        directory / 'manifest.json',
        {'fingerprint': fingerprint, 'files': {name: digest(directory / name) for name in names}},
    )


def verify(directory, names, fingerprint):
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest.get('fingerprint') != fingerprint or set(manifest.get('files', {})) != set(names):
        raise ValueError(f'Artifact manifest mismatch: {directory}')
    for name in names:
        path = directory / name
        if not path.is_file() or digest(path) != manifest['files'][name]:
            raise ValueError(f'Artifact missing or corrupted: {path}')


def staging(parent, name):
    return Path(tempfile.mkdtemp(prefix=f'.{name}-partial-', dir=parent))


def save_predictions(path, y_true, y_pred):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, y_true=y_true, y_pred=y_pred)
    temporary.replace(path)


def verify_prediction(directory, y_test, row):
    with np.load(directory / 'predictions.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['y_true'], y_test)
        np.testing.assert_allclose(rmse(y_test, saved['y_pred']), row['test_rmse'], rtol=1e-12)


def evaluate(predictor, split, raw_target, target_mean, target_std, device):
    prediction = predict(predictor, split['x_num'], device)
    prediction = prediction * target_std + target_mean
    return rmse(raw_target, prediction), prediction


def fit(hps, seed, width, activation, datasets, device, dtype, max_epochs, single=False):
    return train_method(
        'own',
        datasets,
        copy.deepcopy(hps),
        device=device,
        seed=seed,
        max_epochs=max_epochs,
        width=width,
        activation=activation,
        bounds=None,
        single=single,
        muon_dtype=dtype,
    )


def write_rows(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    source = validate_sources(ROOT)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Choose a GPU runtime or --device cpu.')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable.')
    torch.set_num_threads(args.threads)
    compatibility = check_muon(device)
    if device.type == 'mps':
        compatibility = {
            'effective_dtype': args.mps_muon_dtype,
            'adapted': args.mps_muon_dtype != 'bfloat16',
            'probe': 'not_performed',
            'reason': 'explicit MPS dtype',
        }
    environment = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'sklearn': sklearn.__version__,
        'device': str(device),
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'muon': compatibility,
        'mps_fallback': (
            os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') if device.type == 'mps' else None
        ),
    }
    chosen_variants = [name for name in VARIANTS if name in args.variants]
    if 'single_matched' in args.variants and 'relu' not in chosen_variants:
        chosen_variants.insert(0, 'relu')
    config = {
        'variants': chosen_variants
        + (['single_matched'] if 'single_matched' in args.variants else []),
        'dataset': 'California Housing',
        'quick': args.quick,
        'main_seeds': args.main_seeds,
        'n_models': args.n_models,
        'single_trials': args.single_trials,
        'max_epochs': args.max_epochs,
        'evidence_level': (
            'smoke'
            if args.quick
            else 'capped_exploratory' if args.max_epochs is not None else 'full'
        ),
        'environment': environment,
        'sources': source,
        'source_hashes': {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in [
                'src/tabpack_own.py',
                'src/own_training.py',
                'src/seminar_tabpack.py',
                'scripts/run_comparison.py',
                'scripts/run_colab_reproduction.py',
                'scripts/run_architecture_study.py',
            ]
        },
        'protocol': 'independent full selection per seed; single HP selected on validation',
        'timing': 'train plus predictor creation; inference measured separately; tuning time includes all single trials',
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    output = args.output or ROOT / 'results/architecture' / fingerprint
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Output directory belongs to another experiment configuration')
    if not config_path.exists():
        if any(output.iterdir()):
            raise ValueError('Refusing to initialize a nonempty output directory')
        save_json(config_path, config)
    if args.max_epochs is not None and not args.quick:
        print('CAPPED EXPLORATORY RUN: epochs are limited; not a full experiment.', flush=True)
    raw = load_raw(ROOT, include_test=True)
    if args.quick:
        for split, size in {'train': 256, 'val': 64, 'test': 128}.items():
            indices = np.random.default_rng(0).permutation(len(raw[split]['y']))[:size]
            raw[split] = {key: value[indices] for key, value in raw[split].items()}
        print(
            'Smoke check only: reduced data and a single epoch; not research results.', flush=True
        )
    datasets, preprocessing = preprocess(raw, seed=0)
    prep = output / 'preprocessing.pt'
    prep_manifest = output / 'preprocessing.manifest.json'
    if prep_manifest.exists():
        if not prep.is_file() or json.loads(prep_manifest.read_text()) != {
            'sha256': digest(prep),
            'fingerprint': fingerprint,
        }:
            raise ValueError(f'Preprocessing artifact missing or corrupted: {prep}')
    elif prep.exists():
        raise ValueError(f'Unsealed preprocessing artifact: {prep}')
    else:
        save_torch(prep, preprocessing)
        save_json(prep_manifest, {'sha256': digest(prep), 'fingerprint': fingerprint})
    mean, std = preprocessing['y_mean'], preprocessing['y_std']
    y_val = raw['val']['y'].reshape(-1)
    y_test = raw['test']['y'].reshape(-1)
    rows = []
    for seed in args.main_seeds:
        hps = sample_hyperparameters(args.n_models, seed)
        seed_dir = output / f'seed-{seed}'
        seed_dir.mkdir(exist_ok=True)
        hp_path = seed_dir / 'initial_hyperparameters.json'
        if hp_path.exists():
            if json.loads(hp_path.read_text()) != hps:
                raise ValueError(f'Initial hyperparameters corrupted: {hp_path}')
        else:
            save_json(hp_path, hps)
        baseline_count = None
        for name in chosen_variants:
            width, activation = VARIANTS[name]
            result_dir = seed_dir / name
            row_path = result_dir / 'result.json'
            artifact_names = [
                'result.json',
                'predictions.npz',
                'history.json',
                'selected_hyperparameters.json',
                'predictor.pt',
            ]
            if result_dir.exists():
                verify(result_dir, artifact_names, fingerprint)
                row = json.loads(row_path.read_text())
                verify_prediction(result_dir, y_test, row)
            else:
                stage = staging(seed_dir, name)
                print(f'Seed {seed}: training {name}', flush=True)
                trained = fit(
                    hps,
                    seed,
                    width,
                    activation,
                    datasets,
                    device,
                    compatibility['effective_dtype'],
                    args.max_epochs,
                )
                predictor = trained['predictor']
                val_rmse, _ = evaluate(predictor, datasets['val'], y_val, mean, std, device)
                test_rmse, prediction = evaluate(
                    predictor, datasets['test'], y_test, mean, std, device
                )
                row = {
                    'seed': seed,
                    'variant': name,
                    'validation_rmse': val_rmse,
                    'test_rmse': test_rmse,
                    'train_seconds': trained['measurement']['train_seconds'],
                    'peak_gpu_allocated_mib': trained['measurement']['peak_gpu_allocated_mib'],
                    'peak_gpu_reserved_mib': trained['measurement']['peak_gpu_reserved_mib'],
                    'logical_initial_parameters': trained['parameter_count'],
                    'logical_final_parameters': trained['final_parameter_count'],
                    'physical_final_parameters': sum(p.numel() for p in predictor.parameters()),
                    'selected_count': len(trained['selected_indices']),
                    **inference_time(predictor, datasets['test']['x_num'], device, False, 20),
                }
                save_predictions(stage / 'predictions.npz', y_test, prediction)
                save_json(stage / 'history.json', trained['history'])
                save_json(
                    stage / 'selected_hyperparameters.json', trained['selected_hyperparameters']
                )
                save_torch(
                    stage / 'predictor.pt',
                    {
                        'state_dict': predictor.cpu().state_dict(),
                        'hyperparameters': trained['selected_hyperparameters'],
                        'shape_bounds': trained['shape_bounds'],
                        'single': False,
                    },
                )
                save_json(stage / 'result.json', row)
                seal(stage, artifact_names, fingerprint)
                stage.rename(result_dir)
                del trained, predictor
                gc.collect()
            if name == 'relu':
                baseline_count = row['logical_final_parameters']
            rows.append(row)
        if 'single_matched' in args.variants:
            # Each trial uses a different sampled optimizer/regularization configuration.
            # The architecture is parameter-matched to this seed's selected ensemble.
            single_dir = seed_dir / 'single_matched'
            single_dir.mkdir(exist_ok=True)
            final_dir = single_dir / 'final'
            final_names = [
                'result.json',
                'predictions.npz',
                'trials.json',
                'matching.json',
                'predictor.pt',
            ]
            if final_dir.exists():
                verify(final_dir, final_names, fingerprint)
                for trial in range(args.single_trials):
                    verify(single_dir / f'trial-{trial}', ['trial.json', 'trained.pt'], fingerprint)
                row = json.loads((final_dir / 'result.json').read_text())
                verify_prediction(final_dir, y_test, row)
            else:
                trials = []
                for trial in range(args.single_trials):
                    one_hp, single_width = matched_single(
                        [hps[trial]], baseline_count, raw['train']['x_num'].shape[1]
                    )
                    trial_dir = single_dir / f'trial-{trial}'
                    trial_names = ['trial.json', 'trained.pt']
                    if trial_dir.exists():
                        verify(trial_dir, trial_names, fingerprint)
                        record = json.loads((trial_dir / 'trial.json').read_text())
                        if (
                            record['hyperparameters'] != one_hp[0]
                            or record['width'] != single_width
                        ):
                            raise ValueError(f'Trial settings do not match: {trial_dir}')
                        print(f'Seed {seed}: verified and reused single trial {trial}', flush=True)
                    else:
                        stage = staging(single_dir, f'trial-{trial}')
                        print(
                            f'Seed {seed}: single-network candidate {trial + 1}/{args.single_trials}, width {single_width}',
                            flush=True,
                        )
                        trained = fit(
                            one_hp,
                            seed,
                            None,
                            'relu',
                            datasets,
                            device,
                            compatibility['effective_dtype'],
                            args.max_epochs,
                            single=True,
                        )
                        val_rmse, _ = evaluate(
                            trained['predictor'], datasets['val'], y_val, mean, std, device
                        )
                        record = {
                            'trial': trial,
                            'width': single_width,
                            'validation_rmse': val_rmse,
                            'hyperparameters': one_hp[0],
                            **trained['measurement'],
                        }
                        trained['predictor'].cpu()
                        save_torch(stage / 'trained.pt', trained)
                        save_json(stage / 'trial.json', record)
                        seal(stage, trial_names, fingerprint)
                        stage.rename(trial_dir)
                        del trained
                        gc.collect()
                    trials.append(record)
                best = min(trials, key=lambda item: item['validation_rmse'])
                # This file is produced by this script and its SHA-256 was checked above.
                # Loading pickle-based PyTorch files from untrusted parties is unsafe.
                best_path = single_dir / f"trial-{best['trial']}" / 'trained.pt'
                trained = torch.load(best_path, map_location='cpu', weights_only=False)
                predictor = trained['predictor'].to(device)
                test_rmse, prediction = evaluate(
                    predictor, datasets['test'], y_test, mean, std, device
                )
                row = {
                    'seed': seed,
                    'variant': 'single_matched',
                    'validation_rmse': best['validation_rmse'],
                    'test_rmse': test_rmse,
                    'train_seconds': sum(t['train_seconds'] for t in trials),
                    'peak_gpu_allocated_mib': max(
                        (
                            t['peak_gpu_allocated_mib']
                            for t in trials
                            if t['peak_gpu_allocated_mib'] is not None
                        ),
                        default=None,
                    ),
                    'peak_gpu_reserved_mib': max(
                        (
                            t['peak_gpu_reserved_mib']
                            for t in trials
                            if t['peak_gpu_reserved_mib'] is not None
                        ),
                        default=None,
                    ),
                    'logical_initial_parameters': trained['parameter_count'],
                    'logical_final_parameters': trained['final_parameter_count'],
                    'physical_final_parameters': sum(p.numel() for p in predictor.parameters()),
                    'selected_count': 1,
                    **inference_time(predictor, datasets['test']['x_num'], device, False, 20),
                }
                stage = staging(single_dir, 'final')
                save_json(stage / 'trials.json', trials)
                save_json(
                    stage / 'matching.json',
                    {
                        'target_final_ensemble_parameters': baseline_count,
                        'single_parameters': trained['parameter_count'],
                        'width': best['width'],
                        'relative_gap': (trained['parameter_count'] - baseline_count)
                        / baseline_count,
                    },
                )
                save_torch(
                    stage / 'predictor.pt',
                    {
                        'state_dict': predictor.cpu().state_dict(),
                        'hyperparameters': trained['selected_hyperparameters'],
                        'single': True,
                    },
                )
                save_predictions(stage / 'predictions.npz', y_test, prediction)
                save_json(stage / 'result.json', row)
                seal(stage, final_names, fingerprint)
                stage.rename(final_dir)
                del trained, predictor
                gc.collect()
            rows.append(row)
        write_rows(output / 'per_run.csv', rows)
    summary = []
    for name in config['variants']:
        group = [row for row in rows if row['variant'] == name]
        scores = [row['test_rmse'] for row in group]
        summary.append(
            {
                'variant': name,
                'n_independent_runs': len(group),
                'test_rmse_mean': float(np.mean(scores)),
                'test_rmse_sd': float(np.std(scores)),
                'train_seconds_mean': float(np.mean([r['train_seconds'] for r in group])),
            }
        )
    write_rows(output / 'summary.csv', summary)
    print(f'Complete. Results: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cuda')
    parser.add_argument(
        '--quick', action='store_true', help='Reduced data and one epoch; pipeline check only'
    )
    parser.add_argument('--mps-muon-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--n-models', type=int, default=16)
    parser.add_argument(
        '--variants',
        nargs='+',
        choices=[*VARIANTS, 'single_matched'],
        default=[*VARIANTS, 'single_matched'],
    )
    parser.add_argument('--main-seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--single-trials', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument(
        '--max-epochs',
        type=int,
        default=None,
        help='For smoke checks only; leave unset for results',
    )
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.quick:
        args.max_epochs = 1
    if args.n_models < 1 or not 1 <= args.single_trials <= args.n_models:
        parser.error('Require 1 <= single-trials <= n-models')
    if len(set(args.main_seeds)) != len(args.main_seeds) or any(s < 0 for s in args.main_seeds):
        parser.error('Main seeds must be unique nonnegative integers')
    if args.max_epochs is not None and args.max_epochs < 1:
        parser.error('max-epochs must be positive')
    run(args)
