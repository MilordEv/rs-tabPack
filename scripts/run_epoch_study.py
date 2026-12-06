#!/usr/bin/env python3
"""Compare packed updates with sequential model epochs using the same online selection.

Every condition performs an independent complete selection. A separate fixed-epoch
benchmark holds training work constant. --quick is a small technical CPU check.
Completed seed pairs are archived immediately with source, data and SHA256 hashes.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/tabpack/src')]

import numpy as np
import sklearn
import torch

from run_activation_study import json_hash, phase_complete, predict_members, save_predictions
from run_comparison import (
    Tee,
    begin,
    check_muon,
    comparison_lock,
    file_sha256,
    finish,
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
    validate_sources,
    write_csv,
)
from epoch_training import train_epoch_mode

MODES = ('packed', 'sequential')
INPUT_FILES = ('preprocessing.pt', 'initial_hyperparameters.json', 'data_shapes.json')
RUN_FILES = (
    'row.json',
    'predictor.pt',
    'predictions.npz',
    'ensemble_history.json',
    'model_history.json',
    'execution_audit.json',
)
SOURCE_FILES = (
    'scripts/run_epoch_study.py',
    'scripts/verify_epoch_study.py',
    'scripts/summarize_epoch_study.py',
    'scripts/run_activation_study.py',
    'scripts/verify_activation_study.py',
    'scripts/run_comparison.py',
    'scripts/run_colab_reproduction.py',
    'src/epoch_training.py',
    'src/own_training.py',
    'src/tabpack_own.py',
    'src/seminar_tabpack.py',
    'requirements.txt',
    'vendor/SOURCE.json',
    'data/california/SOURCE.json',
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def conditions(seeds, benchmark):
    result = []
    for index, seed in enumerate(seeds):
        modes = MODES if index % 2 == 0 else MODES[::-1]
        for mode in modes:
            result.append(dict(selection_seed=seed, execution=mode, phase='selection'))
        if benchmark and index == 0:
            for mode in modes[::-1]:
                result.append(dict(selection_seed=seed, execution=mode, phase='benchmark'))
    return result


def condition_dir(output, condition):
    return (
        output / f'seed-{condition["selection_seed"]}' / condition['phase'] / condition['execution']
    )


def archive_pair(output, seed, config):
    """Produce a self-contained, immutable archive after both modes finish a seed."""
    fingerprint = json_hash(config)
    expected = [c for c in config['execution_order'] if c['selection_seed'] == seed]
    for condition in expected:
        if not phase_complete(condition_dir(output, condition), 'run', RUN_FILES, fingerprint):
            return
    verification_name = (
        f'verification-seed-{seed}-{config["environment"]["device"].split(":")[0]}.json'
    )
    verification_path = output / verification_name
    if not verification_path.exists():
        subprocess.run(
            [
                sys.executable,
                str(output / 'source_snapshot/scripts/verify_epoch_study.py'),
                '--run-dir',
                str(output),
                '--seed',
                str(seed),
                '--device',
                config['environment']['device'].split(':')[0],
                '--output',
                str(verification_path),
            ],
            check=True,
        )
    evidence = json.loads(verification_path.read_text())
    if evidence['status'] != 'passed' or evidence['fingerprint'] != fingerprint:
        raise ValueError(f'Pair replay verification failed for seed {seed}')
    names = list(INPUT_FILES) + [
        verification_name,
        'inputs-complete.json',
        'config.json',
        'environment-pip-freeze.txt',
    ]
    for directory in ('source_snapshot', 'canonical_data', f'seed-{seed}'):
        names.extend(
            str(path.relative_to(output))
            for path in (output / directory).rglob('*')
            if path.is_file() and '__pycache__' not in path.parts
        )
    names = sorted(names)
    manifest = dict(
        schema=1,
        study='epoch_execution',
        selection_seed=seed,
        fingerprint=fingerprint,
        files={name: file_sha256(output / name) for name in names},
    )
    manifest_path = output / f'seed-{seed}-bundle-manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f'Completed seed archive changed: {seed}')
    save_json(manifest_path, manifest)
    archive = output.parent / f'{output.name}-seed-{seed}-verified.zip'
    if not archive.exists():
        temporary = archive.with_suffix('.zip.tmp')
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as handle:
            for name in names:
                handle.write(output / name, f'{output.name}/{name}')
            handle.write(manifest_path, f'{output.name}/bundle-manifest.json')
        temporary.replace(archive)
    with zipfile.ZipFile(archive) as handle:
        saved = json.loads(handle.read(f'{output.name}/bundle-manifest.json'))
        if saved != manifest:
            raise ValueError(f'Foreign archive: {archive}')
        for name, digest in manifest['files'].items():
            import hashlib

            if hashlib.sha256(handle.read(f'{output.name}/{name}')).hexdigest() != digest:
                raise ValueError(f'Archive content mismatch: {name}')
    digest = file_sha256(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{digest}  {archive.name}\n')
    print(f'Paired seed archive ready: {archive} SHA256={digest}', flush=True)


def execute(args):
    sources = validate_sources(ROOT)
    device = torch.device(
        'cuda'
        if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto' else args.device
    )
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if not args.quick and device.type != 'cuda':
        raise RuntimeError('Full study requires CUDA; use --quick for CPU checks')
    torch.set_num_threads(args.threads)
    compatibility = check_muon(device)
    torch.ones(64, 64, device=device) @ torch.ones(64, 64, device=device)
    sync(device)
    config = dict(
        artifact_schema=1,
        study='epoch_execution',
        quick=args.quick,
        benchmark_only=args.benchmark_only,
        selection_seeds=args.seeds,
        preprocessing_seed=0,
        n_models=2 if args.quick else args.n_models,
        width=32 if args.quick else 384,
        activation='relu',
        max_epochs=2 if args.quick else None,
        benchmark_epochs=2 if args.quick else args.benchmark_epochs,
        batch_size=256,
        eval_batch_size=512,
        individual_patience=16,
        ensemble_patience=32,
        max_ensemble_size=32,
        conditional_retrainings=0,
        quick_split_limits=dict(train=256, val=64, test=128) if args.quick else None,
        execution_order=[
            condition
            for condition in conditions(args.seeds, args.benchmark_epochs > 0)
            if not args.benchmark_only or condition['phase'] == 'benchmark'
        ],
        sources=sources,
        muon=compatibility,
        source_hashes={name: file_sha256(ROOT / name) for name in SOURCE_FILES},
        environment=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            cuda=torch.version.cuda,
            threads=args.threads,
        ),
        seed_interpretation='Common initial weights and per-model batch/dropout streams; numerical differences may alter selection and stopping.',
        padding_protocol='Common padding bounds in packed and singleton packs; isolates batching from architecture padding.',
        selection_protocol='Validation, greedy checkpoint selection, pruning and stopping only after all active models complete their epoch.',
        timing_boundary='Synchronized full training lifecycle: device transfers, model/optimizer initialization, epochs, validation, selection and predictor construction; excludes preprocessing, inference and artifact serialization.',
        benchmark_interpretation='Fixed-epoch, no-pruning paired work control; benchmark quality is not final full-selection quality.',
    )
    fingerprint = json_hash(config)
    output = (args.run_dir or ROOT / 'results/epoch_study' / fingerprint[:20]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Output belongs to a different configuration/source/environment')
    save_json(config_path, config)
    preserve_sources(output, config)
    data_dir = output / 'canonical_data'
    data_dir.mkdir(exist_ok=True)
    provenance = json.loads((ROOT / 'data/california/SOURCE.json').read_text())
    for item in provenance['files']:
        name = Path(item['path']).name
        source, target = ROOT / 'data/california' / name, data_dir / name
        if not target.exists():
            shutil.copy2(source, target)
        if file_sha256(target) != item['sha256']:
            raise ValueError(f'Changed canonical data: {name}')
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
    fitting = {split: datasets[split] for split in ('train', 'val')}
    rows = []
    with (output / 'run.log').open('a') as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        for position, condition in enumerate(config['execution_order'], 1):
            directory = condition_dir(output, condition)
            directory.mkdir(parents=True, exist_ok=True)
            if phase_complete(directory, 'run', RUN_FILES, fingerprint):
                row = json.loads((directory / 'row.json').read_text())
                if any(row[key] != value for key, value in condition.items()):
                    raise ValueError(f'Foreign condition: {directory}')
            else:
                print(f'[{position}/{len(config["execution_order"])}] {condition}', flush=True)
                seed = condition['selection_seed']
                benchmark = condition['phase'] == 'benchmark'
                started_utc = utc_now()
                start = begin(device)
                trained = train_epoch_mode(
                    fitting,
                    pools[str(seed)],
                    seed=seed,
                    device=device,
                    execution=condition['execution'],
                    width=config['width'],
                    activation='relu',
                    max_epochs=config['benchmark_epochs'] if benchmark else config['max_epochs'],
                    batch_size=config['batch_size'],
                    eval_batch_size=config['eval_batch_size'],
                    patience=10**9 if benchmark else config['individual_patience'],
                    ensemble_patience=10**9 if benchmark else config['ensemble_patience'],
                    max_ensemble_size=config['max_ensemble_size'],
                    muon_dtype=compatibility['effective_dtype'],
                    reset_peak_memory=False,
                )
                measurement = finish(device, start)
                predictor = trained['predictor'].to(device).eval()
                arrays = {}
                for split in ('val', 'test'):
                    ensemble, members = predict_members(
                        predictor, datasets[split]['x_num'], preprocessing, device
                    )
                    arrays.update(
                        {
                            f'y_true_{split}': raw[split]['y'].reshape(-1),
                            f'y_pred_{split}': ensemble,
                            f'member_pred_{split}': members,
                        }
                    )
                row = {
                    **condition,
                    'fingerprint': fingerprint,
                    'execution_position': position,
                    'started_utc': started_utc,
                    'finished_utc': utc_now(),
                    'initial_hyperparameters_sha256': json_hash(pools[str(seed)]),
                    'rmse_val': rmse(arrays['y_true_val'], arrays['y_pred_val']),
                    'rmse_test': rmse(arrays['y_true_test'], arrays['y_pred_test']),
                    **measurement,
                    'training_epoch_seconds': trained['execution_audit']['training_epoch_seconds'],
                    'training_only_seconds': sum(
                        trained['execution_audit']['training_epoch_seconds']
                    ),
                    'model_updates': sum(
                        trained['execution_audit']['optimizer_steps_by_model'].values()
                    ),
                    'n_epochs': int(trained['n_epochs']),
                    'train_steps': int(trained['train_steps']),
                    'ensemble_members': len(trained['selected_indices']),
                    'selected_indices': trained['selected_indices'],
                    'member_steps': trained['member_steps'],
                    'parameter_count': int(trained['parameter_count']),
                    'final_parameter_count': int(trained['final_parameter_count']),
                    **inference_time(
                        predictor, datasets['test']['x_num'], device, False, 5 if args.quick else 20
                    ),
                }
                save_predictor(directory / 'predictor.pt', trained)
                save_predictions(directory / 'predictions.npz', arrays)
                save_json(directory / 'ensemble_history.json', trained['history'])
                save_json(directory / 'model_history.json', trained['model_history'])
                save_json(directory / 'execution_audit.json', trained['execution_audit'])
                save_json(directory / 'row.json', row)
                mark_complete(directory, 'run', RUN_FILES, fingerprint)
                del predictor, trained, arrays
                gc.collect()
            rows.append(row)
            save_json(output / 'summary.json', dict(status='incomplete', config=config, rows=rows))
            write_csv(output / 'metrics.csv', rows)
            archive_pair(output, condition['selection_seed'], config)
        save_json(output / 'summary.json', dict(status='complete', config=config, rows=rows))
        mark_complete(
            output, 'experiment', ('config.json', 'summary.json', 'metrics.csv'), fingerprint
        )
        subprocess.run(
            [
                sys.executable,
                str(output / 'source_snapshot/scripts/verify_epoch_study.py'),
                '--run-dir',
                str(output),
                '--device',
                device.type,
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(output / 'source_snapshot/scripts/summarize_epoch_study.py'),
                '--run-dir',
                str(output),
            ],
            check=True,
        )
        print(f'Complete: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seeds', type=int, nargs='+', default=[10, 20, 30])
    parser.add_argument('--n-models', type=int, default=16)
    parser.add_argument('--benchmark-epochs', type=int, default=5)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument(
        '--benchmark-only',
        action='store_true',
        help='Run only the first-seed fixed-work pilot; no full-selection quality result',
    )
    args = parser.parse_args()
    if (
        args.n_models < 1
        or args.threads < 1
        or args.benchmark_epochs < 0
        or not args.seeds
        or len(set(args.seeds)) != len(args.seeds)
        or min(args.seeds) < 0
    ):
        parser.error('Use distinct nonnegative seeds and positive models/threads')
    if args.benchmark_only:
        if args.benchmark_epochs < 1:
            parser.error('--benchmark-only requires positive benchmark epochs')
        args.seeds = args.seeds[:1]
    with comparison_lock():
        execute(args)


if __name__ == '__main__':
    main()
