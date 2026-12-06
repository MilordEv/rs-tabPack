#!/usr/bin/env python3
"""Compare the independent implementation with upstream and run ablations."""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import gc
import fcntl
import hashlib
import io
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/tabpack/src')]

import numpy as np
import sklearn
import torch

from own_training import train_own
from seminar_tabpack import (
    load_raw,
    preprocess,
    sample_hyperparameters,
    to_json,
    train_pack,
    validate_sources,
)
from run_colab_reproduction import check_muon

PAPER_MEAN, PAPER_STD = 0.4176, 0.0028


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(to_json(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    )
    temporary.replace(path)


def save_torch(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


@contextlib.contextmanager
def comparison_lock(root=ROOT):
    """Prevent concurrent runs from corrupting results or GPU measurements."""
    directory = root / 'results/comparison'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.run.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another comparison is running in this checkout') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mark_complete(directory, phase, filenames, fingerprint):
    """Commit a phase only after all its artifacts have been saved."""
    save_json(
        directory / f'{phase}-complete.json',
        {
            'fingerprint': fingerprint,
            'files': {name: file_sha256(directory / name) for name in filenames},
        },
    )


def verify_complete(directory, phase, fingerprint):
    marker = directory / f'{phase}-complete.json'
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text())
    if saved['fingerprint'] != fingerprint:
        raise ValueError(f'Foreign configuration: {marker}')
    for name, expected in saved['files'].items():
        path = directory / name
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f'Incomplete or altered artifact: {path}')
    return True


def save_predictor(path, trained):
    # Only reload trusted project artifacts: full modules require pickle.
    save_torch(
        path,
        {
            'predictor': copy.deepcopy(trained['predictor']).cpu().eval(),
            'hyperparameters': trained['selected_hyperparameters'],
            'shape_bounds': trained['shape_bounds'],
            'selected_indices': trained['selected_indices'],
            'member_steps': trained['member_steps'],
        },
    )


def preserve_sources(output, config):
    """Keep exact executed sources, upstream provenance and installed versions."""
    paths = list(config['source_hashes']) + [
        'vendor/SOURCE.json',
        'data/california/SOURCE.json',
        'requirements.txt',
    ]
    upstream = json.loads((ROOT / 'vendor/SOURCE.json').read_text())
    paths += ['vendor/tabpack/' + entry['path'] for entry in upstream['files']]
    for name in paths:
        target = output / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(ROOT / name, target)
        if file_sha256(target) != file_sha256(ROOT / name):
            raise ValueError(f'Source snapshot changed: {name}')
    freeze = output / 'environment-pip-freeze.txt'
    if not freeze.exists():
        freeze.write_text(
            subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
        )


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue())


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.log.flush()

    def flush(self):
        self.console.flush()
        self.log.flush()


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def begin(device):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    return time.perf_counter()


def finish(device, started):
    sync(device)
    return {
        'train_seconds': time.perf_counter() - started,
        'peak_gpu_allocated_mib': (
            torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == 'cuda' else None
        ),
        'peak_gpu_reserved_mib': (
            torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == 'cuda' else None
        ),
    }


def logical_parameters(hps, width=384, features=8):
    widths = [width] * len(hps) if isinstance(width, int) else width
    total = 0
    for hp, fallback_width in zip(hps, widths, strict=True):
        spec = hp['model']
        d = spec['numerical_embeddings']['d_embedding']
        w, depth = spec.get('d_block', fallback_width), spec['n_blocks']
        embedding = features * (4 * d - 2)
        total += embedding + features * d * w + depth * w + (depth - 1) * w * w + w + 1
    return int(total)


def matched_single(hps, target, features):
    hp = copy.deepcopy(hps[0])
    hp['model'].update(n_blocks=3, dropout=0.1, activation='relu')
    hp['model']['numerical_embeddings']['d_embedding'] = 32
    low, high = 1, 8192
    while low < high:
        mid = (low + high) // 2
        hp['model']['d_block'] = mid
        if logical_parameters([hp], mid, features) < target:
            low = mid + 1
        else:
            high = mid
    choices = [max(1, low - 1), low]

    def parameter_gap(candidate_width):
        model = {**hp['model'], 'd_block': candidate_width}
        candidate = dict(hp, model=model)
        return abs(logical_parameters([candidate], candidate_width, features) - target)

    width = min(choices, key=parameter_gap)
    hp['model']['d_block'] = width
    return [hp], width


@torch.inference_mode()
def predict(predictor, x, device, *, upstream=False):
    batches = []
    for batch in x.split(512):
        value = predictor(batch.to(device), None) if upstream else predictor(batch.to(device))
        if upstream:
            value = value[1]['greedy']
        if value.ndim != 2 or value.shape[1] != 1:
            raise ValueError(f'Unexpected prediction shape: {tuple(value.shape)}')
        batches.append(value.cpu().numpy().reshape(-1))
    result = np.concatenate(batches)
    if not np.isfinite(result).all():
        raise ArithmeticError('Non-finite predictions')
    return result


@torch.inference_mode()
def inference_time(predictor, x, device, upstream, repeats):
    batch = x[: min(512, len(x))].to(device)

    def call():
        return predictor(batch, None) if upstream else predictor(batch)

    for _ in range(3):
        call()
    sync(device)
    timings = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        call()
        sync(device)
        timings.append(time.perf_counter() - start)
    latency = float(np.median(timings))
    return {
        'inference_batch_size': len(batch),
        'inference_batch_seconds': latency,
        'inference_rows_per_second': len(batch) / latency,
        'inference_repeats': repeats,
    }


def rmse(y, prediction):
    score = float(
        np.sqrt(np.mean((np.asarray(y, dtype=np.float64) - prediction.astype(np.float64)) ** 2))
    )
    if not math.isfinite(score):
        raise ArithmeticError('Non-finite RMSE')
    return score


def train_method(
    method,
    datasets,
    hps,
    *,
    device,
    seed,
    max_epochs,
    width,
    activation,
    bounds,
    single,
    muon_dtype,
):
    start = begin(device)
    if method == 'upstream':
        trained = train_pack(
            datasets, hps, seed=seed, device=device, max_epochs=max_epochs, common_model=bounds
        )
        ids = trained.load_ensemble_member_ids('greedy')
        predictor = trained.make_predictor(ensemble_names=['greedy']).to(device)
        selected = trained.load_per_model_hyperparameters(ids.tolist())
        result = {
            'predictor': predictor,
            'selected_hyperparameters': selected,
            'shape_bounds': trained.load_common_model_kwargs(),
            'selected_indices': ids.tolist(),
            'member_steps': trained.load_ensemble_member_steps('greedy').tolist(),
            'history': trained.load_ensemble_history('greedy'),
            'model_history': trained.load_model_history(),
            'train_steps': trained.get_training_loop_step(),
            'n_epochs': len(trained.load_model_history()),
            'parameter_count': logical_parameters(hps),
            'final_parameter_count': logical_parameters(selected),
        }
        del trained
    else:
        result = train_own(
            datasets,
            hps,
            seed=seed,
            device=device,
            width=width,
            activation=activation,
            max_epochs=max_epochs,
            shape_bounds=bounds,
            single=single,
            muon_dtype=muon_dtype,
            reset_peak_memory=False,
        )
        result['predictor'].to(device)
    result['measurement'] = finish(device, start)
    return result


def bootstrap_interval(values):
    if len(values) < 2:
        return None
    values = np.asarray(values, dtype=np.float64)
    indices = np.random.default_rng(0).integers(0, len(values), size=(10000, len(values)))
    means = values[indices].mean(1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def summarize(output, summaries, rows, config):
    write_csv(output / 'per_seed.csv', rows)
    write_csv(output / 'comparison.csv', summaries)
    paired = None
    if {'upstream', 'own_relu'}.issubset({r['method'] for r in summaries}):
        author = {r['seed']: r for r in rows if r['method'] == 'upstream'}
        own = {r['seed']: r for r in rows if r['method'] == 'own_relu'}
        seeds = sorted(author.keys() & own.keys())
        differences = [own[s]['test_rmse'] - author[s]['test_rmse'] for s in seeds]
        ratios = [own[s]['train_seconds'] / author[s]['train_seconds'] for s in seeds]
        lookup = {r['method']: r for r in summaries}
        time_ratio = (
            lookup['own_relu']['total_train_seconds'] / lookup['upstream']['total_train_seconds']
        )
        paired = {
            'seeds': seeds,
            'quality_differences': differences,
            'evaluation_time_ratios': ratios,
            'mean_rmse_gap': float(np.mean(differences)),
            'total_training_time_ratio': time_ratio,
            'quality_gap_bootstrap_ci95': bootstrap_interval(differences),
            'evaluation_time_ratio_bootstrap_ci95': bootstrap_interval(ratios),
            'quality_margin': config['quality_margin'],
            'speed_ratio_limit': config['speed_ratio_limit'],
            'within_configured_point_limits': bool(
                np.mean(differences) <= config['quality_margin']
                and time_ratio <= config['speed_ratio_limit']
            ),
            'statistical_equivalence_established': False,
            'evidence_level': (
                'smoke_only'
                if config['quick']
                else 'exploratory_small_seed_count' if len(seeds) < 5 else 'conditional_comparison'
            ),
            'bootstrap_interval_is_descriptive': True,
            'interpretation': 'Descriptive differences aligned by nominal seed labels; RNG streams and selected configurations differ. One initial selection per method; no statistical equivalence established.',
        }
    complete = set(config['expected_methods']) == {row['method'] for row in summaries}
    summary = {
        'status': 'complete' if complete else 'incomplete',
        'quick': config['quick'],
        'paper_scale': config['paper'],
        'config': config,
        'methods': summaries,
        'paired_comparison': paired,
        'full_paper_result_reproduced': False,
    }
    save_json(output / 'summary.json', summary)
    lines = [
        '# Сравнение реализаций TabPack',
        '',
        (
            'Короткая проверка программы: эти числа не подтверждают качество из статьи.'
            if config['quick']
            else f"Сравниваем реализации на California Housing: {config['n_models']} исходных моделей и {len(config['seeds'])} повторных обучений выбранных конфигураций."
        ),
        '',
        '| Вариант | Тестовая RMSE | Обучение, с | Параметры исходных моделей |',
        '|---|---:|---:|---:|',
    ]
    for row in summaries:
        lines.append(
            f"| {row['method']} | {row['mean_rmse']:.6f} ± {row['std_rmse']:.6f} | {row['total_train_seconds']:.2f} | {row['parameter_count']} |"
        )
    lines += [
        '',
        f'Ориентир статьи: RMSE {PAPER_MEAN:.4f} ± {PAPER_STD:.4f} для 64 моделей и десяти повторных запусков.',
    ]
    if paired:
        lines += [
            f"Наша реализация минус авторская: {paired['mean_rmse_gap']:+.6f} RMSE; отношение полного времени обучения: {paired['total_training_time_ratio']:.3f}.",
            'Это измерение на выбранных данных и начальных значениях, а не доказательство равенства методов.',
        ]
        if not config['quick'] and len(paired['seeds']) < 5:
            lines += ['Малое число повторов даёт только предварительную оценку различий.']
    lines += [
        'Отложенные тестовые ответы не участвовали в выборе моделей. Детали обработки данных у авторов опубликованы не полностью.'
    ]
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def build_config(args, *, sources, device, compatibility):
    """Record the complete protocol and provenance before starting a run."""
    environment = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'sklearn': sklearn.__version__,
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'cuda': torch.version.cuda,
        'threads': args.threads,
    }
    expected_methods = ['upstream', 'own_relu'] if args.suite != 'ablations' else ['own_relu']
    if args.suite in ('all', 'ablations'):
        expected_methods += [
            'own_gelu',
            'own_silu',
            'own_width_128',
            'own_width_256',
            'own_width_512',
            'own_varied_widths',
            'single_matched',
        ]
    config = {
        'artifact_schema': 2,
        'main_seed': args.main_seed,
        'preprocessing_seed': 0,
        'seed_interpretation': 'same nominal labels; implementation RNG mapping, initial weights and batch permutations differ',
        'method_order': args.method_order,
        'quick': args.quick,
        'paper': args.paper and not args.quick,
        'suite': args.suite,
        'expected_methods': expected_methods,
        'n_models': 4 if args.quick else 64 if args.paper else args.n_models,
        'seeds': list(
            range(
                args.eval_seed_offset + 1,
                args.eval_seed_offset + (2 if args.quick else 10 if args.paper else args.seeds) + 1,
            )
        ),
        'max_epochs': 2 if args.quick else args.max_epochs,
        'quality_margin': args.quality_margin,
        'speed_ratio_limit': args.speed_ratio_limit,
        'environment': environment,
        'sources': sources,
        'muon': compatibility,
        'source_hashes': {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in [
                'src/tabpack_own.py',
                'src/own_training.py',
                'src/seminar_tabpack.py',
                'scripts/run_colab_reproduction.py',
                'scripts/run_comparison.py',
            ]
        },
        'timing_boundary': 'train/val device transfer, training and selected predictor materialization; excludes preprocessing and artifact I/O',
        'inference_boundary': 'warmed-up batch, median synchronized wall time; selected ensembles may differ in size',
    }
    return config


def build_variants(suite, method_order, n_models):
    """List model comparisons in the requested measurement order."""
    variants = [
        {'name': 'upstream', 'engine': 'upstream', 'width': 384, 'activation': 'relu'},
        {'name': 'own_relu', 'engine': 'own', 'width': 384, 'activation': 'relu'},
    ]
    if suite in ('ablations', 'all'):
        if suite == 'ablations':
            variants = variants[1:]
        variants += [
            {'name': 'own_gelu', 'engine': 'own', 'width': 384, 'activation': 'gelu'},
            {'name': 'own_silu', 'engine': 'own', 'width': 384, 'activation': 'silu'},
            *(
                {'name': f'own_width_{w}', 'engine': 'own', 'width': w, 'activation': 'relu'}
                for w in [128, 256, 512]
            ),
            {
                'name': 'own_varied_widths',
                'engine': 'own',
                'width': [128, 256, 384, 512] * math.ceil(n_models / 4),
                'activation': 'relu',
            },
            {
                'name': 'single_matched',
                'engine': 'own',
                'width': None,
                'activation': 'relu',
                'single': True,
            },
        ]
    if method_order == 'own-first':
        variants = variants[1:2] + variants[:1] + variants[2:]
    return variants


def prepare_data(*, quick):
    """Apply the same fixed preprocessing before either method is timed."""
    raw = load_raw(ROOT, include_test=True)
    if quick:
        for split, limit in {'train': 256, 'val': 64, 'test': 128}.items():
            indices = np.random.default_rng(0).permutation(len(raw[split]['y']))[:limit]
            raw[split] = {key: value[indices] for key, value in raw[split].items()}
    datasets, preprocessing = preprocess(raw, seed=0)
    return raw, datasets, preprocessing


def execute(args):
    sources = validate_sources(ROOT)
    device = torch.device(
        'cuda'
        if args.device == 'auto' and torch.cuda.is_available()
        else 'cpu' if args.device == 'auto' else args.device
    )
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна: выберите GPU в Colab')
    torch.set_num_threads(args.threads)
    compatibility = check_muon(device)
    # Warm up the shared CUDA context before either implementation is measured.
    tensor = torch.ones(64, 64, device=device)
    tensor @ tensor
    sync(device)
    del tensor
    config = build_config(args, sources=sources, device=device, compatibility=compatibility)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output = args.output or ROOT / 'results/comparison' / fingerprint[:20]
    output.mkdir(parents=True, exist_ok=True)
    existing = output / 'config.json'
    if existing.exists() and json.loads(existing.read_text()) != config:
        raise ValueError('Каталог результатов уже принадлежит другому эксперименту')
    save_json(existing, config)
    preserve_sources(output, config)
    with (output / 'run.log').open('a') as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        raw, datasets, preprocessing = prepare_data(quick=args.quick)
        hps = sample_hyperparameters(config['n_models'], config['main_seed'])
        if not verify_complete(output, 'inputs', fingerprint):
            save_torch(output / 'preprocessing.pt', preprocessing)
            save_json(output / 'initial_hyperparameters.json', hps)
            save_json(
                output / 'data_shapes.json',
                {
                    split: {key: list(value.shape) for key, value in values.items()}
                    for split, values in datasets.items()
                },
            )
            mark_complete(
                output,
                'inputs',
                ['preprocessing.pt', 'initial_hyperparameters.json', 'data_shapes.json'],
                fingerprint,
            )
        variants = build_variants(args.suite, args.method_order, len(hps))
        rows, summaries = [], []
        for variant in variants:
            name, upstream = variant['name'], variant['engine'] == 'upstream'
            single = variant.get('single', False)
            target_parameters = None
            if single:
                baseline = json.loads((output / 'own_relu/main.json').read_text())
                target_parameters = baseline['final_parameter_count']
                variant_hps, width = matched_single(
                    hps, target_parameters, datasets['train']['x_num'].shape[1]
                )
            else:
                variant_hps = copy.deepcopy(hps)
                width = (
                    variant['width'][: len(variant_hps)]
                    if isinstance(variant['width'], list)
                    else variant['width']
                )
            directory = output / name
            directory.mkdir(exist_ok=True)
            state_path, main_path = directory / 'selection.pt', directory / 'main.json'
            if verify_complete(directory, 'main', fingerprint):
                state = torch.load(state_path, map_location='cpu', weights_only=False)
                main = json.loads(main_path.read_text())
                print(f'{name}: основной запуск уже сохранён.', flush=True)
            else:
                print(f'{name}: основной запуск.', flush=True)
                trained = train_method(
                    variant['engine'],
                    datasets,
                    variant_hps,
                    device=device,
                    seed=config['main_seed'],
                    max_epochs=config['max_epochs'],
                    width=width,
                    activation=variant['activation'],
                    bounds=None,
                    single=single,
                    muon_dtype=compatibility['effective_dtype'],
                )
                state = {
                    'hps': trained['selected_hyperparameters'],
                    'bounds': trained['shape_bounds'],
                }
                main = {
                    **trained['measurement'],
                    'parameter_count': int(trained['parameter_count']),
                    'final_parameter_count': int(trained['final_parameter_count']),
                    'selected_indices': trained['selected_indices'],
                    'member_steps': trained['member_steps'],
                    'train_steps': trained['train_steps'],
                    'n_epochs': trained['n_epochs'],
                }
                save_torch(state_path, state)
                save_json(directory / 'main_ensemble_history.json', trained['history'])
                save_json(directory / 'main_model_history.json', trained.get('model_history', []))
                save_json(main_path, main)
                save_predictor(directory / 'main-predictor.pt', trained)
                mark_complete(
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
                )
                del trained
                gc.collect()
            method_rows = []
            y_true = raw['test']['y'].reshape(-1)
            for seed in config['seeds']:
                row_path = directory / f'seed-{seed}.json'
                prediction_path = directory / f'seed-{seed}-predictions.npz'
                if verify_complete(directory, f'seed-{seed}', fingerprint):
                    row = json.loads(row_path.read_text())
                    with np.load(prediction_path, allow_pickle=False) as saved:
                        np.testing.assert_array_equal(saved['y_true'], y_true)
                        np.testing.assert_allclose(
                            rmse(y_true, saved['y_pred']), row['test_rmse'], rtol=1e-12
                        )
                    print(f'{name}, seed {seed}: сохранённый результат проверен.', flush=True)
                else:
                    print(f'{name}, seed {seed}: повторное обучение выбранных моделей.', flush=True)
                    trained = train_method(
                        variant['engine'],
                        datasets,
                        copy.deepcopy(state['hps']),
                        device=device,
                        seed=seed,
                        max_epochs=config['max_epochs'],
                        width=None if not upstream else 384,
                        activation=None if not upstream else 'relu',
                        bounds=copy.deepcopy(state['bounds']),
                        single=single,
                        muon_dtype=compatibility['effective_dtype'],
                    )
                    predictor = trained['predictor']
                    prediction = predict(
                        predictor, datasets['test']['x_num'], device, upstream=upstream
                    )
                    prediction = prediction * preprocessing['y_std'] + preprocessing['y_mean']
                    row = {
                        'method': name,
                        'seed': seed,
                        'test_rmse': rmse(y_true, prediction),
                        **trained['measurement'],
                        'train_steps': int(trained['train_steps']),
                        'n_epochs': int(trained['n_epochs']),
                        'ensemble_members': len(trained['selected_indices']),
                        'selected_indices': trained['selected_indices'],
                        'member_steps': trained['member_steps'],
                        'final_parameter_count': int(trained['final_parameter_count']),
                        **inference_time(
                            predictor,
                            datasets['test']['x_num'],
                            device,
                            upstream,
                            5 if args.quick else 20,
                        ),
                    }
                    np.savez_compressed(prediction_path, y_true=y_true, y_pred=prediction)
                    save_json(directory / f'seed-{seed}-history.json', trained['history'])
                    save_json(row_path, row)
                    save_predictor(directory / f'seed-{seed}-predictor.pt', trained)
                    mark_complete(
                        directory,
                        f'seed-{seed}',
                        [
                            row_path.name,
                            prediction_path.name,
                            f'seed-{seed}-history.json',
                            f'seed-{seed}-predictor.pt',
                        ],
                        fingerprint,
                    )
                    del trained, predictor
                    gc.collect()
                rows.append(row)
                method_rows.append(row)
            scores = [r['test_rmse'] for r in method_rows]
            summaries.append(
                {
                    'method': name,
                    'n_seeds': len(scores),
                    'mean_rmse': float(np.mean(scores)),
                    'std_rmse': float(np.std(scores)),
                    'paper_mean': PAPER_MEAN,
                    'paper_std': PAPER_STD,
                    'mean_gap_vs_paper': float(np.mean(scores)) - PAPER_MEAN,
                    'main_train_seconds': main['train_seconds'],
                    'main_peak_gpu_allocated_mib': main['peak_gpu_allocated_mib'],
                    'main_peak_gpu_reserved_mib': main['peak_gpu_reserved_mib'],
                    'evaluation_max_peak_gpu_allocated_mib': max(
                        (
                            r['peak_gpu_allocated_mib']
                            for r in method_rows
                            if r['peak_gpu_allocated_mib'] is not None
                        ),
                        default=None,
                    ),
                    'main_ensemble_members': len(main['selected_indices']),
                    'evaluation_ensemble_members': [r['ensemble_members'] for r in method_rows],
                    'evaluation_train_seconds': sum(r['train_seconds'] for r in method_rows),
                    'total_train_seconds': main['train_seconds']
                    + sum(r['train_seconds'] for r in method_rows),
                    'parameter_count': main['parameter_count'],
                    'mean_final_parameter_count': float(
                        np.mean([r['final_parameter_count'] for r in method_rows])
                    ),
                    'median_inference_batch_seconds': float(
                        np.median([r['inference_batch_seconds'] for r in method_rows])
                    ),
                    'single_target_parameter_count': target_parameters if single else None,
                    'single_parameter_relative_gap': (
                        (main['parameter_count'] - target_parameters) / target_parameters
                        if single
                        else None
                    ),
                    'width': str(width),
                    'activation': variant['activation'],
                }
            )
            summarize(output, summaries, rows, config)
        mark_complete(
            output,
            'experiment',
            ['config.json', 'summary.json', 'comparison.csv', 'per_seed.csv', 'report.md'],
            fingerprint,
        )
        (ROOT / 'results/comparison').mkdir(parents=True, exist_ok=True)
        save_json(
            ROOT / 'results/comparison/latest.json',
            {'run_dir': str(output), 'quick': args.quick, 'suite': args.suite},
        )
        print(f'Готово: {output}', flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument(
        '--paper', action='store_true', help='64 модели и десять повторных запусков'
    )
    parser.add_argument(
        '--suite', choices=['reproduction', 'ablations', 'all'], default='reproduction'
    )
    parser.add_argument('--n-models', type=int, choices=[16, 32, 64], default=16)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument(
        '--eval-seed-offset', type=int, default=0, help='Offset for conditional retraining seeds'
    )
    parser.add_argument(
        '--main-seed', type=int, default=0, help='Seed for the initial HP pool and full selection'
    )
    parser.add_argument(
        '--method-order', choices=['upstream-first', 'own-first'], default='upstream-first'
    )
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-epochs', type=int)
    parser.add_argument('--quality-margin', type=float, default=0.005)
    parser.add_argument('--speed-ratio-limit', type=float, default=1.10)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.main_seed < 0 or args.eval_seed_offset < 0:
        parser.error('Main seed must be nonnegative')
    if args.suite != 'reproduction' and args.method_order != 'upstream-first':
        parser.error('Custom method order is supported only for reproduction')
    if args.seeds < 1 or (args.max_epochs is not None and args.max_epochs < 1):
        parser.error('Число запусков и предел эпох должны быть положительными')
    return args


def main(argv=None):
    args = parse_args(argv)
    with comparison_lock():
        execute(args)


if __name__ == '__main__':
    main()
