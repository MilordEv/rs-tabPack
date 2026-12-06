#!/usr/bin/env python3
"""Полный расчет TabPack с продолжением после завершенных запусков."""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import gc
import hashlib
import inspect
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/tabpack/src')]

import numpy as np
import sklearn
import torch
import tabpackage.optim

from seminar_tabpack import (
    load_raw,
    predict,
    preprocess,
    sample_hyperparameters,
    to_json,
    train_pack,
    validate_sources,
)

PAPER_MEAN, PAPER_STD = 0.4176, 0.0028
ORIGINAL_MUON = tabpackage.optim._zeropower_via_newtonschulz5


def save_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(
        json.dumps(to_json(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def save_torch(path: Path, value) -> None:
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def save_predictions(path: Path, y_true, y_pred) -> None:
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as file:
        np.savez_compressed(file, y_true=y_true, y_pred=y_pred)
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Tee:
    def __init__(self, console, file):
        self.console, self.file = console, file

    def write(self, text):
        self.console.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.console.flush()
        self.file.flush()


def muon_fp32(G, steps: int):
    """Только замена BF16 на FP32 в закрепленном алгоритме Newton–Schulz."""
    assert G.ndim == 3
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a)
    return X.mT if G.size(-2) > G.size(-1) else X


def explicit_bf16_unsupported(error: Exception) -> bool:
    if isinstance(error, torch.OutOfMemoryError):
        return False
    message = str(error).lower()
    if any(
        x in message
        for x in (
            'out of memory',
            'alloc_failed',
            'execution_failed',
            'not_initialized',
            'illegal memory',
            'device-side assert',
        )
    ):
        return False
    return (
        ('not implemented' in message and ('bfloat16' in message or 'bf16' in message))
        or 'does not support bfloat16' in message
        or 'cublas_status_not_supported' in message
        or 'cublas_status_arch_mismatch' in message
    )


def check_muon(device: torch.device) -> dict:
    result = {
        'effective_dtype': 'bfloat16',
        'adapted': False,
        'probe': 'not_applicable_cpu',
        'shapes': [[2, 384, 384], [2, 384, 256], [2, 256, 384]],
    }
    if device.type == 'mps':
        result['probe'] = 'not_probed_mps_bf16_or_cpu_fallback'
        return result
    if device.type != 'cuda':
        return result

    def probe(function):
        generator = torch.Generator(device=device).manual_seed(0)
        torch.cuda.synchronize(device)
        with torch.inference_mode():
            for shape in result['shapes']:
                gradient = torch.randn(shape, device=device, generator=generator)
                update = function(gradient, 5)
                torch.cuda.synchronize(device)
                if update.shape != gradient.shape or not torch.isfinite(update).all().item():
                    raise ArithmeticError('Проверка Muon дала неверную форму или неконечные числа')

    try:
        probe(ORIGINAL_MUON)
    except torch.OutOfMemoryError:
        raise
    except (RuntimeError, NotImplementedError) as error:
        if not explicit_bf16_unsupported(error):
            raise
        probe(muon_fp32)
        tabpackage.optim._zeropower_via_newtonschulz5 = muon_fp32
        adaptation = inspect.getsource(muon_fp32)
        result.update(
            effective_dtype='float32',
            adapted=True,
            probe='fp32_control_passed',
            original_error=str(error),
            adaptation_source=adaptation,
            adaptation_sha256=hashlib.sha256(adaptation.encode()).hexdigest(),
        )
        print('BF16 в Muon недоступен; проверена и зарегистрирована замена на FP32.', flush=True)
    else:
        result['probe'] = 'original_bf16_passed'
        print('Проверка исходного Muon на GPU пройдена; BF16 сохранен.', flush=True)
    return result


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def begin_measurement(device):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    return time.perf_counter()


def measurement(device, start):
    sync(device)
    return {
        'wall_seconds': time.perf_counter() - start,
        'peak_cuda_allocated_mib': (
            torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == 'cuda' else None
        ),
        'peak_cuda_reserved_mib': (
            torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == 'cuda' else None
        ),
        # PyTorch MPS exposes current values, not resettable per-run peaks.
        'end_mps_current_allocated_mib': (
            torch.mps.current_allocated_memory() / 1024**2 if device.type == 'mps' else None
        ),
        'end_mps_driver_allocated_mib': (
            torch.mps.driver_allocated_memory() / 1024**2 if device.type == 'mps' else None
        ),
    }


def rmse(y_true, y_pred):
    value = float(np.sqrt(np.mean((y_pred.astype(np.float64) - y_true) ** 2)))
    if not math.isfinite(value):
        raise ArithmeticError('Получена неконечная тестовая RMSE')
    return value


def completed_seed(directory: Path, seed: int, fingerprint: str, y_true):
    marker = directory / 'result.json'
    if not marker.exists():
        return None
    row = json.loads(marker.read_text())
    if row.get('status') != 'passed' or row['fingerprint'] != fingerprint or row['seed'] != seed:
        raise ValueError('Сохраненный результат не соответствует текущему запуску')
    if not (directory / 'ensemble_history.json').is_file():
        raise ValueError('У завершенного запуска отсутствует история ансамбля')
    with np.load(directory / 'test_predictions.npz', allow_pickle=False) as stored:
        if not np.array_equal(stored['y_true'], y_true):
            raise ValueError('Сохраненная тестовая выборка отличается от текущей')
        if stored['y_pred'].shape != y_true.shape:
            raise ValueError('Сохраненные прогнозы имеют другую форму')
        np.testing.assert_allclose(rmse(y_true, stored['y_pred']), row['test_rmse'], rtol=1e-12)
    return row


def write_outputs(output, rows, config, environment, compatibility, main_info, elapsed):
    values = [row['test_rmse'] for row in rows]
    finished = len(rows) == len(config['evaluation_seeds'])
    mean = float(np.mean(values)) if values else None
    std0 = float(np.std(values, ddof=0)) if values else None
    std1 = float(np.std(values, ddof=1)) if len(values) > 1 else None
    gap = mean - PAPER_MEAN if mean is not None else None
    summary = {
        'status': 'passed' if finished else 'incomplete',
        'quick_test': config['quick_test'],
        'fingerprint': config['fingerprint'],
        'completed_evaluation_runs': len(rows),
        'expected_evaluation_runs': len(config['evaluation_seeds']),
        'full_experiment_completed': finished and not config['quick_test'],
        'paper_result_reproduced': False,
        'comparison_note': (
            'Smoke test, не результат исследования.'
            if config['quick_test']
            else 'Tier 3: сравнение с полной конфигурацией статьи ограничено различиями масштаба и протокола.'
        ),
        'test_rmse_by_seed': rows,
        'test_rmse_mean': mean,
        'test_rmse_std_ddof0': std0,
        'test_rmse_std_ddof1': std1,
        'published_mean': PAPER_MEAN,
        'published_std': PAPER_STD,
        'mean_gap': gap,
        'absolute_mean_gap': abs(gap) if gap is not None else None,
        'muon_compatibility': compatibility,
        'environment': environment,
        'main': main_info,
        'invocation_wall_seconds': elapsed,
        'recorded_compute_seconds': (main_info or {}).get('wall_seconds', 0)
        + sum(r['wall_seconds'] for r in rows),
    }
    for name in ('peak_cuda_allocated_mib', 'peak_cuda_reserved_mib'):
        peaks = [r[name] for r in [main_info or {}, *rows] if r.get(name) is not None]
        summary[name] = max(peaks) if peaks else None
    save_json(output / 'summary.json', summary)
    for filename, fields, records in [
        (
            'metrics.csv',
            [
                'seed',
                'test_rmse',
                'wall_seconds',
                'peak_cuda_allocated_mib',
                'peak_cuda_reserved_mib',
                'end_mps_current_allocated_mib',
                'end_mps_driver_allocated_mib',
            ],
            rows,
        ),
        (
            'comparison.csv',
            [
                'quick_test',
                'complete',
                'n_seeds',
                'published_mean',
                'published_std',
                'actual_mean',
                'actual_std_ddof0',
                'actual_std_ddof1',
                'mean_gap',
                'absolute_mean_gap',
            ],
            [
                {
                    'quick_test': config['quick_test'],
                    'complete': finished,
                    'n_seeds': len(rows),
                    'published_mean': PAPER_MEAN,
                    'published_std': PAPER_STD,
                    'actual_mean': mean,
                    'actual_std_ddof0': std0,
                    'actual_std_ddof1': std1,
                    'mean_gap': gap,
                    'absolute_mean_gap': abs(gap) if gap is not None else None,
                }
            ],
        ),
    ]:
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
        temporary = output / (filename + '.tmp')
        temporary.write_text(stream.getvalue(), encoding='utf-8')
        temporary.replace(output / filename)
    report = [
        '# Результаты TabPack',
        '',
        'Tier 3: проверить влияние числа базовых моделей TabPack† на California Housing.',
        f"Режим: {'короткая проверка' if config['quick_test'] else 'полный расчет'}; "
        f"в основном запуске {config['n_models']} базовых моделей.",
        f"Завершено повторных обучений выбранных конфигураций: {len(rows)} из {len(config['evaluation_seeds'])}.",
    ]
    if mean is not None:
        report += [
            '',
            f'Наш результат, тестовая RMSE: **{mean:.6f} ± {std0:.6f}**.',
            f'В статье: **{PAPER_MEAN:.4f} ± {PAPER_STD:.4f}**.',
            f'Разность средних (наш результат минус статья): {gap:+.6f}.',
        ]
    report += [
        '',
        f"Суммарное время завершенных запусков: {summary['recorded_compute_seconds']:.2f} с.",
        f"Устройство: {environment['gpu'] or 'CPU'}.",
        'В доступном репозитории нет точных настроек эксперимента TabPack; предобработка восстановлена по TabM.',
    ]
    if compatibility['adapted']:
        report += ['Для совместимости с GPU вычисления Muon переключены на FP32.']
    if config['quick_test']:
        report += [
            'Короткая проверка использует уменьшенные выборки и одну эпоху обучения; ее числа не воспроизводят результат статьи.'
        ]
    elif not finished:
        report += ['Расчет еще не завершен; выше приведены только уже полученные числа.']
    (output / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')


def run(args):
    provenance = validate_sources(ROOT)
    device = torch.device(
        'cuda'
        if args.device == 'auto' and torch.cuda.is_available()
        else (
            'mps'
            if args.device == 'auto' and torch.backends.mps.is_available()
            else 'cpu' if args.device == 'auto' else args.device
        )
    )
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Запрошена GPU, но CUDA недоступна')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Запрошена MPS, но она недоступна')
    if device.type == 'mps':
        print(
            'MPS: работа BF16 и возможный CPU fallback зависят от окружения; '
            'время нельзя считать измерением только GPU. Память MPS записывается '
            'в конце измерения, а не как пиковое значение.',
            flush=True,
        )
    torch.set_num_threads(args.threads)
    probe_log = io.StringIO()
    with contextlib.redirect_stdout(probe_log):
        compatibility = check_muon(device)
    driver = None
    if device.type == 'cuda':
        try:
            query = subprocess.run(
                ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            driver = query.stdout.strip() if query.returncode == 0 else None
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    environment = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'sklearn': sklearn.__version__,
        'device': str(device),
        'cuda_runtime': torch.version.cuda,
        'driver': driver,
        'gpu': (
            torch.cuda.get_device_name(device)
            if device.type == 'cuda'
            else 'Apple MPS' if device.type == 'mps' else None
        ),
        'capability': (
            list(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None
        ),
        'native_bf16': (
            torch.cuda.is_bf16_supported(including_emulation=False)
            if device.type == 'cuda'
            else None
        ),
        'mps_cpu_fallback_enabled': (
            os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1' if device.type == 'mps' else None
        ),
    }
    config = {
        'quick_test': args.quick_test,
        'main_seed': args.main_seed,
        'evaluation_seeds': (
            [1, 2] if args.quick_test else list(range(1, args.evaluation_seeds + 1))
        ),
        'n_models': 4 if args.quick_test else args.n_models,
        'max_epochs': 1 if args.quick_test else None,
        'threads': args.threads,
        'preprocessing_seed': 0,
        'batch_size': 256,
        'width': 384,
        'max_depth': 3,
        'max_ensemble_size': 32,
        'eval_batch_size': 512,
        'model_patience': 16,
        'ensemble_patience': 32,
        'autocast': None,
        'compile': False,
        'split_sizes': (
            {'train': 256, 'val': 64, 'test': 128}
            if args.quick_test
            else {'train': 13209, 'val': 3303, 'test': 4128}
        ),
        'sources': provenance,
        'source_checksums': {
            name: sha256(ROOT / name)
            for name in [
                'src/seminar_tabpack.py',
                'scripts/run_colab_reproduction.py',
                'vendor/SOURCE.json',
                'data/california/SOURCE.json',
            ]
        },
        'environment': environment,
        'muon_dtype': compatibility['effective_dtype'],
        'adaptation_sha256': compatibility.get('adaptation_sha256'),
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config['fingerprint'] = fingerprint
    output = ROOT / 'results' / (('quick-' if args.quick_test else 'full-') + fingerprint[:20])
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with (output / 'run.log').open('a', encoding='utf-8') as log:
        with (
            contextlib.redirect_stdout(Tee(sys.stdout, log)),
            contextlib.redirect_stderr(Tee(sys.stderr, log)),
        ):
            print(
                f'Начало: {datetime.now(timezone.utc).isoformat()}. Результаты: {output}',
                flush=True,
            )
            print(probe_log.getvalue(), end='', flush=True)
            save_json(output / 'config.json', config)
            save_json(output / 'muon_compatibility.json', compatibility)
            main_info, rows = None, []
            try:
                raw = load_raw(ROOT, include_test=True)
                if args.quick_test:
                    indices = {}
                    for split, size in config['split_sizes'].items():
                        ids = np.random.default_rng(0).permutation(len(raw[split]['y']))[:size]
                        indices[split] = ids
                        raw[split] = {k: v[ids] for k, v in raw[split].items()}
                    save_json(output / 'subset_indices.json', indices)
                datasets, preprocessing = preprocess(raw, seed=0)
                save_torch(output / 'preprocessing.pt', preprocessing)
                marker = output / 'main.json'
                if marker.exists():
                    main_info = json.loads(marker.read_text())
                    if (
                        main_info.get('status') != 'passed'
                        or main_info['fingerprint'] != fingerprint
                    ):
                        raise ValueError('Основной запуск имеет другую конфигурацию')
                    if sha256(output / 'selected.pt') != main_info['selected_sha256']:
                        raise ValueError('Сохраненные конфигурации повреждены или изменены')
                    selected = torch.load(
                        output / 'selected.pt', map_location='cpu', weights_only=False
                    )
                    print(
                        'Основной запуск уже завершен; загружены выбранные конфигурации.',
                        flush=True,
                    )
                else:
                    print('Основное обучение.', flush=True)
                    initial_hp = sample_hyperparameters(config['n_models'], config['main_seed'])
                    save_json(output / 'initial_hyperparameters.json', initial_hp)
                    start = begin_measurement(device)
                    main = train_pack(
                        datasets,
                        initial_hp,
                        seed=config['main_seed'],
                        device=device,
                        max_epochs=config['max_epochs'],
                    )
                    ids = main.load_ensemble_member_ids('greedy')
                    selected = {
                        'hyperparameters': main.load_per_model_hyperparameters(ids.tolist()),
                        'common_model': main.load_common_model_kwargs(),
                        'member_ids': ids.tolist(),
                        'member_steps': main.load_ensemble_member_steps('greedy').tolist(),
                    }
                    if not selected['hyperparameters'] or main.get_training_loop_step() <= 0:
                        raise ArithmeticError('Основное обучение не выбрало модели')
                    if not math.isfinite(
                        float(main.load_ensemble_metrics('greedy')['val']['rmse'])
                    ):
                        raise ArithmeticError('Основной запуск дал неконечную проверочную RMSE')
                    save_torch(output / 'selected.pt', selected)
                    save_json(output / 'selected_hyperparameters.json', selected['hyperparameters'])
                    save_json(
                        output / 'main_ensemble_history.json', main.load_ensemble_history('greedy')
                    )
                    save_json(output / 'main_model_history.json', main.load_model_history())
                    main_info = {
                        'status': 'passed',
                        'fingerprint': fingerprint,
                        'selected_member_ids': selected['member_ids'],
                        'selected_member_steps': selected['member_steps'],
                        'selected_sha256': sha256(output / 'selected.pt'),
                        'training_steps': main.get_training_loop_step(),
                        **measurement(device, start),
                    }
                    save_json(marker, main_info)
                    del main
                    gc.collect()
                y_true = raw['test']['y'].reshape(-1)
                for seed in config['evaluation_seeds']:
                    directory = output / f'seed-{seed}'
                    directory.mkdir(exist_ok=True)
                    row = completed_seed(directory, seed, fingerprint, y_true)
                    if row is None:
                        print(
                            f'Повторное обучение: начальное значение генератора {seed}.', flush=True
                        )
                        start = begin_measurement(device)
                        trained = train_pack(
                            datasets,
                            copy.deepcopy(selected['hyperparameters']),
                            seed=seed,
                            device=device,
                            max_epochs=config['max_epochs'],
                            common_model=copy.deepcopy(selected['common_model']),
                        )
                        if (
                            trained.get_training_loop_step() <= 0
                            or trained.load_common_model_kwargs() != selected['common_model']
                        ):
                            raise ArithmeticError(
                                'Повторное обучение не сохранило настройки или не выполнило шаги'
                            )
                        predictor = trained.make_predictor(ensemble_names=['greedy']).to(device)
                        prediction = predict(predictor, datasets['test']['x_num'], device)
                        prediction = prediction * preprocessing['y_std'] + preprocessing['y_mean']
                        row = {
                            'status': 'passed',
                            'seed': seed,
                            'fingerprint': fingerprint,
                            'test_rmse': rmse(y_true, prediction),
                            'training_steps': trained.get_training_loop_step(),
                            **measurement(device, start),
                        }
                        save_predictions(directory / 'test_predictions.npz', y_true, prediction)
                        save_json(
                            directory / 'ensemble_history.json',
                            trained.load_ensemble_history('greedy'),
                        )
                        save_json(directory / 'result.json', row)
                        del trained, predictor
                        gc.collect()
                    else:
                        print(
                            f'Значение генератора {seed}: сохраненный результат проверен, обучение пропущено.',
                            flush=True,
                        )
                    rows.append(row)
                    write_outputs(
                        output,
                        rows,
                        config,
                        environment,
                        compatibility,
                        main_info,
                        time.perf_counter() - started,
                    )
                pointer = args.result_pointer or ROOT / 'results/latest.json'
                save_json(pointer, {'run_dir': str(output), 'quick_test': args.quick_test})
                print('Расчет завершен. Сводка, сравнение и отчет сохранены.', flush=True)
            except Exception as error:
                write_outputs(
                    output,
                    rows,
                    config,
                    environment,
                    compatibility,
                    main_info,
                    time.perf_counter() - started,
                )
                summary = json.loads((output / 'summary.json').read_text())
                summary.update(status='failed', error_type=type(error).__name__, error=str(error))
                save_json(output / 'summary.json', summary)
                raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--quick-test', action='store_true', help='Короткая проверка, не результат статьи'
    )
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--n-models', type=int, choices=[16, 32, 64], default=16)
    parser.add_argument(
        '--main-seed',
        type=int,
        default=0,
        help='Seed for sampling and the initial ensemble selection',
    )
    parser.add_argument(
        '--evaluation-seeds', type=int, default=3, help='Number of retraining seeds after selection'
    )
    parser.add_argument(
        '--result-pointer', type=Path, help='Private path for the completed run pointer'
    )
    args = parser.parse_args()
    if args.main_seed < 0 or args.evaluation_seeds < 1:
        parser.error('main-seed must be nonnegative and evaluation-seeds must be positive')
    run(args)
