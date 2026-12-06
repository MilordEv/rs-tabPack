#!/usr/bin/env python3
"""Report three verified full comparisons. Never train or modify run artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from summarize_comparison import LABELS, METHODS, load_verified_run, read_json, sha256

MAIN_SEEDS = (0, 10, 20)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(value: float, name: str, *, positive: bool = False) -> float:
    require(isinstance(value, (int, float)) and math.isfinite(value), f'Nonfinite {name}')
    require(not positive or value > 0, f'Nonpositive {name}')
    return float(value)


def load_series(series: Path) -> list[dict]:
    """Use existing artifact validation, then enforce the full-series protocol."""
    runs = []
    for seed in MAIN_SEEDS:
        run = (series / f'main-{seed}').resolve()
        summary, methods, records, verification, verification_path = load_verified_run(run)
        config = summary['config']
        require(config['main_seed'] == seed, f'Wrong main seed in {run}')
        require(
            config['seeds'] == list(range(seed + 1, seed + 4)), f'Wrong retraining seeds in {run}'
        )
        require(
            not config['quick'] and not config['paper'] and config['suite'] == 'reproduction',
            f'Expected full N=16 reproduction, not smoke or paper mode: {run}',
        )
        require(
            config['n_models'] == 16 and config['max_epochs'] is None,
            f'Unexpected candidate count or epoch cap: {run}',
        )
        require(config['preprocessing_seed'] == 0, f'Unexpected preprocessing seed: {run}')
        require(config['environment']['device'] == 'cuda', f'Expected CUDA measurements: {run}')
        for name, digest in config['source_hashes'].items():
            path = (run / 'source_snapshot' / name).resolve()
            require(path.is_relative_to(run / 'source_snapshot'), f'Unsafe source path: {name}')
            require(sha256(path) == digest, f'Archived source differs: {path}')
        for method in METHODS:
            require(
                methods[method]['width'] == '384' and methods[method]['activation'] == 'relu',
                f'Unexpected architecture: {run}/{method}',
            )
            main = read_json(run / method / 'main.json')
            total = finite(main['train_seconds'], 'main time', positive=True)
            total += sum(
                finite(row['train_seconds'], 'retraining time', positive=True)
                for row in records[method]
            )
            require(
                math.isclose(total, methods[method]['total_train_seconds'], rel_tol=1e-12),
                f'Total training time disagrees with stage records: {run}/{method}',
            )
        provenance = {
            'data': sha256(run / 'source_snapshot/data/california/SOURCE.json'),
            'vendor': sha256(run / 'source_snapshot/vendor/SOURCE.json'),
            'requirements': sha256(run / 'source_snapshot/requirements.txt'),
            'environment_pip_freeze': sha256(run / 'environment-pip-freeze.txt'),
            'data_shapes': sha256(run / 'data_shapes.json'),
        }
        cpu_path = run / 'verification-cpu.json'
        cpu_verification = read_json(cpu_path) if cpu_path.exists() else None
        if cpu_verification is not None:
            require(
                cpu_verification['status'] == 'passed' and cpu_verification['device'] == 'cpu',
                f'Local CPU replay failed: {run}',
            )
            require(
                cpu_verification['fingerprint'] == verification['fingerprint'],
                f'CPU and GPU replay fingerprints differ: {run}',
            )
            require(
                cpu_verification['prediction_files_checked'] == 6
                and len(cpu_verification['predictions']) == 6
                and all(row['replay_within_tolerance'] for row in cpu_verification['predictions']),
                f'Incomplete local predictor replay: {run}',
            )
        runs.append(
            {
                'path': run,
                'config': config,
                'methods': methods,
                'records': records,
                'verification': verification,
                'verification_path': verification_path,
                'cpu_verification': cpu_verification,
                'shared_artifact_hashes': provenance,
                'preprocessing_sha256': sha256(run / 'preprocessing.pt'),
            }
        )
    base = runs[0]
    for item in runs[1:]:
        # Only the outer RNGs and implementation order may change in this series.
        ignored = {'main_seed', 'seeds', 'method_order'}
        actual = {key: value for key, value in item['config'].items() if key not in ignored}
        expected = {key: value for key, value in base['config'].items() if key not in ignored}
        require(
            actual == expected, f'Configuration/environment/provenance mismatch: {item["path"]}'
        )
        require(
            item['shared_artifact_hashes'] == base['shared_artifact_hashes'],
            f'Data, source provenance, environment or split dimensions differ: {item["path"]}',
        )
    return runs


def analyze(runs: list[dict]) -> dict:
    selections = []
    for item in runs:
        row = {
            'main_seed': item['config']['main_seed'],
            'retraining_seeds': ','.join(map(str, item['config']['seeds'])),
            'method_order': item['config']['method_order'],
        }
        for method in METHODS:
            summary = item['methods'][method]
            scores = [record['test_rmse'] for record in item['records'][method]]
            row[f'{method}_mean_rmse'] = statistics.mean(scores)
            row[f'{method}_conditional_sd_rmse_ddof0'] = statistics.pstdev(scores)
            for name in (
                'main_train_seconds',
                'evaluation_train_seconds',
                'total_train_seconds',
                'main_peak_gpu_allocated_mib',
                'median_inference_batch_seconds',
            ):
                value = summary[name]
                row[f'{method}_{name}'] = (
                    None if value is None else finite(value, name, positive=True)
                )
        row['rmse_gap_own_minus_upstream'] = row['own_relu_mean_rmse'] - row['upstream_mean_rmse']
        row['total_training_time_ratio_own_over_upstream'] = (
            row['own_relu_total_train_seconds'] / row['upstream_total_train_seconds']
        )
        row['selection_time_ratio_own_over_upstream'] = (
            row['own_relu_main_train_seconds'] / row['upstream_main_train_seconds']
        )
        selections.append(row)
    methods = {}
    for method in METHODS:
        means = [row[f'{method}_mean_rmse'] for row in selections]
        methods[method] = {
            'n_full_selections': len(selections),
            'retrainings_per_selection': 3,
            'mean_rmse': statistics.mean(means),
            'sd_between_selection_means_ddof0': statistics.pstdev(means),
            'mean_total_train_seconds': statistics.mean(
                row[f'{method}_total_train_seconds'] for row in selections
            ),
            'sum_total_train_seconds': sum(
                row[f'{method}_total_train_seconds'] for row in selections
            ),
        }
    gaps = [row['rmse_gap_own_minus_upstream'] for row in selections]
    ratios = [row['total_training_time_ratio_own_over_upstream'] for row in selections]
    evidence = []
    for item in runs:
        evidence.append(
            {
                'run': str(item['path']),
                'main_seed': item['config']['main_seed'],
                'fingerprint': item['verification']['fingerprint'],
                'summary_sha256': sha256(item['path'] / 'summary.json'),
                'verification_file': item['verification_path'].name,
                'verification_sha256': sha256(item['verification_path']),
                'verified_prediction_files': item['verification']['prediction_files_checked'],
                'preprocessing_sha256': item['preprocessing_sha256'],
                'local_cpu_replay': (
                    None
                    if item['cpu_verification'] is None
                    else {
                        'file': 'verification-cpu.json',
                        'sha256': sha256(item['path'] / 'verification-cpu.json'),
                        'prediction_files_checked': item['cpu_verification'][
                            'prediction_files_checked'
                        ],
                        'max_abs_prediction_difference': max(
                            row['replay_max_abs_difference']
                            for row in item['cpu_verification']['predictions']
                        ),
                    }
                ),
            }
        )
    return {
        'status': 'complete_verified_full_series',
        'n_full_repeats_per_method': 3,
        'n_full_selections_total': 6,
        'n_conditional_retrainings_total': 18,
        'n_training_stages_total': 24,
        'main_seeds': list(MAIN_SEEDS),
        'statistical_equivalence_established': False,
        'all_local_cpu_replays_passed': all(item['cpu_verification'] is not None for item in runs),
        'aggregation': 'Mean three retrainings within each selection; mean and population SD across three selection means.',
        'methods': methods,
        'per_selection': selections,
        'mean_rmse_gap_own_minus_upstream': statistics.mean(gaps),
        'sd_rmse_gap_between_selections_ddof0': statistics.pstdev(gaps),
        'own_lower_rmse_full_repeats': sum(gap < 0 for gap in gaps),
        'mean_total_training_time_ratio_own_over_upstream': statistics.mean(ratios),
        'preprocessing_serializations_identical': len(
            {item['preprocessing_sha256'] for item in runs}
        )
        == 1,
        'shared_config': {
            key: value
            for key, value in runs[0]['config'].items()
            if key not in {'main_seed', 'seeds', 'method_order'}
        },
        'shared_artifact_hashes': runs[0]['shared_artifact_hashes'],
        'evidence': evidence,
    }


def make_figure(output: Path, analysis: dict) -> bool:
    try:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    rows = analysis['per_selection']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for method, color in zip(METHODS, ('#205b94', '#138a83')):
        axes[0].plot(
            range(3),
            [row[f'{method}_mean_rmse'] for row in rows],
            'o-',
            color=color,
            label=LABELS[method],
        )
    axes[0].set(ylabel='Test RMSE ↓', title='Среднее трёх переобучений')
    axes[0].ticklabel_format(axis='y', style='plain', useOffset=False)
    axes[0].legend(frameon=False)
    axes[1].plot(
        range(3), [row['total_training_time_ratio_own_over_upstream'] for row in rows], 'o-'
    )
    axes[1].axhline(1, linestyle='--', color='gray')
    axes[1].set(ylabel='Время: наша / авторская ↓', title='Отбор + три переобучения')
    for axis in axes:
        axis.set_xticks(range(3), MAIN_SEEDS)
        axis.set_xlabel('Seed полного отбора')
        axis.grid(axis='y', alpha=0.2)
    fig.suptitle('California Housing, N=16: три полных повтора на реализацию')
    fig.savefig(output / 'full_comparison.png', dpi=180)
    plt.close(fig)
    return True


def report(analysis: dict, figure: bool) -> str:
    lines = [
        '# Сравнение нашей и авторской реализаций TabPack',
        '',
        '**Выполнены три полных повтора для каждой реализации: 6 отборов и 18 условных переобучений, всего 24 этапа обучения.**',
        '',
        'California Housing, N=16, ReLU, ширина 384, без ограничения эпох. '
        'В каждом повторе обе реализации заново обучают общий исходный HP-пул и выбирают собственные конфигурации. '
        'Затем выполняются три переобучения выбранных конфигураций с новыми весами. '
        'Исторические запуски 29 ноября и 5 декабря в эту серию не добавляются.',
        '',
        '| Полный повтор, seed | Seed переобучений | Авторская RMSE ± условный SD | Наша RMSE ± условный SD | Δ RMSE, наша − авторская | Время, наша / авторская |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for row in analysis['per_selection']:
        lines.append(
            f'| {row["main_seed"]} | {row["retraining_seeds"]} | '
            f'{row["upstream_mean_rmse"]:.6f} ± {row["upstream_conditional_sd_rmse_ddof0"]:.6f} | '
            f'{row["own_relu_mean_rmse"]:.6f} ± {row["own_relu_conditional_sd_rmse_ddof0"]:.6f} | '
            f'{row["rmse_gap_own_minus_upstream"]:+.6f} | '
            f'{row["total_training_time_ratio_own_over_upstream"]:.3f} |'
        )
    lines += [
        '',
        '**Итоговая единица повторности — полный отбор.** '
        'Сначала усреднены три переобучения внутри каждого отбора, затем рассчитаны среднее и population SD трёх средних. '
        'Девять переобучений на реализацию не считаются девятью независимыми полными экспериментами.',
        '',
        '| Реализация | Средняя RMSE ± SD между средними трёх отборов | Среднее время полного повтора, с |',
        '|---|---:|---:|',
    ]
    for method in METHODS:
        row = analysis['methods'][method]
        lines.append(
            f'| {LABELS[method]} | {row["mean_rmse"]:.6f} ± '
            f'{row["sd_between_selection_means_ddof0"]:.6f} | {row["mean_total_train_seconds"]:.2f} |'
        )
    lines += [
        '',
        f'Средняя разность RMSE «наша − авторская»: **{analysis["mean_rmse_gap_own_minus_upstream"]:+.6f}**; '
        f'наша ошибка меньше в **{analysis["own_lower_rmse_full_repeats"]}/3** полных повторах. '
        f'Среднее отношение полного времени внутри пар: **{analysis["mean_total_training_time_ratio_own_over_upstream"]:.3f}**. '
        'Отрицательная разность RMSE означает преимущество нашей реализации.',
        '',
    ]
    if figure:
        lines += ['![Качество и время трёх полных повторов](full_comparison.png)', '']
    lines += [
        'Проверены манифесты завершения, метрики, сохранённые исходники и успешные проверки всех **18** файлов предсказаний. '
        'Конфигурации совпадают по окружению, условиям обучения, предобработке, исходникам и происхождению данных; '
        'между повторами изменяются seed и порядок реализаций.',
        '',
    ]
    if analysis['all_local_cpu_replays_passed']:
        max_delta = max(
            item['local_cpu_replay']['max_abs_prediction_difference']
            for item in analysis['evidence']
        )
        lines += [
            f'После переноса архивов выполнен независимый локальный CPU replay всех **18** predictors '
            f'с архивными исходниками и весами. Все проверки прошли; максимальное абсолютное '
            f'расхождение прогнозов с сохранёнными: **{max_delta:.3g}**. '
            'Контрольные суммы локальных проверок включены в `analysis.json`.',
            '',
        ]
    if analysis['preprocessing_serializations_identical']:
        lines += [
            'Файлы сохранённой предобработки дополнительно совпали по SHA-256 во всех трёх повторах.',
            '',
        ]
    else:
        lines += [
            'Байты сериализаций предобработки различаются. Совпадение её протокола проверено по seed, исходникам и данным; '
            'численное равенство сериализованных состояний отдельно не проверялось.',
            '',
        ]
    lines += [
        'Порядок реализаций частично сбалансирован; точный порядок каждого повтора указан в `per_selection.csv`. '
        'Время включает передачу train/validation на устройство, обучение, журналирование и создание predictor; '
        'исключает предобработку и последующую сериализацию. Пиковая память относится к PyTorch allocator. '
        'Inference измеряется на разных итоговых ансамблях и не изолирует стоимость одинаковых вычислений.',
        '',
        '**Три полных повтора дают описательное сравнение, но не устанавливают статистическую эквивалентность.** '
        'Test ранее просматривался; исследование разведочное и не воспроизводит весь benchmark статьи. '
        'Проверка сохранённых моделей не является дополнительным обучающим повтором.',
        '',
        'Числа, fingerprints и SHA-256 источников: `analysis.json`; подробные метрики каждого отбора: `per_selection.csv`.',
        '',
    ]
    return '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--series-dir', type=Path, required=True)
    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='Directory for report.md, per_selection.csv and analysis.json',
    )
    args = parser.parse_args()
    series, output = args.series_dir.resolve(), args.output.resolve()
    for seed in MAIN_SEEDS:
        if output.is_relative_to(series / f'main-{seed}'):
            parser.error('--output must be outside individual run directories')
    analysis = analyze(load_series(series))
    # No output is written until every required run and shared condition passes.
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'per_selection.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(analysis['per_selection'][0]))
        writer.writeheader()
        writer.writerows(analysis['per_selection'])
    figure = make_figure(output, analysis)
    (output / 'analysis.json').write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8'
    )
    (output / 'report.md').write_text(report(analysis, figure), encoding='utf-8')
    print(f'Report: {output / "report.md"}')


if __name__ == '__main__':
    main()
