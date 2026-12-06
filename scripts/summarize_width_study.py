#!/usr/bin/env python3
"""Report complete, independently replayed width selections; never train or select by test."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics

import numpy as np
from verify_width_study import WIDTHS, load_config_and_markers, read_json, require, sha256

COLORS = {256: '#138a83', 384: '#205b94', 512: '#c46a28'}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def ratio(numerator, denominator):
    return (
        None
        if numerator is None or denominator is None or denominator <= 0
        else numerator / denominator
    )


def fmt(value, digits=3):
    return 'не измерено' if value is None else f'{value:.{digits}f}'


def load_evidence(run):
    config, fp, rows, markers = load_config_and_markers(run)
    paths = [
        run / name
        for name in (
            'verification-cpu.json',
            'verification-cuda.json',
            'verification-gpu.json',
            'verification.json',
        )
        if (run / name).is_file()
    ]
    require(paths, 'Independent verification is required before reporting')
    verifications = []
    for path in paths:
        value = read_json(path)
        require(
            value['status'] == 'passed' and value['fingerprint'] == fp,
            'Unsuccessful or foreign verification',
        )
        require(
            value['completed_runs'] == len(rows)
            and value['split_prediction_arrays_checked'] == 2 * len(rows),
            'Incomplete verification',
        )
        verifications.append(
            {
                'file': path.name,
                'sha256': sha256(path),
                'device': value['device'],
                'verified_at_utc': value['verified_at_utc'],
                'initialization_hashes_reconstructed': value['initialization_hashes_reconstructed'],
                'max_replay_difference': max(
                    p['replay_max_abs_difference'] for p in value['predictions']
                ),
                'max_member_replay_difference': max(
                    p['member_replay_max_abs_difference'] for p in value['predictions']
                ),
            }
        )
    return config, fp, rows, verifications


def analyze(config, rows):
    aggregates, effects = [], []
    metrics = (
        'train_seconds',
        'peak_gpu_allocated_mib',
        'peak_gpu_reserved_mib',
        'inference_batch_seconds',
        'inference_rows_per_second',
        'ensemble_members',
        'initial_logical_parameters',
        'initial_physical_parameters',
        'final_logical_parameters',
        'final_physical_parameters',
    )
    for width in WIDTHS:
        selected = [rows[(width, seed)] for seed in config['selection_seeds']]
        aggregate = {
            'width': width,
            'n_selections': len(selected),
            'mean_test_rmse': statistics.mean(row['rmse_test'] for row in selected),
            'std_test_rmse_ddof0': statistics.pstdev(row['rmse_test'] for row in selected),
            'mean_validation_rmse': statistics.mean(row['rmse_val'] for row in selected),
        }
        aggregate.update(
            {f'mean_{metric}': mean(row[metric] for row in selected) for metric in metrics}
        )
        aggregate['total_train_seconds'] = sum(row['train_seconds'] for row in selected)
        aggregates.append(aggregate)
        if width == 384:
            continue
        for seed in config['selection_seeds']:
            candidate, baseline = rows[(width, seed)], rows[(384, seed)]
            effect = {
                'width': width,
                'selection_seed': seed,
                'test_rmse_difference_vs_384': candidate['rmse_test'] - baseline['rmse_test'],
                'test_rmse_relative_change_vs_384': candidate['rmse_test'] / baseline['rmse_test']
                - 1,
                'validation_rmse_difference_vs_384': candidate['rmse_val'] - baseline['rmse_val'],
            }
            for metric in metrics:
                effect[f'{metric}_ratio_vs_384'] = ratio(candidate[metric], baseline[metric])
            effects.append(effect)
    return aggregates, effects


def figures(output, config, rows, effects):
    os.environ['MPLBACKEND'] = 'Agg'
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10,
            'axes.spines.top': False,
            'axes.spines.right': False,
        }
    )
    seeds = config['selection_seeds']
    x = np.arange(len(seeds))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout='constrained')
    for index, width in enumerate(WIDTHS):
        group = [rows[(width, seed)] for seed in seeds]
        positions = x + (index - 1) * 0.15
        axes[0].scatter(
            positions, [r['rmse_test'] for r in group], color=COLORS[width], label=str(width), s=42
        )
        axes[1].scatter(positions, [r['train_seconds'] for r in group], color=COLORS[width], s=42)
        memory = [r['peak_gpu_allocated_mib'] for r in group]
        if all(value is not None for value in memory):
            axes[2].scatter(positions, memory, color=COLORS[width], s=42)
    for axis in axes:
        axis.set_xticks(x, seeds)
        axis.set_xlabel('Seed полного отбора')
        axis.grid(axis='y', alpha=0.2)
    axes[0].set(title='Качество ансамбля', ylabel='Test RMSE ↓')
    axes[0].ticklabel_format(axis='y', style='plain', useOffset=False)
    axes[0].legend(title='Ширина', frameon=False)
    axes[1].set(title='Время полного отбора', ylabel='Секунды ↓')
    axes[2].set(title='Пиковая память обучения', ylabel='CUDA allocated, MiB ↓')
    if all(row['peak_gpu_allocated_mib'] is None for row in rows.values()):
        axes[2].text(0.5, 0.5, 'GPU-память не измерялась', ha='center', transform=axes[2].transAxes)
    scope = (
        'SMOKE — не исследовательский результат'
        if config['quick']
        else 'California Housing — ширина базовых ReLU MLP'
    )
    fig.suptitle(
        f'{scope}\nN={config["n_models"]}; одинаковые HP-пулы, разные размеры и начальные тензоры'
    )
    fig.savefig(output / 'quality_cost.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout='constrained')
    for width in (256, 512):
        group = [r for r in effects if r['width'] == width]
        offset = -0.06 if width == 256 else 0.06
        axes[0].scatter(
            x + offset,
            [100 * r['test_rmse_relative_change_vs_384'] for r in group],
            label=str(width),
            color=COLORS[width],
            s=42,
        )
        axes[1].scatter(
            x + offset, [r['train_seconds_ratio_vs_384'] for r in group], color=COLORS[width], s=42
        )
        axes[2].scatter(
            x + offset,
            [r['inference_batch_seconds_ratio_vs_384'] for r in group],
            color=COLORS[width],
            s=42,
        )
    for axis, baseline in zip(axes, (0, 1, 1), strict=True):
        axis.axhline(baseline, color='gray', linestyle='--', linewidth=1)
        axis.set_xticks(x, seeds)
        axis.set_xlabel('Seed полного отбора')
        axis.grid(axis='y', alpha=0.2)
    axes[0].set(title='Качество относительно ширины 384', ylabel='Изменение test RMSE, % ↓')
    axes[0].legend(title='Ширина', frameon=False)
    axes[1].set(title='Время обучения относительно 384', ylabel='Отношение времени ↓')
    axes[2].set(
        title='Задержка inference относительно 384', ylabel='Отношение медианных задержек ↓'
    )
    fig.suptitle(
        'Парные сравнения полных процедур\nЧисло checkpoint и ранняя остановка различаются; это не время одинакового числа шагов'
    )
    fig.savefig(output / 'paired_differences.png', dpi=180)
    plt.close(fig)


def report(output, config, fp, rows, aggregates, effects, verifications):
    lines = ['# Ширина базовых ReLU MLP при N=16', '']
    if config['quick']:
        lines += [
            '**SMOKE: уменьшенные данные и две эпохи. Это техническая проверка, не исследовательский результат.**',
            '',
        ]
    lines += [
        f'California Housing; {config["n_models"]} начальных кандидатов; ширины 256/384/512; seed {config["selection_seeds"]}. '
        'Для всех девяти условий выполнены новые полные отборы, включая контрольную ширину 384. '
        'Исторические результаты активаций не подставлялись вместо нового контроля.',
        '',
        '| Ширина | Test RMSE, среднее ± population SD | Средняя validation RMSE | Среднее время отбора, с | Средняя peak allocated / reserved, MiB | Среднее число checkpoint |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for row in aggregates:
        lines.append(
            f'| {row["width"]} | {row["mean_test_rmse"]:.6f} ± {row["std_test_rmse_ddof0"]:.6f} | {row["mean_validation_rmse"]:.6f} | {row["mean_train_seconds"]:.1f} | {fmt(row["mean_peak_gpu_allocated_mib"], 1)} / {fmt(row["mean_peak_gpu_reserved_mib"], 1)} | {row["mean_ensemble_members"]:.2f} |'
        )
    lines += [
        '',
        '![Качество и стоимость](quality_cost.png)',
        '',
        '## Парные эффекты относительно ширины 384',
        '',
        '| Ширина | Seed | Δ test RMSE | Изменение test RMSE | Δ validation RMSE | Время / 384 | Peak allocated / 384 | Inference / 384 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in effects:
        lines.append(
            f'| {row["width"]} | {row["selection_seed"]} | {row["test_rmse_difference_vs_384"]:+.6f} | {100 * row["test_rmse_relative_change_vs_384"]:+.3f}% | {row["validation_rmse_difference_vs_384"]:+.6f} | {row["train_seconds_ratio_vs_384"]:.3f} | {fmt(row["peak_gpu_allocated_mib_ratio_vs_384"])} | {fmt(row["inference_batch_seconds_ratio_vs_384"])} |'
        )
    lines += ['']
    for width in (256, 512):
        group = [r for r in effects if r['width'] == width]
        gap = statistics.mean(r['test_rmse_difference_vs_384'] for r in group)
        wins = sum(r['test_rmse_difference_vs_384'] < 0 for r in group)
        lines.append(
            f'- Ширина {width}: средняя парная Δ test RMSE **{gap:+.6f}**; меньшая ошибка в **{wins}/{len(group)}** seed. '
            f'Среднее отношение времени отбора — **{statistics.mean(r["train_seconds_ratio_vs_384"] for r in group):.3f}**.'
        )
    lines += [
        '',
        'Отношения сначала вычисляются внутри seed, затем усредняются. Три seed — описательное свидетельство, '
        'а не доказательство превосходства или эквивалентности. Ни один вариант не исключается из отчёта по результату test.',
        '',
        '![Парные различия](paired_differences.png)',
        '',
        '## Параметры и inference',
        '',
        '| Ширина | Исходные логические / физические параметры, среднее | Финальные логические / физические параметры, среднее | Средняя медианная задержка batch, мс | Средняя пропускная способность, строк/с |',
        '|---:|---:|---:|---:|---:|',
    ]
    for row in aggregates:
        lines.append(
            f'| {row["width"]} | {row["mean_initial_logical_parameters"]:.0f} / {row["mean_initial_physical_parameters"]:.0f} | {row["mean_final_logical_parameters"]:.0f} / {row["mean_final_physical_parameters"]:.0f} | {1000 * row["mean_inference_batch_seconds"]:.3f} | {row["mean_inference_rows_per_second"]:.0f} |'
        )
    first = next(iter(rows.values()))
    lines += [
        '',
        f'Inference измеряется на прогретом batch из {first["inference_batch_size"]} строк: '
        f'медиана {first["inference_repeats"]} повторов с синхронизацией устройства. '
        'Это измерение сохранённого выбранного ансамбля; число checkpoint может различаться. '
        'Предобработка и передача batch на GPU исключены, одноразовые стартовые задержки не представлены.',
        '',
        'Логические параметры исключают padding; физические считают выделенные параметры PyTorch. '
        'Peak allocated/reserved относятся к аллокатору PyTorch во время обучения, а не к полной GPU-памяти или отдельному пику inference. '
        'Равное число параметров не означает одинаковые задержку и память.',
        '',
        '## Все девять запусков',
        '',
        '| Ширина | Seed | Validation RMSE | Test RMSE | Отбор, с | Checkpoint | Начальные логические параметры | Финальные логические параметры |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for width in WIDTHS:
        for seed in config['selection_seeds']:
            row = rows[(width, seed)]
            lines.append(
                f'| {width} | {seed} | {row["rmse_val"]:.6f} | {row["rmse_test"]:.6f} | {row["train_seconds"]:.1f} | {row["ensemble_members"]} | {row["initial_logical_parameters"]} | {row["final_logical_parameters"]} |'
            )
    lines += [
        '',
        '## Протокол и ограничения',
        '',
        '- Общие исходные train/validation/test splits и train-only предобработка с seed 0. Поиск гиперпараметров для каждого seed одинаков между ширинами; число исходных кандидатов фиксировано.',
        '- Размеры тензоров при разных ширинах различаются, поэтому одинаковый seed не означает одинаковые начальные веса или dropout-маски. Проверяется воспроизводимая инициализация каждого условия отдельно.',
        '- Все девять отборов выполнены заново на одном устройстве. Порядок ширин циклически сбалансирован между seed. Временной дрейф устройства не исключён.',
        '- Сравнивается полная процедура с early stopping и отбором по validation, без условных переобучений. Одинаковы поисковый диапазон и правила остановки, но число шагов и итоговых checkpoint различаются.',
        '- Время отбора включает передачу train/validation, обучение, progress logging и materialization predictor; исключает предобработку, аудит инициализации, оценку test и сохранение результатов.',
        '- Общий диапазон HP не доказывает оптимальность настройки каждой ширины. Это проверка замены ширины при фиксированном протоколе, а не сравнение оптимальных архитектур при одинаковом времени или параметрах.',
        '- Один датасет, ReLU, собственная реализация и три полных seed. Test ранее просматривался в проекте; анализ исследовательский. Не объединяем эти результаты с пилотом N=2 или активационным блоком.',
        '- Изменение качества не объясняется одной ёмкостью сети: одновременно меняются траектория оптимизации и состав выбранного ансамбля.',
        '',
        '## Проверка и артефакты',
        '',
        f'- Fingerprint: `{fp}`.',
        f'- Проверены {len(rows)} моделей и {2 * len(rows)} validation/test массивов, включая предсказания каждого выбранного checkpoint.',
        '- Проверка включает SHA-манифесты, исходники и данные, точный HP-пул, реальные ширины сохранённых сетей, исходные/финальные логические и физические параметры.',
        '- Побайтная реконструкция начальных весов проверяется только при совпадении ОС, архитектуры CPU и версии PyTorch. При межплатформенном CPU replay этот hash-check явно пропускается: размеры параметров и финальные предсказания по-прежнему проверяются. Число проверенных initial hash указано ниже; это не обещание одинаковой инициализации между платформами.',
        '- `per_selection.csv`, `aggregate.csv`, `paired_differences.csv`, `analysis.json` и `evidence/` сохраняют точные значения и происхождение.',
    ]
    for value in verifications:
        lines.append(
            f'- {value["file"]} ({value["device"]}): initial hash реконструировано {value["initialization_hashes_reconstructed"]}/{len(rows)}; максимальное отклонение ensemble {value["max_replay_difference"]:.3g}, checkpoint {value["max_member_replay_difference"]:.3g}; SHA-256 `{value["sha256"]}`.'
        )
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run_dir.resolve(), args.output_dir.resolve()
    require(
        not output.is_relative_to(run), 'Report must be outside the immutable experiment directory'
    )
    config, fp, rows, verifications = load_evidence(run)
    aggregates, effects = analyze(config, rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(
        output / 'per_selection.csv',
        [
            {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
            for row in rows.values()
        ],
    )
    write_csv(output / 'aggregate.csv', aggregates)
    write_csv(output / 'paired_differences.csv', effects)
    write_json(
        output / 'analysis.json',
        {
            'fingerprint': fp,
            'quick': config['quick'],
            'config': config,
            'per_selection': list(rows.values()),
            'aggregate': aggregates,
            'paired_differences_vs_384': effects,
            'verifications': verifications,
            'statistical_superiority_established': False,
            'statistical_equivalence_established': False,
        },
    )
    evidence = output / 'evidence'
    evidence.mkdir(exist_ok=True)
    for name in ['config.json', 'summary.json', 'metrics.csv'] + [v['file'] for v in verifications]:
        shutil.copy2(run / name, evidence / name)
    write_json(evidence / 'source_hashes.json', config['source_hashes'])
    (evidence / 'SHA256SUMS').write_text(
        ''.join(
            f'{sha256(p)}  {p.name}\n'
            for p in sorted(evidence.iterdir())
            if p.is_file() and p.name != 'SHA256SUMS'
        )
    )
    figures(output, config, rows, effects)
    report(output, config, fp, rows, aggregates, effects, verifications)
    print(f'Width report: {output / "report.md"}')


if __name__ == '__main__':
    main()
