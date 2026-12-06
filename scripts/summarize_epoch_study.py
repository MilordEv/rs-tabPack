#!/usr/bin/env python3
"""Summarize verified selections separately from the fixed-work benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import statistics

from verify_epoch_study import MODES, load_rows, read_json, require, sha256


def describe(values):
    """Population SD describes observed seeds; it is not a confidence interval."""
    return dict(
        n=len(values), mean=statistics.mean(values), population_sd=statistics.pstdev(values)
    )


def paired_metrics(rows):
    pairs = []
    for seed, phase in sorted({(seed, phase) for seed, phase, mode in rows}):
        packed, sequential = (rows[(seed, phase, mode)] for mode in MODES)
        pair = dict(selection_seed=seed, phase=phase)
        for mode, row in zip(MODES, (packed, sequential), strict=True):
            pair.update(
                {
                    f'{mode}_rmse': row['rmse_test'],
                    f'{mode}_validation_rmse': row['rmse_val'],
                    f'{mode}_seconds': row['train_seconds'],
                    f'{mode}_training_only_seconds': row['training_only_seconds'],
                    f'{mode}_model_updates': row['model_updates'],
                    f'{mode}_epochs': row['n_epochs'],
                    f'{mode}_selected_checkpoints': row['ensemble_members'],
                    f'{mode}_unique_model_ids': len(set(row['selected_indices'])),
                    f'{mode}_peak_allocated_mib': row['peak_gpu_allocated_mib'],
                    f'{mode}_peak_reserved_mib': row['peak_gpu_reserved_mib'],
                }
            )
        pair.update(
            sequential_minus_packed_rmse=sequential['rmse_test'] - packed['rmse_test'],
            sequential_over_packed_seconds=sequential['train_seconds'] / packed['train_seconds'],
            sequential_over_packed_training_only=sequential['training_only_seconds']
            / packed['training_only_seconds'],
        )
        pairs.append(pair)
    return pairs


def draw_figures(rows, pairs, output, quick):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/tabpack-epoch-matplotlib')
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    phase = 'selection' if any(p['phase'] == 'selection' for p in pairs) else 'benchmark'
    seeds = sorted({p['selection_seed'] for p in pairs if p['phase'] == phase})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, field, title in zip(
        axes,
        ('rmse_test', 'train_seconds', 'peak_gpu_allocated_mib'),
        ('Test RMSE', 'Full lifecycle time, s', 'Lifecycle peak allocated, MiB'),
        strict=True,
    ):
        for seed in seeds:
            values = [rows[(seed, phase, mode)][field] for mode in MODES]
            if all(value is not None for value in values):
                axis.plot([0, 1], values, marker='o', label=f'seed {seed}')
        axis.set_xticks([0, 1], MODES)
        axis.set_title(title)
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend()
        else:
            axis.text(
                0.5, 0.5, 'CUDA measurement unavailable', ha='center', transform=axis.transAxes
            )
    fig.suptitle(
        'Technical quick check only'
        if quick
        else (
            'Fixed-work benchmark only'
            if phase == 'benchmark'
            else 'Complete selections; paired seeds'
        )
    )
    fig.tight_layout()
    fig.savefig(output / 'paired_results.png', dpi=180)
    plt.close(fig)

    benchmark = [p for p in pairs if p['phase'] == 'benchmark']
    if not benchmark:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    positions = [f'{mode}\nseed {p["selection_seed"]}' for p in benchmark for mode in MODES]
    for axis, fields, labels, title in (
        (
            axes[0],
            ('training_only_seconds', 'seconds'),
            ('Training epochs', 'Full lifecycle'),
            'Fixed-work time, s',
        ),
        (
            axes[1],
            ('peak_allocated_mib', 'peak_reserved_mib'),
            ('Allocated', 'Reserved'),
            'Lifecycle CUDA peak, MiB',
        ),
    ):
        for offset, field, label in zip((-0.18, 0.18), fields, labels, strict=True):
            values = [p[f'{mode}_{field}'] for p in benchmark for mode in MODES]
            present = [(i, value) for i, value in enumerate(values) if value is not None]
            if present:
                axis.bar(
                    [i + offset for i, _ in present],
                    [value for _, value in present],
                    width=0.36,
                    label=label,
                )
        axis.set_xticks(range(len(positions)), positions)
        axis.set_title(title)
        axis.grid(axis='y', alpha=0.25)
        if axis.containers:
            axis.legend()
        else:
            axis.text(
                0.5, 0.5, 'CUDA measurement unavailable', ha='center', transform=axis.transAxes
            )
    fig.suptitle('Fixed work; benchmark quality is not final ensemble quality')
    fig.tight_layout()
    fig.savefig(output / 'fixed_work.png', dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4))
    for pair in benchmark:
        for mode in MODES:
            values = rows[(pair['selection_seed'], 'benchmark', mode)].get(
                'training_epoch_seconds', []
            )
            if values:
                axis.plot(
                    range(1, len(values) + 1),
                    values,
                    marker='o',
                    label=f'{mode}, seed {pair["selection_seed"]}',
                )
    if axis.lines:
        axis.legend()
    axis.set(
        xlabel='Epoch',
        ylabel='Training epoch time, s',
        title='Fixed work: synchronized training epochs',
    )
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / 'fixed_work_epochs.png', dpi=180)
    plt.close(fig)
    return ['fixed_work.png', 'fixed_work_epochs.png']


def build_report(run, output):
    config, fp, rows, _ = load_rows(run)
    successful = []
    for path in sorted(run.glob('verification*.json')):
        evidence = read_json(path)
        if (
            evidence.get('status') == 'passed'
            and evidence.get('fingerprint') == fp
            and evidence.get('completed_runs') == len(rows)
            and evidence.get('split_prediction_arrays_checked') == 2 * len(rows)
        ):
            successful.append(path)
    require(successful, 'A complete matching checkpoint replay verification is required')
    pairs = paired_metrics(rows)
    selection = [pair for pair in pairs if pair['phase'] == 'selection']
    selection_summary = {}
    if selection:
        selection_summary = {
            mode: describe([pair[f'{mode}_rmse'] for pair in selection]) for mode in MODES
        }
        selection_summary['sequential_minus_packed_rmse'] = describe(
            [pair['sequential_minus_packed_rmse'] for pair in selection]
        )
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'paired_metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    result = dict(
        quick=config['quick'],
        fingerprint=fp,
        archived_config_fingerprint=fp,
        report_generator=dict(path=str(Path(__file__).resolve()), sha256=sha256(Path(__file__))),
        n_independent_seed_pairs=len(selection),
        selection_rmse_summary=selection_summary,
        paired_results=pairs,
        statistical_equivalence_established=False,
        evidence=[dict(file=p.name, sha256=sha256(p)) for p in successful],
    )
    (output / 'analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    figures = draw_figures(rows, pairs, output, config['quick'])
    status = (
        '**Техническая проверка; научные выводы по ней делать нельзя.**'
        if config['quick']
        else (
            f'Завершено {len(selection)} независимых пар полных отборов ансамбля.'
            if selection
            else 'Выполнен только benchmark одинакового объёма работы; полного отбора нет.'
        )
    )
    lines = [
        '# Packed и последовательное обучение внутри эпохи',
        '',
        status,
        '',
        'Каждая модель завершает свою эпоху до общей валидации и онлайн-отбора. '
        'Начальные веса, пулы гиперпараметров и потоки случайности согласованы.',
        '',
        '| Seed | Этап | RMSE packed | RMSE sequential | Δ RMSE seq−packed | Время seq/packed |',
        '|---|---|---|---|---|---|',
    ]
    for pair in pairs:
        lines.append(
            f'| {pair["selection_seed"]} | {pair["phase"]} | {pair["packed_rmse"]:.6f} | '
            f'{pair["sequential_rmse"]:.6f} | {pair["sequential_minus_packed_rmse"]:+.6f} | '
            f'{pair["sequential_over_packed_seconds"]:.3f} |'
        )
    if selection:
        lines += [
            '',
            'RMSE полных отборов: среднее ± population SD (`ddof=0`), без доверительных интервалов.',
            '',
        ]
        for mode in MODES:
            summary = selection_summary[mode]
            lines.append(
                f'- {mode}: {summary["mean"]:.6f} ± {summary["population_sd"]:.6f}; n={summary["n"]}.'
            )
        summary = selection_summary['sequential_minus_packed_rmse']
        lines += [
            f'- Парная разность sequential−packed: {summary["mean"]:+.6f} ± {summary["population_sd"]:.6f}.'
        ]
    lines += [
        '',
        '| Seed | Этап | Checkpoint / уникальных model ID packed | Checkpoint / уникальных model ID sequential |',
        '|---|---|---|---|',
    ]
    for pair in pairs:
        lines.append(
            f'| {pair["selection_seed"]} | {pair["phase"]} | '
            f'{pair["packed_selected_checkpoints"]} / {pair["packed_unique_model_ids"]} | '
            f'{pair["sequential_selected_checkpoints"]} / {pair["sequential_unique_model_ids"]} |'
        )
    lines += [
        '',
        'Несколько выбранных checkpoint могут происходить от одной исходной модели.',
        '',
        '![Парные результаты](paired_results.png)',
        '',
    ]
    if figures:
        lines += [
            'Отдельный benchmark фиксирует число обновлений, а не качество финального ансамбля.',
            '',
            '![Фиксированная работа: время и память](fixed_work.png)',
            '',
            '![Время отдельных эпох](fixed_work_epochs.png)',
            '',
        ]
    lines += [
        'Ограничения интерпретации:',
        '',
        '- Сравнивается наша контролируемая реализация. Отдельные dropout generators требуют '
        'per-model вызовов генерации масок и их объединения даже в packed-режиме. Это добавляет '
        'накладные расходы относительно обычного packed dropout; их величина отдельно не измерена. '
        'Измеренный speedup нельзя выдавать за ускорение оригинального кода авторов.',
        '- Padding одинаковый; все singleton-модели и состояния optimizer остаются на GPU. '
        'Это не сравнение с компактными MLP или выгрузкой неактивных моделей. Память не обязана уменьшаться в N раз.',
        '- Lifecycle time включает перенос данных, setup, обучение, validation, checkpoint selection '
        'и создание predictor. Training-only time включает permutations, dropout, indexing, backward, '
        'optimizer и синхронизацию эпох; исключает setup и validation/selection. Первая эпоха включает '
        'ленивую инициализацию optimizer. Benchmark на одном seed не оценивает распределение speedup.',
        '- Peak allocated/reserved — память allocator PyTorch за весь lifecycle, включая transient copies '
        'при создании singleton packs. Наблюдения памяти на границах эпох не являются peak отдельной эпохи.',
        '- Финальные predictor обоих режимов упакованы. Их inference latency не сравнивает sequential '
        'и packed inference.',
        '- Разные kernels/округление могут изменить выбор checkpoint и early stopping. Численная близость '
        'и небольшие парные различия по трём seed не доказывают статистической эквивалентности. '
        'Скорость полного отбора может включать разное число обновлений; это отделено от fixed-work benchmark.',
        '- Test California уже использовался ранее; вывод ограничен этим датасетом и условиями запуска.',
        '',
        'Генератор отчёта, его SHA-256, fingerprint архивной конфигурации и SHA-256 replay evidence '
        'записаны в `analysis.json`. Этот локальный анализ может быть новее замороженной архивной версии кода.',
        '',
    ]
    (output / 'report.md').write_text('\n'.join(lines))
    print(output / 'report.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    build_report(args.run_dir.resolve(), args.output or args.run_dir / 'report')


if __name__ == '__main__':
    main()
