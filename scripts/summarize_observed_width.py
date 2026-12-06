#!/usr/bin/env python3
"""Summarize width metrics transcribed from visible Colab output, without claiming local replay.

This provisional analysis is deliberately separate from summarize_width_study.py,
which requires the downloaded model bundle and independent verification evidence.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics as stats

WIDTHS = (256, 384, 512)
SEEDS = (10, 20, 30)
COLORS = {256: '#138a83', 384: '#205b94', 512: '#c46a28'}
STATUS = 'Colab GPU verified; local archive pending'


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(source):
    rows = [dict(zip(source['columns'], values, strict=True)) for values in source['rows']]
    for row, unique in zip(rows, source['unique_original_models'], strict=True):
        row['unique_original_models'] = unique
    indexed = {(r['width'], r['selection_seed']): r for r in rows}
    assert len(rows) == len(indexed) == 9
    assert set(indexed) == {(width, seed) for width in WIDTHS for seed in SEEDS}
    metrics = [
        'rmse_test',
        'rmse_val',
        'train_seconds',
        'peak_gpu_allocated_mib',
        'peak_gpu_reserved_mib',
        'inference_batch_seconds',
        'ensemble_members',
        'unique_original_models',
        'initial_logical_parameters',
        'initial_physical_parameters',
        'final_logical_parameters',
        'final_physical_parameters',
    ]
    aggregate, pairs = [], []
    for width in WIDTHS:
        group = [indexed[(width, seed)] for seed in SEEDS]
        result = {'width': width, 'n_selection_seeds': 3}
        result.update({f'mean_{key}': stats.mean(row[key] for row in group) for key in metrics})
        result['std_test_rmse_ddof0'] = stats.pstdev(row['rmse_test'] for row in group)
        aggregate.append(result)
        if width == 384:
            continue
        for row in group:
            baseline = indexed[(384, row['selection_seed'])]
            pair = {
                'width': width,
                'selection_seed': row['selection_seed'],
                'test_rmse_difference_vs_384': row['rmse_test'] - baseline['rmse_test'],
                'validation_rmse_difference_vs_384': row['rmse_val'] - baseline['rmse_val'],
            }
            pair.update({f'{key}_ratio_vs_384': row[key] / baseline[key] for key in metrics})
            pairs.append(pair)
    return rows, indexed, aggregate, pairs


def plot(output, indexed, pairs):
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
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout='constrained')
    for index, width in enumerate(WIDTHS):
        x = [position + (index - 1) * 0.14 for position in range(3)]
        group = [indexed[(width, seed)] for seed in SEEDS]
        for axis, field in zip(
            axes, ['rmse_test', 'train_seconds', 'peak_gpu_allocated_mib'], strict=True
        ):
            axis.scatter(x, [r[field] for r in group], color=COLORS[width], label=str(width), s=45)
    for axis, title, ylabel in zip(
        axes,
        ['Качество ансамбля', 'Полный отбор', 'Пиковая память обучения'],
        ['Test RMSE ↓', 'Время, с ↓', 'CUDA allocated, MiB ↓'],
        strict=True,
    ):
        axis.set(title=title, ylabel=ylabel, xlabel='Seed полного отбора')
        axis.set_xticks(range(3), SEEDS)
        axis.grid(axis='y', alpha=0.2)
    axes[0].legend(title='Ширина', frameon=False)
    axes[0].ticklabel_format(axis='y', style='plain', useOffset=False)
    fig.suptitle(f'California Housing, ReLU, N=16 — ширина 256/384/512\n{STATUS}', fontsize=13)
    fig.savefig(output / 'quality_cost.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout='constrained')
    fields = [
        'rmse_test_ratio_vs_384',
        'train_seconds_ratio_vs_384',
        'inference_batch_seconds_ratio_vs_384',
    ]
    for width in (256, 512):
        group = [r for r in pairs if r['width'] == width]
        x = [position + (-0.06 if width == 256 else 0.06) for position in range(3)]
        for axis, field in zip(axes, fields, strict=True):
            axis.scatter(
                x,
                [100 * (r[field] - 1) for r in group],
                color=COLORS[width],
                label=str(width),
                s=45,
            )
    for axis, title in zip(
        axes,
        ['Изменение test RMSE', 'Изменение времени отбора', 'Изменение задержки inference'],
        strict=True,
    ):
        axis.axhline(0, color='gray', linestyle='--', linewidth=1)
        axis.set(title=title, ylabel='Относительно ширины 384, % ↓', xlabel='Seed полного отбора')
        axis.set_xticks(range(3), SEEDS)
        axis.grid(axis='y', alpha=0.2)
    axes[0].legend(title='Ширина', frameon=False)
    fig.suptitle(f'Парные эффекты; состав и число checkpoint меняются\n{STATUS}', fontsize=13)
    fig.savefig(output / 'paired_differences.png', dpi=180)
    plt.close(fig)


def report(output, source, aggregate, pairs, indexed, historical):
    lines = [
        '# Ширина базовых MLP: предварительный разбор завершённых запусков',
        '',
        '**Colab GPU verified; local archive pending.**',
        '',
        '**Происхождение:** числа вручную перенесены агентом из видимого вывода завершённой задачи Colab '
        'в `observed_metrics.json`. Локально пересчитана агрегация этих чисел. Полный архив моделей ещё не '
        'скачан, его локальная SHA-256 и CPU replay не проверены. Ни этот отчёт, ни графики не заменяют '
        'проверку исходных артефактов; весь блок пока не закрыт.',
        '',
        'Контрольная сумма компактной записи метрик совпала с SHA-256, показанной в Colab. '
        'Это подтверждает точность переноса чисел из UI, но не локальное получение архива или replay моделей.',
        '',
        'В Colab завершены девять новых полных отборов: California Housing, ReLU, 16 кандидатов, '
        'ширины 256/384/512 и seed 10/20/30. Контроль 384 обучен заново. Видимый вывод сообщает об успешном '
        'GPU replay девяти моделей и 18 validation/test массивов, нулевом максимальном отклонении и '
        'проверке всех девяти initial hash в той же среде.',
        '',
        '| Ширина | Test RMSE, среднее ± population SD | Время отбора, среднее, с | Peak allocated, среднее, MiB | Задержка inference batch, среднее медиан, мс |',
        '|---:|---:|---:|---:|---:|',
    ]
    for row in aggregate:
        lines.append(
            f'| {row["width"]} | {row["mean_rmse_test"]:.6f} ± {row["std_test_rmse_ddof0"]:.6f} | {row["mean_train_seconds"]:.1f} | {row["mean_peak_gpu_allocated_mib"]:.1f} | {1000*row["mean_inference_batch_seconds"]:.3f} |'
        )
    lines += [
        '',
        '![Качество и стоимость](quality_cost.png)',
        '',
        '## Что видно по парным сравнениям',
        '',
        '| Ширина | Средняя Δ test RMSE | Среднее относительное изменение RMSE | Изменение времени отбора | Изменение peak allocated | Изменение inference |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for width in (256, 512):
        group = [r for r in pairs if r['width'] == width]
        changes = [
            100 * (stats.mean(r[field + '_ratio_vs_384'] for r in group) - 1)
            for field in [
                'rmse_test',
                'train_seconds',
                'peak_gpu_allocated_mib',
                'inference_batch_seconds',
            ]
        ]
        lines.append(
            f'| {width} | {stats.mean(r["test_rmse_difference_vs_384"] for r in group):+.6f} | {changes[0]:+.3f}% | {changes[1]:+.1f}% | {changes[2]:+.1f}% | {changes[3]:+.1f}% |'
        )
    lines += [
        '',
        'Проценты вычислены относительно нового контроля 384 внутри каждого seed, затем усреднены. '
        'Это не отношение средних.',
        '',
        '- **Ширина 256 даёт компромисс:** около 40% меньше времени отбора и 35% меньше peak allocated, '
        'при среднем ухудшении RMSE около 0.2%. Однако ошибка меняется неодинаково: лучше на seed 10/30, хуже на seed 20.',
        '- **Ширина 512 не даёт убедительного общего выигрыша качества:** средняя RMSE немного ниже, '
        'но затраты обучения выше примерно на 74%, а peak allocated — на 44%. На seed 20 test RMSE также хуже контроля.',
        '- **Seed 20 определяет существенную часть разброса:** у 256 test RMSE ухудшается на 1.164%, '
        'у 512 — на 0.612%. Для 512 validation при этом слегка улучшается. Поэтому улучшение validation '
        'не гарантирует улучшения test, а среднее по трём seed не устанавливает устойчивое преимущество.',
        '- В старом пилоте N=2 ширина 256 улучшала RMSE в 3/3 парах. При N=16 направление сохранилось только '
        'в 2/3 парах, а средняя разность стала положительной. **Тренд пилота не подтвердился как улучшение во всех seed.** '
        'У пилота другие seed и устройство; нельзя приписывать различие исключительно изменению N.',
        '',
        '![Парные эффекты](paired_differences.png)',
        '',
        '## Размер и состав финальных ансамблей',
        '',
        '| Ширина | Seed | Test RMSE | Checkpoint | Уникальных исходных моделей | Финальные логические / физические параметры |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for width in WIDTHS:
        for seed in SEEDS:
            row = indexed[(width, seed)]
            lines.append(
                f'| {width} | {seed} | {row["rmse_test"]:.6f} | {row["ensemble_members"]} | {row["unique_original_models"]} | {row["final_logical_parameters"]} / {row["final_physical_parameters"]} |'
            )
    lines += [
        '',
        'Несколько checkpoint могут происходить от одной исходной модели. Различия задержки отражают '
        'как ширину сетей, так и итоговый состав ансамбля. Например, на seed 20 у 512 выбрано 11 checkpoint '
        'против 6 у 384, а отношение задержек составляет 2.822. Это не измерение чистого эффекта ширины при равном числе участников.',
        '',
        '## Проверка контекста воспроизводимости',
        '',
    ]
    if historical:
        lines += [
            f'Для нового контроля 384 все три test RMSE совпали с сохранёнными ReLU-значениями '
            f'активационного блока (максимальная абсолютная разность {historical["max_abs_test_rmse_difference"]:.3g}). '
            'Это согласуется с воспроизводимостью метрик при том же протоколе и seed, но здесь сравниваются '
            'перенесённые из UI числа с локальными историческими артефактами. Это не проверка новых весов. '
            'Исторические и новые повторы не объединяются в шесть независимых наблюдений.',
            '',
        ]
    lines += [
        '## Ограничения и что ещё нужно завершить',
        '',
        '- Три парных полных отбора на одном датасете; тестовая выборка уже использовалась в проекте. '
        'Результат исследовательский, без заявления статистической эквивалентности или общей оптимальности ширины.',
        '- Общие HP-пулы, правила отбора и early stopping; размеры и начальные тензоры между ширинами различаются. '
        'Измеряется процедура с разным числом шагов, а не одинаковый вычислительный бюджет.',
        '- Inference по фиксированному протоколу — медиана 20 синхронизированных повторов прогретого batch 512 строк. '
        'Предобработка и передача batch не входят. Peak allocated/reserved измерены для обучения и относятся к PyTorch allocator, '
        'а не к полной GPU-памяти или отдельному пику inference.',
        '- Требуется локально получить архив, сверить размер/SHA-256, проверить модели на CPU, затем опубликовать '
        'архив с проверкой серверной контрольной суммы. До этого статус полного блока остаётся незавершённым.',
        '',
        f'Архив в Colab: `{source["archive"]["name"]}`; {source["archive"]["bytes"]:,} байт; '
        f'SHA-256 `{source["archive"]["sha256"]}`. Эти реквизиты также считаны из UI, а не вычислены по локальному архиву.',
        '',
        f'Fingerprint: `{source["fingerprint"]}`. [Рабочий Colab]({source["colab_url"]}).',
    ]
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--activation-summary', type=Path)
    args = parser.parse_args()
    source = json.loads(args.input.read_text())
    assert (
        source['archive']['local_transfer_verified'] is False
    ), 'This script is only for explicitly provisional UI observations'
    rows, indexed, aggregate, pairs = analyze(source)
    historical = None
    if args.activation_summary:
        old = json.loads(args.activation_summary.read_text())
        ref = {r['selection_seed']: r for r in old['rows'] if r['activation'] == 'relu'}
        historical = {
            'source': str(args.activation_summary),
            'sha256': hashlib.sha256(args.activation_summary.read_bytes()).hexdigest(),
            'max_abs_test_rmse_difference': max(
                abs(indexed[(384, s)]['rmse_test'] - ref[s]['rmse_test']) for s in SEEDS
            ),
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / 'per_selection.csv', rows)
    write_csv(args.output_dir / 'aggregate.csv', aggregate)
    write_csv(args.output_dir / 'paired_differences.csv', pairs)
    write_json(
        args.output_dir / 'analysis.json',
        {
            'status': STATUS,
            'provenance': source['provenance'],
            'observed_input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
            'local_archive_verified': False,
            'local_model_replay_performed': False,
            'aggregate': aggregate,
            'paired_differences': pairs,
            'historical_384_metric_comparison': historical,
        },
    )
    plot(args.output_dir, indexed, pairs)
    report(args.output_dir, source, aggregate, pairs, indexed, historical)
    print(args.output_dir / 'report.md')


if __name__ == '__main__':
    main()
