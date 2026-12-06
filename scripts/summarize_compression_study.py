#!/usr/bin/env python3
"""Report verified post-hoc checkpoint compression without training or tuning on test."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics

from verify_compression_study import (
    SIZES,
    SEEDS,
    fingerprint,
    load_evidence,
    read_json,
    require,
    sha256,
)

COLORS = {10: '#205b94', 20: '#138a83', 30: '#c46a28'}


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(rows, selections):
    aggregates, policy = [], []
    for size in SIZES:
        values = [rows[(seed, size)] for seed in SEEDS]
        aggregates.append(
            {
                'size_label': size,
                'n_selections': len(values),
                'mean_test_rmse': statistics.mean(r['rmse_test'] for r in values),
                'std_test_rmse_ddof0': statistics.pstdev(r['rmse_test'] for r in values),
                'mean_delta_test_rmse': statistics.mean(r['delta_test_rmse'] for r in values),
                'mean_relative_test_rmse_change': statistics.mean(
                    r['relative_test_rmse_change'] for r in values
                ),
                'max_relative_test_rmse_change': max(
                    r['relative_test_rmse_change'] for r in values
                ),
                'mean_checkpoint_count': statistics.mean(r['n_members'] for r in values),
                'mean_logical_parameter_ratio': statistics.mean(
                    r['logical_parameters']
                    / rows[(r['selection_seed'], 'full')]['logical_parameters']
                    for r in values
                ),
                'mean_physical_parameter_ratio': statistics.mean(
                    r['physical_parameters']
                    / rows[(r['selection_seed'], 'full')]['physical_parameters']
                    for r in values
                ),
                'mean_serialized_bytes_ratio': statistics.mean(
                    r['serialized_bytes'] / rows[(r['selection_seed'], 'full')]['serialized_bytes']
                    for r in values
                ),
            }
        )
    for seed in SEEDS:
        size = selections[seed]['validation_policy_size_label']
        row, full = rows[(seed, size)], rows[(seed, 'full')]
        policy.append(
            {
                'selection_seed': seed,
                'size_label': size,
                'n_members': row['n_members'],
                'validation_relative_change': row['rmse_val'] / full['rmse_val'] - 1,
                'test_rmse': row['rmse_test'],
                'test_relative_change': row['relative_test_rmse_change'],
                'logical_parameter_ratio': row['logical_parameters'] / full['logical_parameters'],
            }
        )
    return aggregates, policy


def figures(output, rows):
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
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    for seed in SEEDS:
        selected = [rows[(seed, size)] for size in SIZES]
        axes[0].plot(
            range(4),
            [r['rmse_test'] for r in selected],
            'o-',
            color=COLORS[seed],
            label=f'Seed {seed}',
        )
        axes[1].plot(
            range(4),
            [100 * r['relative_test_rmse_change'] for r in selected],
            'o-',
            color=COLORS[seed],
        )
    for axis in axes:
        axis.set_xticks(range(4), ['1', '2', '4', 'Полный'])
        axis.set_xlabel('Число выбранных checkpoint (полный: 10 / 6 / 17)')
        axis.grid(axis='y', alpha=0.2)
    axes[0].set(title='Качество после сжатия', ylabel='Test RMSE ↓')
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color='black', linewidth=0.8)
    axes[1].axhline(1, color='#888888', linestyle='--', linewidth=0.8, label='Ориентир +1%')
    axes[1].set(
        title='Изменение относительно полного ансамбля', ylabel='Относительное изменение RMSE, %'
    )
    axes[1].legend(frameon=False)
    fig.suptitle(
        'California Housing, ReLU, N=16 — сжатие выбранного ансамбля\nПодмножества выбраны по validation; три независимых родительских отбора'
    )
    fig.savefig(output / 'quality_size.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    for seed in SEEDS:
        full = rows[(seed, 'full')]
        for size in SIZES:
            row = rows[(seed, size)]
            x = row['logical_parameters'] / full['logical_parameters'] * 100
            y = row['relative_test_rmse_change'] * 100
            axes[0].scatter(x, y, color=COLORS[seed], s=40)
            axes[0].annotate(size, (x, y), xytext=(4, 4), textcoords='offset points', fontsize=8)
        selected = [rows[(seed, size)] for size in SIZES]
        axes[1].plot(
            range(4),
            [r['physical_parameters'] / full['physical_parameters'] * 100 for r in selected],
            'o-',
            color=COLORS[seed],
            label=f'Seed {seed}',
        )
    axes[0].axhline(0, color='black', linewidth=0.8)
    axes[0].set(
        title='Логические параметры и качество',
        xlabel='Логические параметры, % от полного ансамбля',
        ylabel='Изменение test RMSE, %',
    )
    axes[1].set_xticks(range(4), ['1', '2', '4', 'Полный'])
    axes[1].set(
        title='Физически выделенные параметры',
        xlabel='Число checkpoint',
        ylabel='Параметры PyTorch, % от полного ансамбля',
    )
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle(
        'Экспортированные модели: качество и размер\nЧисло параметров не является измерением скорости или пиковой GPU-памяти'
    )
    fig.savefig(output / 'parameters_quality.png', dpi=180)
    plt.close(fig)


def make_report(output, config, selections, rows, aggregates, policy, verification):
    four = next(r for r in aggregates if r['size_label'] == '4')
    lines = [
        '# Сжатие готового ReLU-ансамбля',
        '',
        'Проверены 1, 2, 4 checkpoint и полный ансамбль для трёх ранее обученных ReLU-отборов на California Housing. '
        'Новых обучений нет. Каждый родительский отбор начинался с 16 кандидатов; доступные конечные ансамбли содержат 10, 6 и 17 checkpoint.',
        '',
        f'Четыре checkpoint: среднее изменение test RMSE **{100*four["mean_relative_test_rmse_change"]:+.3f}%**, '
        f'наибольшее изменение среди трёх seed **{100*four["max_relative_test_rmse_change"]:+.3f}%**; '
        f'в среднем сохранено **{100*four["mean_logical_parameter_ratio"]:.1f}%** логических параметров родительского ансамбля.',
        '',
        '## Сравнение фиксированных размеров',
        '',
        '| Размер | Test RMSE, среднее ± population SD | Средняя Δ RMSE | Среднее относительное изменение | Логические параметры, % от full | Физические параметры, % от full | Файл модели, % от full |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in aggregates:
        lines.append(
            f'| {r["size_label"]} | {r["mean_test_rmse"]:.6f} ± {r["std_test_rmse_ddof0"]:.6f} | {r["mean_delta_test_rmse"]:+.6f} | {100*r["mean_relative_test_rmse_change"]:+.3f}% | {100*r["mean_logical_parameter_ratio"]:.1f}% | {100*r["mean_physical_parameter_ratio"]:.1f}% | {100*r["mean_serialized_bytes_ratio"]:.1f}% |'
        )
    lines += [
        '',
        'Проценты параметров/размера и относительные изменения RMSE сначала рассчитаны внутри seed, затем усреднены. '
        'Полный ансамбль имеет разное число участников в разных seed; это категориальный baseline.',
        '',
        '![Качество и размер ансамбля](quality_size.png)',
        '',
        '## Все двенадцать условий',
        '',
        '| Seed | Размер | Checkpoint | Уникальные исходные модели | Val RMSE | Test RMSE | Δ test RMSE | Логические параметры | Физические параметры | Файл, MiB |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for seed in SEEDS:
        for size in SIZES:
            r = rows[(seed, size)]
            lines.append(
                f'| {seed} | {size} | {r["n_members"]} | {len(set(r["original_model_ids"]))} | {r["rmse_val"]:.6f} | {r["rmse_test"]:.6f} | {r["delta_test_rmse"]:+.6f} | {r["logical_parameters"]} | {r["physical_parameters"]} | {r["serialized_bytes"]/2**20:.3f} |'
            )
    lines += [
        '',
        '![Параметры и качество](parameters_quality.png)',
        '',
        '## Решение о размере только по validation',
        '',
        'До расчёта test-результатов зафиксировано правило: выбрать минимальный размер из 1/2/4/full, '
        'чья validation RMSE не выше 1.01 × validation RMSE полного ансамбля; иначе оставить полный. '
        'Порог 1% — описательный практический ориентир, не тест статистической неуступчивости. '
        'Он не гарантирует такую же границу на test.',
        '',
        '| Seed | Выбранный размер | Checkpoint | Изменение val RMSE | Test RMSE | Изменение test RMSE | Логические параметры, % от full |',
        '|---:|---|---:|---:|---:|---:|---:|',
    ]
    for r in policy:
        lines.append(
            f'| {r["selection_seed"]} | {r["size_label"]} | {r["n_members"]} | {100*r["validation_relative_change"]:+.3f}% | {r["test_rmse"]:.6f} | {100*r["test_relative_change"]:+.3f}% | {100*r["logical_parameter_ratio"]:.1f}% |'
        )
    lines += [
        '',
        '## Метод и пределы вывода',
        '',
        '- Исходный пул этого опыта — только checkpoint уже выбранного родительского ансамбля. K=1 означает лучшего по validation участника этого пула, а не лучшую из всех 16 исходных моделей.',
        '- Последовательно выбирается checkpoint, минимизирующий validation MSE равновесного среднего. Повторов нет; при точной ничьей выбирается меньший исходный индекс столбца. Для размеров 1, 2 и 4 используются вложенные префиксы единственного пути.',
        '- Размеры точные: второй и последующие участники добавляются даже при ухудшении validation. Это отличается от ранней остановки исходного online greedy алгоритма. Полный baseline включает все исходные выбранные checkpoint.',
        '- Метрики сравнения рассчитаны из float64 среднего сохранённых предсказаний участников — одинаково для каждого размера. Float32 replay реально экспортированного predictor проверен отдельно. Незначительное отличие полного baseline от старой таблицы возможно из-за порядка округления.',
        '- Предобработка, веса и данные не переобучались. Сохранены реальные уменьшенные predictors; subsets переупакованы с минимальными необходимыми границами форм. Full predictor сохранён побайтно как у родителя.',
        '- Логические параметры исключают padding; физические параметры считают все элементы PyTorch parameters. Размер файла включает формат сериализации и метаданные. Ни один из этих показателей не является измерением пиковой памяти или скорости inference.',
        '- Это сжатие после завершённого отбора; затраты исходного обучения не сокращаются. Опыт не проверяет уменьшение начального пула, online-ограничение размера ансамбля или greedy против всех исторических кандидатов.',
        '- Validation использовалась и исходным отбором, и этим сжатием; test исторически уже просматривался. Это exploratory-анализ трёх родительских отборов, а не новая независимая тестовая выборка или доказательство общей эквивалентности.',
        '',
        '## Проверка и воспроизводимость',
        '',
        f'- Fingerprint: `{fingerprint(config)}`.',
        f'- Родительский fingerprint: `{config["parent_fingerprint"]}`.',
        f'- Родительский архив SHA-256: `{config["parent_archive_sha256"]}`.',
        f'- Независимая проверка: **{verification["status"]}**, {verification["completed_conditions"]} условий, '
        f'{verification["split_prediction_arrays_checked"]} validation/test массивов; проверены веса каждого экспортированного checkpoint.',
        f'- Максимальное отклонение CPU replay от float64 среднего родительских предсказаний: '
        f'`{max(r["replay_max_abs_difference"] for r in verification["predictions"]):.9g}`, допуск `1e-5`.',
        '- Независимый verifier заново рассчитывает greedy-путь и validation-policy отдельным циклом, сверяет SHA-256, канонические labels, метрики, размеры и реальные веса относительно полного родителя.',
        '- `per_condition.csv`, `aggregate.csv`, `validation_policy.csv`, `analysis.json` и `evidence/` содержат точные данные и проверку. Новых обучений: **0**.',
        '',
    ]
    (output / 'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.run_dir.resolve(), args.output_dir.resolve()
    require(not output.is_relative_to(root), 'Report must be outside experiment directory')
    config, selections, rows, _ = load_evidence(root)
    verification = read_json(root / 'verification-cpu.json')
    require(
        verification['status'] == 'passed'
        and verification['fingerprint'] == fingerprint(config)
        and verification['completed_conditions'] == 12
        and verification['split_prediction_arrays_checked'] == 24,
        'Independent verification has not completed successfully',
    )
    aggregates, policy = analyze(rows, selections)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(
        output / 'per_condition.csv',
        [
            {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
            for row in rows.values()
        ],
    )
    write_csv(output / 'aggregate.csv', aggregates)
    write_csv(output / 'validation_policy.csv', policy)
    (output / 'analysis.json').write_text(
        json.dumps(
            {
                'config': config,
                'per_condition': list(rows.values()),
                'aggregate': aggregates,
                'validation_policy': policy,
                'verification': verification,
                'statistical_noninferiority_established': False,
                'measured_inference_speedup': None,
            },
            indent=2,
            allow_nan=False,
        )
        + '\n'
    )
    evidence = output / 'evidence'
    evidence.mkdir(exist_ok=True)
    names = [
        'config.json',
        'summary.json',
        'selection.json',
        'complete.json',
        'verification-cpu.json',
    ]
    for name in names:
        shutil.copy2(root / name, evidence / name)
    (evidence / 'SHA256SUMS').write_text(
        ''.join(f'{sha256(evidence/name)}  {name}\n' for name in names)
    )
    figures(output, rows)
    make_report(output, config, selections, rows, aggregates, policy, verification)
    print(f'Compression report: {output / "report.md"}')


if __name__ == '__main__':
    main()
