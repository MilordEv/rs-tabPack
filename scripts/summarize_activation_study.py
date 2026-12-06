#!/usr/bin/env python3
"""Build a descriptive activation report from complete, independently verified artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics

import numpy as np

from verify_activation_study import (
    ACTIVATIONS,
    diversity,
    load_config_and_markers,
    read_json,
    require,
    sha256,
)

LABELS = {'relu': 'ReLU', 'gelu': 'GELU', 'silu': 'SiLU'}
COLORS = {'relu': '#205b94', 'gelu': '#138a83', 'silu': '#c46a28'}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def safe_mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def fmt(value, places=6):
    return 'не определено' if value is None else f'{value:.{places}f}'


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
    require(paths, 'Run independent verification before reporting')
    verifications = []
    for path in paths:
        content = read_json(path)
        require(
            content['status'] == 'passed' and content['fingerprint'] == fp,
            f'Unsuccessful or foreign verification: {path.name}',
        )
        require(content.get('completed_runs') == len(rows), f'Incomplete verification: {path.name}')
        require(
            content.get('split_prediction_arrays_checked') == 2 * len(rows),
            f'Incomplete split verification: {path.name}',
        )
        verifications.append(
            {
                'file': path.name,
                'sha256': sha256(path),
                'device': content['device'],
                'verified_at_utc': content['verified_at_utc'],
                'max_replay_difference': max(
                    p['replay_max_abs_difference'] for p in content['predictions']
                ),
                'max_member_replay_difference': max(
                    p['member_replay_max_abs_difference'] for p in content['predictions']
                ),
            }
        )
    return config, fp, rows, verifications, markers


def analyze(config, rows):
    aggregate, effects = [], []
    for activation in ACTIVATIONS:
        selected = [rows[(activation, seed)] for seed in config['selection_seeds']]
        scores = [row['rmse_test'] for row in selected]
        aggregate.append(
            {
                'activation': activation,
                'n_selections': len(selected),
                'mean_test_rmse': statistics.mean(scores),
                'std_test_rmse_ddof0': statistics.pstdev(scores),
                'mean_train_seconds': statistics.mean(row['train_seconds'] for row in selected),
                'total_train_seconds': sum(row['train_seconds'] for row in selected),
                'mean_peak_gpu_allocated_mib': safe_mean(
                    row['peak_gpu_allocated_mib'] for row in selected
                ),
                'max_peak_gpu_allocated_mib': max(
                    (
                        row['peak_gpu_allocated_mib']
                        for row in selected
                        if row['peak_gpu_allocated_mib'] is not None
                    ),
                    default=None,
                ),
                'mean_ensemble_members': statistics.mean(
                    row['ensemble_members'] for row in selected
                ),
                'mean_final_parameter_count': statistics.mean(
                    row['final_parameter_count'] for row in selected
                ),
                'mean_selected_individual_test_rmse': statistics.mean(
                    row['test_mean_individual_rmse'] for row in selected
                ),
                'mean_test_ensemble_gain': statistics.mean(
                    row['test_ensemble_gain_vs_mean_individual_rmse'] for row in selected
                ),
                'mean_test_residual_correlation': safe_mean(
                    row['test_mean_pairwise_residual_correlation'] for row in selected
                ),
                'mean_test_disagreement_std': statistics.mean(
                    row['test_mean_prediction_disagreement_std'] for row in selected
                ),
            }
        )
        if activation != 'relu':
            for seed in config['selection_seeds']:
                candidate, baseline = rows[(activation, seed)], rows[('relu', seed)]
                effects.append(
                    {
                        'activation': activation,
                        'selection_seed': seed,
                        'test_rmse_difference_vs_relu': candidate['rmse_test']
                        - baseline['rmse_test'],
                        'validation_rmse_difference_vs_relu': candidate['rmse_val']
                        - baseline['rmse_val'],
                        'train_time_ratio_vs_relu': candidate['train_seconds']
                        / baseline['train_seconds'],
                        'ensemble_members_difference_vs_relu': candidate['ensemble_members']
                        - baseline['ensemble_members'],
                    }
                )
    return aggregate, effects


def figures(output, config, rows):
    # Colab exports an inline backend unavailable in the isolated reporting venv.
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
    positions = np.arange(len(seeds))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), layout='constrained')
    for index, activation in enumerate(ACTIVATIONS):
        selected = [rows[(activation, seed)] for seed in seeds]
        offset = (index - 1) * 0.14
        x = positions + offset
        axes[0].scatter(
            x,
            [r['rmse_test'] for r in selected],
            color=COLORS[activation],
            label=LABELS[activation],
            s=40,
        )
        axes[1].scatter(x, [r['train_seconds'] for r in selected], color=COLORS[activation], s=40)
        memory = [r['peak_gpu_allocated_mib'] for r in selected]
        if all(value is not None for value in memory):
            axes[2].scatter(x, memory, color=COLORS[activation], s=40)
    for axis in axes:
        axis.set_xticks(positions, seeds)
        axis.set_xlabel('Seed полного отбора')
        axis.grid(axis='y', alpha=0.2)
    axes[0].set(title='Качество итогового ансамбля', ylabel='Test RMSE ↓')
    axes[0].ticklabel_format(axis='y', style='plain', useOffset=False)
    axes[0].legend(frameon=False)
    axes[1].set(title='Время полного отбора', ylabel='Секунды ↓')
    axes[2].set(title='Пиковая память отбора', ylabel='CUDA allocated, MiB ↓')
    if all(row['peak_gpu_allocated_mib'] is None for row in rows.values()):
        axes[2].text(0.5, 0.5, 'GPU-память не измерялась', ha='center', transform=axes[2].transAxes)
    scope = (
        'SMOKE — не исследовательский результат'
        if config['quick']
        else 'California Housing — независимые полные отборы'
    )
    fig.suptitle(
        f'{scope}\nN={config["n_models"]}, ширина {config["width"]}; одинаковые HP и начальные параметры внутри seed'
    )
    fig.savefig(output / 'quality_cost.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), layout='constrained')
    for activation in ACTIVATIONS:
        selected = [rows[(activation, seed)] for seed in seeds]
        for row in selected:
            color = COLORS[activation]
            axes[0].scatter(row['test_mean_individual_rmse'], row['rmse_test'], color=color, s=40)
            if row['test_mean_pairwise_residual_correlation'] is not None:
                axes[1].scatter(
                    row['test_mean_pairwise_residual_correlation'],
                    row['test_ensemble_gain_vs_mean_individual_rmse'],
                    color=color,
                    s=40,
                )
            axes[2].scatter(
                row['ensemble_members'],
                row['test_mean_prediction_disagreement_std'],
                color=color,
                s=40,
            )
        axes[0].scatter([], [], color=COLORS[activation], label=LABELS[activation])
    axes[0].set(
        title='Качество участников и ансамбля',
        xlabel='Средняя RMSE выбранных checkpoint',
        ylabel='RMSE ансамбля',
    )
    axes[0].legend(frameon=False)
    axes[1].set(
        title='Корреляция ошибок и выигрыш',
        xlabel='Средняя парная корреляция остатков',
        ylabel='Средняя RMSE участников − RMSE ансамбля',
        xlim=(-1.05, 1.05),
    )
    axes[2].set(
        title='Размер и различие предсказаний',
        xlabel='Выбранных checkpoint',
        ylabel='Среднее SD предсказаний по объектам',
    )
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle(
        (
            'SMOKE — техническая диагностика'
            if config['quick']
            else 'Диагностика выбранных checkpoint на test'
        )
        + '\nОписательные связи; размер и состав ансамбля различаются, причинность не установлена'
    )
    fig.savefig(output / 'diversity.png', dpi=180)
    plt.close(fig)


def report(output, run, config, fp, rows, aggregates, effects, verifications):
    lines = ['# Активации базовых MLP: ReLU, GELU и SiLU', '']
    if config['quick']:
        lines += [
            '**SMOKE: сокращённые данные и эпохи. Этот отчёт проверяет процедуру и не является результатом исследования.**',
            '',
        ]
    lines += [
        f'California Housing; {config["n_models"]} начальных кандидатов; ширина {config["width"]}; seed полных отборов {config["selection_seeds"]}. '
        'Каждый запуск заново обучает кандидатов и выбирает ансамбль на validation. Дополнительных переобучений выбранных конфигураций нет.',
        '',
        '## Результат',
        '',
        '| Активация | Test RMSE, среднее ± population SD | Время отбора, среднее / сумма, с | Средняя / максимальная peak allocated, MiB | Среднее число checkpoint |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in aggregates:
        lines.append(
            f'| {LABELS[row["activation"]]} | {row["mean_test_rmse"]:.6f} ± {row["std_test_rmse_ddof0"]:.6f} | {row["mean_train_seconds"]:.1f} / {row["total_train_seconds"]:.1f} | {fmt(row["mean_peak_gpu_allocated_mib"], 1)} / {fmt(row["max_peak_gpu_allocated_mib"], 1)} | {row["mean_ensemble_members"]:.2f} |'
        )
    lines += [
        '',
        '![Качество и стоимость](quality_cost.png)',
        '',
        '## Разности относительно ReLU внутри каждого seed',
        '',
        'Отрицательная разность RMSE означает меньшую ошибку, отношение времени меньше единицы — более короткий отбор.',
        '',
        '| Активация | Seed | Δ test RMSE | Δ validation RMSE | Время / ReLU | Δ числа checkpoint |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in effects:
        lines.append(
            f'| {LABELS[row["activation"]]} | {row["selection_seed"]} | {row["test_rmse_difference_vs_relu"]:+.6f} | {row["validation_rmse_difference_vs_relu"]:+.6f} | {row["train_time_ratio_vs_relu"]:.3f} | {row["ensemble_members_difference_vs_relu"]:+d} |'
        )
    lines += ['']
    for activation in ('gelu', 'silu'):
        selected = [row for row in effects if row['activation'] == activation]
        gap = statistics.mean(row['test_rmse_difference_vs_relu'] for row in selected)
        improvements = sum(row['test_rmse_difference_vs_relu'] < 0 for row in selected)
        lines.append(
            f'- {LABELS[activation]}: средняя разность test RMSE к ReLU **{gap:+.6f}**; меньшая ошибка в **{improvements}/{len(selected)}** полных отборах.'
        )
    lines += [
        '',
        '**Три полных отбора дают описательное свидетельство, а не доказательство превосходства или эквивалентности.** '
        'По этим test-значениям не менялись протокол, гиперпараметры или остановка запусков. Исторически test уже просматривался в проекте.',
        '',
        '## Качество отдельных выбранных checkpoint и разнообразие',
        '',
        '| Активация | Средняя RMSE участников | Выигрыш ансамбля | Средняя корреляция остатков | Среднее SD предсказаний | Средние финальные параметры |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in aggregates:
        lines.append(
            f'| {LABELS[row["activation"]]} | {row["mean_selected_individual_test_rmse"]:.6f} | {row["mean_test_ensemble_gain"]:.6f} | {fmt(row["mean_test_residual_correlation"], 4)} | {row["mean_test_disagreement_std"]:.6f} | {row["mean_final_parameter_count"]:.0f} |'
        )
    lines += [
        '',
        '![Разнообразие выбранных checkpoint](diversity.png)',
        '',
        'Диагностика относится к выбранным checkpoint; несколько могут происходить от одной исходной модели. Это не оценка всех начальных кандидатов. '
        'Для каждого отбора считаются:',
        '',
        '- Среднее индивидуальных RMSE выбранных checkpoint.',
        '- Выигрыш: среднее индивидуальных RMSE минус RMSE равновесного ансамбля. Неотрицательный выигрыш ожидается математически для усреднения; сам по себе он не доказывает особый эффект активации.',
        '- Средняя Pearson-корреляция между остатками «предсказание − ответ» для всех пар checkpoint. Пары с постоянными остатками исключаются; их число и число допустимых пар сохранены. При отсутствии допустимых пар — `null`.',
        '- Различие предсказаний: сначала population SD между checkpoint для каждого объекта, затем среднее по объектам. Для единственного checkpoint это 0.',
        '',
        'Средние в таблице сначала вычислены внутри каждого полного отбора, затем между отборами. Корреляция усредняется только там, где определена. '
        'Состав, размер и качество участников меняются одновременно: связи разнообразия с качеством здесь описательные и не устанавливают причинный механизм.',
        '',
        '## Честность сравнения и пределы вывода',
        '',
        '- Общие train/validation/test splits и предобработка, обученная только по train. HP-пул и исходные параметры совпадают между активациями внутри seed; проверены записи их контрольных сумм.',
        '- Разные seed меняют и HP-пул, и случайность обучения. Их разброс включает оба источника. Это полные отборы, а не условные переобучения одного ансамбля.',
        '- После разного pruning порядок случайных операций может расходиться; совпадение начальных параметров не означает совпадения всех последующих батчей и dropout-масок.',
        '- Порядок активаций циклически сбалансирован между seed. По одному измерению каждого сочетания; временной дрейф GPU и различия сходимости остаются.',
        '- Измеряется полная процедура с early stopping, а не скорость одинакового числа шагов. Время включает передачу train/validation, обучение, materialization predictor и progress logging; не включает предобработку и последующее сохранение артефактов.',
        '- CUDA allocated/reserved — показатели аллокатора PyTorch, не полная память GPU. Финальные размеры ансамблей различаются; одинаковое исходное число параметров не гарантирует одинаковые время и память.',
        '- Используется один общий поисковый диапазон гиперпараметров. Проверяется замена активации в этом диапазоне, а не оптимально настроенная версия каждой активации.',
        '- Это расширение на California с нашей реализацией. Результат не распространяется автоматически на Higgs, другой масштаб или авторскую реализацию.',
        '',
        '## Происхождение и проверка',
        '',
        f'- Run: `{run}`.',
        f'- Fingerprint: `{fp}`.',
        f'- Полных запусков: {len(rows)}; сохранены модели, предобработка, источники и предсказания validation/test, включая выбранные checkpoint.',
        '- Проверка заново загружает сохранённые модели, получает ensemble/member predictions и сверяет их с исходными массивами и каноническими labels.',
        '- `per_selection.csv`, `aggregate.csv`, `paired_differences.csv`, `analysis.json` и `evidence/` содержат числовые данные и происхождение.',
    ]
    for item in verifications:
        lines.append(
            f'- `{item["file"]}` ({item["device"]}): максимум разности replay ensemble {item["max_replay_difference"]:.3g}, checkpoint {item["max_member_replay_difference"]:.3g}; SHA-256 `{item["sha256"]}`.'
        )
    lines += ['', f'- SHA-256 исходной сводки: `{sha256(run / "summary.json")}`.', '']
    (output / 'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run_dir.resolve(), args.output_dir.resolve()
    require(
        not output.is_relative_to(run), 'Report output must be outside the experiment directory'
    )
    config, fp, rows, verifications, markers = load_evidence(run)
    enriched = {}
    for key, row in rows.items():
        result = dict(row)
        with np.load(
            run / key[0] / f'seed-{key[1]}' / 'predictions.npz', allow_pickle=False
        ) as saved:
            for split in ('val', 'test'):
                stats = diversity(
                    saved[f'y_true_{split}'],
                    saved[f'y_pred_{split}'],
                    saved[f'member_pred_{split}'],
                )
                for field, value in stats.items():
                    if field != 'individual_rmse':
                        result[f'{split}_{field}'] = value
        enriched[key] = result
    aggregates, effects = analyze(config, enriched)
    output.mkdir(parents=True, exist_ok=True)
    # JSON retains lists; CSV only includes scalar columns for straightforward reuse.
    scalar_rows = [
        {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
        for row in enriched.values()
    ]
    write_csv(output / 'per_selection.csv', scalar_rows)
    write_csv(output / 'aggregate.csv', aggregates)
    write_csv(output / 'paired_differences.csv', effects)
    write_json(
        output / 'analysis.json',
        {
            'fingerprint': fp,
            'quick': config['quick'],
            'config': config,
            'per_selection': list(enriched.values()),
            'aggregate': aggregates,
            'paired_differences_vs_relu': effects,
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
            f'{sha256(path)}  {path.name}\n'
            for path in sorted(evidence.iterdir())
            if path.is_file() and path.name != 'SHA256SUMS'
        )
    )
    figures(output, config, enriched)
    report(output, run, config, fp, enriched, aggregates, effects, verifications)
    print(f'Activation report: {output / "report.md"}')


if __name__ == '__main__':
    main()
