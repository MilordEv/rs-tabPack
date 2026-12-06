#!/usr/bin/env python3
"""Build a local report and figure from a completed, verified comparison. No training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

METHODS = ('upstream', 'own_relu')
LABELS = {'upstream': 'Авторская', 'own_relu': 'Наша'}
COLORS = {'upstream': '#205b94', 'own_relu': '#138a83'}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_run(run: Path) -> tuple[dict, dict, dict, dict, Path]:
    """Reject partial runs and changed artifacts before generating any output."""
    summary = read_json(run / 'summary.json')
    if summary.get('status') != 'complete':
        raise ValueError('Comparison is incomplete; no result report will be generated')
    config = summary['config']
    if config != read_json(run / 'config.json'):
        raise ValueError('Summary and saved configuration disagree')
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    verification_path = next(
        (
            run / name
            for name in ('verification-gpu.json', 'verification.json')
            if (run / name).is_file()
        ),
        None,
    )
    if verification_path is None:
        raise ValueError('A successful verification-gpu.json or verification.json is required')
    verification = read_json(verification_path)
    if verification.get('status') != 'passed':
        raise ValueError(f'Verification did not pass: {verification_path.name}')
    if verification.get('fingerprint') != fingerprint:
        raise ValueError('Verification belongs to a different configuration')
    if verification.get('quick') != config['quick']:
        raise ValueError('Verification and run disagree on smoke/full scope')
    if set(config['expected_methods']) != set(METHODS):
        raise ValueError('This report supports only the two-method reproduction suite')
    methods = {item['method']: item for item in summary['methods']}
    if set(methods) != set(METHODS) or len(summary['methods']) != 2:
        raise ValueError('Exactly one complete summary per implementation is required')

    markers = [run / 'inputs-complete.json', run / 'experiment-complete.json']
    for method in METHODS:
        markers.append(run / method / 'main-complete.json')
        markers.extend(run / method / f'seed-{seed}-complete.json' for seed in config['seeds'])
    for marker_path in markers:
        marker = read_json(marker_path)
        if marker['fingerprint'] != fingerprint:
            raise ValueError(f'Foreign completion marker: {marker_path}')
        for filename, expected in marker['files'].items():
            path = (marker_path.parent / filename).resolve()
            if not path.is_relative_to(run) or sha256(path) != expected:
                raise ValueError(f'Changed or invalid artifact: {path}')

    rows = {
        method: [read_json(run / method / f'seed-{seed}.json') for seed in config['seeds']]
        for method in METHODS
    }
    for method, records in rows.items():
        if any(
            row['method'] != method or row['seed'] != seed
            for seed, row in zip(config['seeds'], records, strict=True)
        ):
            raise ValueError(f'Method or seed identity mismatch: {method}')
        scores = [row['test_rmse'] for row in records]
        if not scores or not all(math.isfinite(value) for value in scores):
            raise ValueError('Finite per-seed RMSE values are required')
        if not math.isclose(
            statistics.mean(scores), methods[method]['mean_rmse'], abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError(f'Mean RMSE does not match saved rows: {method}')
        if not math.isclose(
            statistics.pstdev(scores), methods[method]['std_rmse'], abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError(f'RMSE SD does not match saved rows: {method}')
    expected = len(METHODS) * len(config['seeds'])
    if verification.get('prediction_files_checked') != expected:
        raise ValueError('Verification does not cover all prediction files')
    return summary, methods, rows, verification, verification_path


def make_figure(output: Path, config: dict, methods: dict, rows: dict) -> None:
    try:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            'Install matplotlib in the reporting environment; training dependencies are unchanged'
        ) from error

    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10,
            'axes.spines.top': False,
            'axes.spines.right': False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), layout='constrained')
    seeds = config['seeds']
    for index, method in enumerate(METHODS):
        offset = -0.07 if index == 0 else 0.07
        axes[0].scatter(
            [seed + offset for seed in seeds],
            [row['test_rmse'] for row in rows[method]],
            s=45,
            color=COLORS[method],
            label=LABELS[method],
        )
    axes[0].set(
        title='Качество: отдельные повторные обучения',
        xlabel='Номинальный seed',
        ylabel='Test RMSE ↓',
        xticks=seeds,
    )
    axes[0].legend(frameon=False)
    axes[0].ticklabel_format(axis='y', style='plain', useOffset=False)

    labels = [LABELS[method] for method in METHODS]
    main = [methods[method]['main_train_seconds'] for method in METHODS]
    retraining = [methods[method]['evaluation_train_seconds'] for method in METHODS]
    axes[1].bar(labels, main, color='#205b94', label='Основной отбор')
    axes[1].bar(labels, retraining, bottom=main, color='#7bb9ca', label='Сумма повторных обучений')
    for index, (a, b) in enumerate(zip(main, retraining, strict=True)):
        axes[1].annotate(
            f'{a + b:.1f}', (index, a + b), xytext=(0, 3), textcoords='offset points', ha='center'
        )
    axes[1].set(title='Полное измеренное время', ylabel='Секунды ↓')
    axes[1].margins(y=0.20)
    axes[1].legend(frameon=False, fontsize=8)

    memory = [methods[method]['main_peak_gpu_allocated_mib'] for method in METHODS]
    if all(value is not None for value in memory):
        axes[2].bar(labels, memory, color=[COLORS[method] for method in METHODS])
        for index, value in enumerate(memory):
            axes[2].annotate(
                f'{value:.1f}',
                (index, value),
                xytext=(0, 3),
                textcoords='offset points',
                ha='center',
            )
        axes[2].margins(y=0.20)
    else:
        axes[2].text(
            0.5,
            0.5,
            'GPU-память не измерялась',
            ha='center',
            va='center',
            transform=axes[2].transAxes,
        )
        axes[2].set_xticks([])
        axes[2].set_yticks([])
    axes[2].set(title='Память основного отбора', ylabel='Пиковая allocated память, MiB ↓')
    for axis in axes:
        axis.grid(axis='y', alpha=0.2)
        axis.set_axisbelow(True)
    scope = (
        'SMOKE — техническая проверка, не исследовательский результат'
        if config['quick']
        else 'California Housing — одна исходная селекция на реализацию'
    )
    fig.suptitle(
        f'{scope}\nN={config["n_models"]}; {len(seeds)} повторных обучения; одинаковые номера seed не означают одинаковые веса',
        fontsize=11,
    )
    fig.savefig(output / 'comparison.png', dpi=180)
    plt.close(fig)


def fmt(value: float | None, digits: int = 2) -> str:
    return 'не измерено' if value is None else f'{value:.{digits}f}'


def build_report(
    output: Path,
    run: Path,
    summary: dict,
    methods: dict,
    rows: dict,
    verification: dict,
    verification_path: Path,
) -> None:
    config = summary['config']
    ours, author = methods['own_relu'], methods['upstream']
    quality_gap = ours['mean_rmse'] - author['mean_rmse']
    time_ratio = ours['total_train_seconds'] / author['total_train_seconds']
    quality_limit, speed_limit = config['quality_margin'], config['speed_ratio_limit']
    point_pass = quality_gap <= quality_limit and time_ratio <= speed_limit
    environment = config['environment']
    lines = ['# Сравнение реализаций TabPack — локально сформированный отчёт', '']
    if config['quick']:
        lines += [
            '**SMOKE: это техническая проверка на сокращённых данных и эпохах. Числа ниже не являются исследовательским результатом и не подтверждают качество или скорость полной модели.**',
            '',
        ]
    else:
        lines += [
            'Сравнение завершённого запуска на полном California Housing. Выводы относятся к этой конфигурации, одному отбору на реализацию и условным повторным обучениям.',
            '',
        ]
    lines += [
        f'Исходный каталог: `{run}`. Проверка: `{verification_path.name}`, статус `{verification["status"]}`.',
        f'Оборудование: {environment.get("gpu") or environment["device"]}; PyTorch {environment["torch"]}. '
        f'Начальных кандидатов: {config["n_models"]}; seed повторных обучений: {config["seeds"]}.',
        '',
        '## Качество и стоимость',
        '',
        '| Реализация | RMSE, среднее ± population SD | Основной отбор, с | Повторные обучения, с | Всего, с | Main peak allocated, MiB |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for method in METHODS:
        m = methods[method]
        lines.append(
            f'| {LABELS[method]} | {m["mean_rmse"]:.6f} ± {m["std_rmse"]:.6f} | {m["main_train_seconds"]:.2f} | {m["evaluation_train_seconds"]:.2f} | {m["total_train_seconds"]:.2f} | {fmt(m["main_peak_gpu_allocated_mib"])} |'
        )
    lines += [
        '',
        f'Разность средней RMSE «наша − авторская»: **{quality_gap:+.6f}**; отрицательное значение означает меньшую ошибку нашей реализации. '
        f'Отношение полного времени «наша / авторская»: **{time_ratio:.3f}**.',
        '',
        f'Предустановленные операционные границы: разность RMSE ≤ {quality_limit:g} и отношение времени ≤ {speed_limit:g}. '
        f'Обе точечные проверки {"выполнены" if point_pass else "не выполнены одновременно"}. '
        '**Это не статистическое доказательство эквивалентности или неухудшения.**',
        '',
        '![Качество, время и память](comparison.png)',
        '',
        '## Предсказание и размер ансамблей',
        '',
        '| Реализация | Участников после main | Участников после повторных обучений, по seed | Медиана batch latency, мс |',
        '|---|---:|---|---:|',
    ]
    for method in METHODS:
        m = methods[method]
        lines.append(
            f'| {LABELS[method]} | {m["main_ensemble_members"]} | {m["evaluation_ensemble_members"]} | {m["median_inference_batch_seconds"] * 1000:.3f} |'
        )
    lines += [
        '',
        'Число участников — число выбранных checkpoint; несколько могут принадлежать одной исходной модели. '
        'Разные размеры итоговых ансамблей влияют на задержку предсказания.',
        '',
        '| Реализация | Seed | Test RMSE | Участников | Batch, строк | Median latency, мс | Строк/с |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for method in METHODS:
        for row in rows[method]:
            lines.append(
                f'| {LABELS[method]} | {row["seed"]} | {row["test_rmse"]:.6f} | {row["ensemble_members"]} | {row["inference_batch_size"]} | {row["inference_batch_seconds"] * 1000:.3f} | {row["inference_rows_per_second"]:.0f} |'
            )
    lines += [
        '',
        '## Интерпретация и ограничения',
        '',
        '- По одной основной селекции для каждой реализации. SD отражает повторное обучение выбранных конфигураций, а не неопределённость всей процедуры отбора.',
        '- Одинаковые номера seed не обеспечивают одинаковые начальные веса, dropout и перестановки батчей. Сопоставление по номерам описательное; это не эксперимент с парными начальными весами.',
        '- Обе реализации используют общий исходный пул гиперпараметров, но выбирают собственные ансамбли. Не проводился подбор по тестовой метрике.',
        '- Порядок фиксирован: авторская реализация, затем наша. Время не получено рандомизированным или контрбалансированным benchmark; нагрузка и частоты GPU могут влиять на результат.',
        '- Время включает передачу train/validation на устройство, обучение и создание выбранного predictor; включает запись и flush логов прогресса, исключает предобработку и сериализацию результатов/моделей после обучения. Память — peak PyTorch allocator, не полная память процесса.',
        '- Inference latency измерена после прогрева на сохранённых итоговых ансамблях; их размер и число параметров могут различаться.',
        '- Малое число условных повторов, известные особенности инициализации, точных ничьих и BF16 не позволяют объявить реализации эквивалентными. Здесь не воспроизводится полный benchmark статьи.',
        '',
        '## Происхождение и проверка',
        '',
        f'- Fingerprint: `{verification["fingerprint"]}`.',
        f'- Проверено файлов предсказаний: {verification["prediction_files_checked"]}; source files: {verification.get("source_files_checked", "не указано")}.',
        f'- SHA-256 `summary.json`: `{sha256(run / "summary.json")}`.',
        f'- SHA-256 `{verification_path.name}`: `{sha256(verification_path)}`.',
        '- Генерация отчёта повторно проверяет completion-манифесты и сводные RMSE. Обучение и исходные артефакты не изменяются.',
        '',
    ]
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run_dir.resolve(), args.output_dir.resolve()
    if output == run:
        parser.error('--output-dir must differ from --run-dir to preserve the original report')
    summary, methods, rows, verification, verification_path = load_verified_run(run)
    output.mkdir(parents=True, exist_ok=True)
    make_figure(output, summary['config'], methods, rows)
    build_report(output, run, summary, methods, rows, verification, verification_path)
    print(f'Local report: {output / "report.md"}')
    print(f'Figure: {output / "comparison.png"}')


if __name__ == '__main__':
    main()
