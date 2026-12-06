#!/usr/bin/env python3
"""Rebuild a provisional report using only the recorded visible Colab JSON."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(values):
    return {'mean': statistics.mean(values), 'population_sd': statistics.pstdev(values), 'n': len(values)}


def main():
    source = ROOT / 'ui_observations.json'
    data = json.loads(source.read_text())
    rows = {(r['selection_seed'], r['phase'], r['execution']): r for r in data['rows']}
    modes = ('packed', 'sequential')
    seeds = data['protocol']['selection_seeds']
    pairs = []
    for seed in seeds:
        p, s = [rows[(seed, 'selection', mode)] for mode in modes]
        pairs.append(dict(seed=seed, gap=s['rmse_test'] - p['rmse_test'],
                          gap_percent=100 * (s['rmse_test'] / p['rmse_test'] - 1),
                          lifecycle_seq_over_packed=s['train_seconds'] / p['train_seconds'],
                          updates_seq_over_packed=s['model_updates'] / p['model_updates']))
    means = {mode: summary([rows[(seed, 'selection', mode)]['rmse_test'] for seed in seeds]) for mode in modes}
    gaps = summary([pair['gap'] for pair in pairs])
    mean_gap_percent = 100 * (means['sequential']['mean'] / means['packed']['mean'] - 1)
    bp, bs = [rows[(10, 'benchmark', mode)] for mode in modes]
    bench = dict(lifecycle_seq_over_packed=bs['train_seconds'] / bp['train_seconds'],
                 training_seq_over_packed=bs['training_only_seconds'] / bp['training_only_seconds'],
                 allocated_reduction_percent=100 * (1 - bs['peak_gpu_allocated_mib'] / bp['peak_gpu_allocated_mib']),
                 reserved_reduction_percent=100 * (1 - bs['peak_gpu_reserved_mib'] / bp['peak_gpu_reserved_mib']))
    analysis = dict(evidence_type=data['evidence_type'], local_raw_replay=False,
                    source_sha256=digest(source), report_generator_sha256=digest(Path(__file__)),
                    archive=data['archive'], archived_config_fingerprint=data['verification']['fingerprint'],
                    rmse_summary=means, paired_rmse_gap=gaps, mean_rmse_relative_gap_percent=mean_gap_percent,
                    pairs=pairs, fixed_work=bench)
    (ROOT / 'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + '\n')

    os.environ.setdefault('MPLCONFIGDIR', '/tmp/tabpack-epoch-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ('#2674b8', '#dc7843')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for seed in seeds:
        values = [rows[(seed, 'selection', mode)]['rmse_test'] for mode in modes]
        axes[0].plot([0, 1], values, marker='o', label=f'seed {seed}')
    axes[0].set(xticks=[0, 1], xticklabels=modes, ylabel='Test RMSE', title='Three complete paired selections')
    axes[0].legend()
    for mode, offset, color in zip(modes, (-0.18, 0.18), colors, strict=True):
        axes[1].bar([i + offset for i in range(len(seeds))],
                    [rows[(seed, 'selection', mode)]['train_seconds'] for seed in seeds],
                    width=0.36, label=mode, color=color)
        axes[2].bar([i + offset for i in range(len(seeds))],
                    [rows[(seed, 'selection', mode)]['model_updates'] / 1000 for seed in seeds],
                    width=0.36, label=mode, color=color)
    axes[1].set(xticks=range(len(seeds)), xticklabels=seeds, xlabel='Selection seed', ylabel='Seconds', title='Full lifecycle; work may differ')
    axes[2].set(xticks=range(len(seeds)), xticklabels=seeds, xlabel='Selection seed', ylabel='Thousands of model updates', title='Actual training work')
    for axis in axes:
        axis.grid(axis='y', alpha=0.2)
    axes[1].legend()
    fig.suptitle('California Housing / T4 / N=16: visible Colab metrics; local archive replay pending', fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / 'paired_quality.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for field, offset, label in [('training_only_seconds', -0.18, 'Training epochs'), ('train_seconds', 0.18, 'Full lifecycle')]:
        axes[0].bar([i + offset for i in range(2)], [r[field] for r in (bp, bs)], width=0.36, label=label)
    for field, offset, label in [('peak_gpu_allocated_mib', -0.18, 'Allocated'), ('peak_gpu_reserved_mib', 0.18, 'Reserved')]:
        axes[1].bar([i + offset for i in range(2)], [r[field] for r in (bp, bs)], width=0.36, label=label)
    for mode, row, color in zip(modes, (bp, bs), colors, strict=True):
        axes[2].plot(range(1, 6), row['training_epoch_seconds'], marker='o', label=mode, color=color)
    axes[0].set(xticks=[0, 1], xticklabels=modes, ylabel='Seconds', title='Fixed work: 5 epochs, 4,160 updates')
    axes[1].set(xticks=[0, 1], xticklabels=modes, ylabel='MiB', title='Lifecycle allocator peaks')
    axes[2].set(xticks=range(1, 6), xlabel='Epoch', ylabel='Seconds', title='Synchronized training epochs')
    for axis in axes:
        axis.grid(axis='y', alpha=0.2)
        axis.legend()
    fig.suptitle('Main benchmark, seed 10; one timing pair, not a speedup distribution', fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / 'fixed_work.png', dpi=180)
    plt.close(fig)

    lines = [
        '# Упакованное и последовательное обучение внутри эпохи', '',
        '**Обучение и GPU replay завершены в Colab. Архив пока подтверждён только в Colab: '
        'локальное получение весов, проверка ZIP и независимый локальный replay остаются незавершёнными.**', '',
        'Это предварительный анализ точного JSON, прочитанного из видимого вывода Colab и сохранённого '
        'в `ui_observations.json`. Числа ниже рассчитаны из этой записи; они не пересчитаны из локальных '
        'сырых предсказаний. Блок пока нельзя считать полностью сохранённым и независимо проверенным.', '',
        '## Что проверяли', '',
        'Можно ли заменить упакованные вычисления всех активных моделей последовательным прохождением '
        'полной эпохи каждой модели при общей границе валидации и отбора? '
        'Алгоритм онлайн-ансамбля и правила остановки сохраняются.', '',
        'California Housing, исходные фиксированные разбиения: train 13 209 / validation 3 303 / test 4 128. '
        'N=16, ReLU, ширина 384, train batch 256 / eval 512, Muon BF16. Предобработка seed 0, '
        'fit по train. В каждой паре согласованы HP-пул, начальные веса, per-model permutation/dropout RNG '
        'и padding. Individual patience 16, ensemble patience 32; полные запуски без epoch cap.', '',
        'Проведены **шесть полных обучений с отбором: по три на режим**, seed 10/20/30. '
        'Дополнительных переобучений после отбора нет. Это независимые полные отборы, '
        'а не три повторных измерения одного ансамбля.', '',
        '```mermaid', 'flowchart TD',
        '  A["Начало эпохи: общие активные модели"] --> P["Packed: каждый minibatch вычисляется сразу для всех моделей"]',
        '  A --> S["Sequential: модель 0 проходит все minibatch эпохи"]',
        '  S --> S1["Модель 1 проходит всю эпоху; затем остальные"]',
        '  P --> V["Общая граница: validation всех активных моделей"]',
        '  S1 --> V',
        '  V --> E["Greedy checkpoint ensemble; early stopping и pruning"]',
        '  E --> N["Следующая эпоха или финальный predictor"]', '```', '',
        '## Качество полных отборов', '',
        '**Sequential дал больший test RMSE во всех трёх парах.** '
        f'Средний RMSE вырос на {gaps["mean"]:.6f}, или {mean_gap_percent:.3f}% относительно среднего packed. '
        'Следовательно, ожидаемое «качество совершенно не меняется» этим запуском не подтверждено. '
        'Это не доказательство общего превосходства packed и не проверка статистической эквивалентности.', '',
        '| Режим | Test RMSE, среднее ± population SD | Полных отборов |', '|---|---:|---:|',
    ]
    for mode in modes:
        lines.append(f'| {mode} | {means[mode]["mean"]:.6f} ± {means[mode]["population_sd"]:.6f} | 3 |')
    lines += ['', f'Парная разность sequential−packed: {gaps["mean"]:+.6f} ± {gaps["population_sd"]:.6f} '
              '(population SD, ddof=0; это не доверительный интервал).', '',
              '| Seed | RMSE packed | RMSE sequential | Δ RMSE | Δ, % от packed |', '|---|---:|---:|---:|---:|']
    for pair in pairs:
        seed = pair['seed']
        lines.append(f'| {seed} | {rows[(seed,"selection","packed")]["rmse_test"]:.6f} | '
                     f'{rows[(seed,"selection","sequential")]["rmse_test"]:.6f} | '
                     f'{pair["gap"]:+.6f} | {pair["gap_percent"]:+.3f}% |')
    lines += ['', '![Качество, время и объём работы](paired_quality.png)', '',
              '## Время полных отборов и фактически выполненная работа', '',
              '| Seed | Время packed / seq, с | Эпохи packed / seq | Model updates packed / seq | Время seq/packed |',
              '|---|---:|---:|---:|---:|']
    for pair in pairs:
        seed = pair['seed']
        p, s = [rows[(seed, 'selection', mode)] for mode in modes]
        lines.append(f'| {seed} | {p["train_seconds"]:.2f} / {s["train_seconds"]:.2f} | '
                     f'{p["n_epochs"]} / {s["n_epochs"]} | {p["model_updates"]:,} / {s["model_updates"]:,} | '
                     f'{pair["lifecycle_seq_over_packed"]:.3f}× |')
    lines += ['', 'В полном отборе early stopping и pruning привели к разному количеству обновлений; '
              'отношение времени этих запусков не изолирует стоимость вычисления одинаковой работы.', '',
              '## Отдельный benchmark одинаковой работы', '',
              'Основной benchmark: seed 10, **пять эпох, 4 160 model updates в каждом режиме**, '
              'без ранней остановки/pruning до конца заданных эпох. Это 52 minibatch × 16 моделей × 5 эпох. '
              'Первоначальный pilot не объединяется с этим benchmark; его отдельные численные метрики '
              'в используемой UI-записи отсутствуют.', '',
              '| Показатель | packed | sequential |', '|---|---:|---:|',
              f'| Полный lifecycle, с | {bp["train_seconds"]:.3f} | {bs["train_seconds"]:.3f} |',
              f'| Только training epochs, с | {bp["training_only_seconds"]:.3f} | {bs["training_only_seconds"]:.3f} |',
              f'| Peak allocated, MiB | {bp["peak_gpu_allocated_mib"]:.3f} | {bs["peak_gpu_allocated_mib"]:.3f} |',
              f'| Peak reserved, MiB | {bp["peak_gpu_reserved_mib"]:.3f} | {bs["peak_gpu_reserved_mib"]:.3f} |', '',
              f'При одинаковой работе packed быстрее в {bench["lifecycle_seq_over_packed"]:.3f} раза по lifecycle '
              f'и {bench["training_seq_over_packed"]:.3f} раза по training epochs. '
              f'Sequential уменьшил peak allocated на {bench["allocated_reduction_percent"]:.2f}%, '
              f'reserved на {bench["reserved_reduction_percent"]:.2f}%. '
              'Один benchmark не оценивает распределение ускорения; его RMSE не оценивает окончательный ансамбль.', '',
              '![Фиксированная работа](fixed_work.png)', '',
              '## Состав итоговых ансамблей', '',
              '| Seed | Checkpoint / уникальных моделей packed | Checkpoint / уникальных моделей sequential |',
              '|---|---:|---:|']
    for seed in seeds:
        p, s = [rows[(seed, 'selection', mode)] for mode in modes]
        lines.append(f'| {seed} | {p["ensemble_members"]} / {len(set(p["selected_indices"]))} | '
                     f'{s["ensemble_members"]} / {len(set(s["selected_indices"]))} |')
    lines += ['', 'Одна исходная модель может дать несколько выбранных checkpoint; поэтому эти числа различаются.', '',
              '## Что известно о численных расхождениях', '',
              'Отдельная техническая диагностика использует реальные формы N=16, width=384, '
              'train=1 024, validation=512, batch=256, три эпохи, seed 10. '
              'Начальные веса, RNG и число шагов совпали в обоих dtype.', '',
              '| Muon dtype | Max abs параметров | Max abs предсказаний | Relative L2 предсказаний |',
              '|---|---:|---:|---:|']
    for dtype in ('float32', 'bfloat16'):
        diag = data['numerics'][dtype]
        lines.append(f'| {dtype} | {diag["parameter_max_abs"]:.9g} | {diag["prediction_max_abs"]:.9g} | '
                     f'{diag["prediction_relative_l2"]:.9g} |')
    lines += ['', 'Таким образом, при согласованных случайных воздействиях траектории не обязаны быть '
              'побитово одинаковыми. Результат согласуется с численными расхождениями разных вычислительных '
              'kernels, которые могут изменить отбор checkpoint и остановку. Он **не устанавливает причину '
              'всех различий test RMSE** и не позволяет приписать их исключительно BF16. '
              'Большой максимальный разрыв отдельного параметра сам по себе не измеряет разницу качества.', '',
              '## Границы выводов', '',
              '- В packed тоже используются отдельные генераторы и вызовы dropout для каждой модели '
              'с последующим объединением масок. Это контролируемая собственная реализация с накладными '
              'расходами; измерения нельзя выдавать за скорость оригинального TabPack авторов.',
              '- Padding общий; все singleton-веса и optimizer states остаются на GPU. '
              'Мы не проверяли компактные сети без padding или выгрузку моделей из GPU.',
              '- Lifecycle включает перенос данных, setup, обучение, validation/selection и создание predictor. '
              'Training epochs включают permutation, dropout, indexing, backward, optimizer и синхронизацию; '
              'первая эпоха включает ленивую инициализацию optimizer. Память — allocator PyTorch за lifecycle '
              'с transient copies, а не вся память GPU или peak отдельного шага.',
              '- Итоговые predictor в обоих случаях упакованы: inference latency здесь не является '
              'сравнением последовательного и упакованного инференса.',
              '- Три seed на одном датасете дают описательное сравнение, не доказательство статистической '
              'эквивалентности. Порядок режимов частично сбалансирован, но не рандомизирован. '
              'Test California уже просматривался в предыдущих блоках проекта.', '',
              '## Проверка и сохранность', '',
              'По видимому GPU-verifier: восемь запусков проверены, 16 val/test массивов, '
              '30 исходных файлов, восемь файлов данных; максимальное расхождение GPU replay равно 0 '
              'при допуске 1e-6. Это свидетельство проверки в Colab, а не независимый локальный replay.', '',
              f'Архив: `{data["archive"]["name"]}`, {data["archive"]["bytes"]:,} байт, '
              f'путь Colab `{data["archive"]["colab_path"]}`.', '',
              f'SHA-256, заявленный Colab: `{data["archive"]["sha256"]}`.', '',
              'Осталось получить архив локально, сверить размер/SHA-256, проверить manifests и повторить '
              'инференс сохранённых весов локально. До этого сохранность вне Colab не подтверждена.', '',
              'Отчёт и PNG воспроизводятся командой `python rebuild.py` из этой папки. '
              '`analysis.json` хранит вычисленные сводки и SHA-256 UI-записи/генератора; '
              'он не заменяет исходный архив эксперимента.', '']
    (ROOT / 'report.md').write_text('\n'.join(lines))
    print(json.dumps(analysis, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
