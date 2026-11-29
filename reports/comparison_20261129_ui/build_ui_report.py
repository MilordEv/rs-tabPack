"""Render observations read from Colab UI; this is not local raw-artifact verification."""
from pathlib import Path
import csv
import json
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
OBSERVATIONS = {
    'provenance': 'Values read by the orchestrator from the Colab UI on 2026-11-29; not parsed from a locally verified archive.',
    'local_archive_verified': False,
    'dataset': 'California Housing', 'n_models': 16, 'test_rows': 4128,
    'initial_logical_parameters_each': 3667600,
    'methods': {
        'upstream': {'label': 'Авторская', 'rmse': [0.4204533653038441, 0.41932631133273535, 0.42036662435882166],
                     'main_seconds': 81.373497, 'retraining_seconds': 124.754689,
                     'main_allocated_mib': 179.506836, 'main_reserved_mib': 238,
                     'latency_batch_seconds': 0.002119332, 'main_members': 10,
                     'evaluation_members': [11, 13, 8], 'mean_final_logical_parameters': 2523701.3333333},
        'own_relu': {'label': 'Наша', 'rmse': [0.4217359926815509, 0.4221029672087017, 0.4228995604433991],
                     'main_seconds': 97.173661, 'retraining_seconds': 119.970280,
                     'main_allocated_mib': 185.968262, 'main_reserved_mib': 262,
                     'latency_batch_seconds': 0.002726576, 'main_members': 8,
                     'evaluation_members': [12, 13, 9], 'mean_final_logical_parameters': 2899286},
    },
    'observed_gpu_verification': {
        'status_displayed': 'passed', 'verified_at_utc': '2026-11-29T16:51:38.409541',
        'prediction_files': 6, 'replay_max_abs_difference_each': 0.0,
        'completion_markers': 10, 'source_files': 21, 'data_files': 8,
    },
    'archive_metadata_displayed_in_colab': {
        'filename': 'tabpack-comparison-20261129-verified.zip',
        'colab_path': '/content/tabpack-comparison-20261129-verified.zip',
        'bytes': 110826215,
        'sha256': '085ab8eab33f7048a7f3cf310584dd22f9dfc7bb130d4a5a903676b38f9497c0',
        'locally_recomputed': False,
    },
}


def main():
    methods = OBSERVATIONS['methods']
    author, own = methods['upstream'], methods['own_relu']
    for m in methods.values():
        m['mean_rmse'] = statistics.mean(m['rmse'])
        m['population_sd_rmse'] = statistics.pstdev(m['rmse'])
        m['total_seconds'] = m['main_seconds'] + m['retraining_seconds']
    gap = own['mean_rmse'] - author['mean_rmse']
    ratio = own['total_seconds'] / author['total_seconds']
    (OUT / 'ui_observations.json').write_text(json.dumps(OBSERVATIONS, ensure_ascii=False, indent=2) + '\n')
    with (OUT / 'per_seed_ui.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['nominal_seed', 'upstream_rmse', 'own_rmse', 'own_minus_upstream', 'source'])
        for i, (a, o) in enumerate(zip(author['rmse'], own['rmse'], strict=True), 1):
            writer.writerow([i, a, o, o - a, 'Colab UI observation; local archive not verified'])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.8), layout='constrained')
    for offset, method, color in [(-0.07, 'upstream', '#205b94'), (0.07, 'own_relu', '#138a83')]:
        m = methods[method]
        axes[0].scatter([s + offset for s in (1, 2, 3)], m['rmse'], color=color, s=45, label=m['label'])
    axes[0].set(title='Качество отдельных повторных обучений', xlabel='Номинальный seed', ylabel='Test RMSE ↓', xticks=[1, 2, 3])
    axes[0].ticklabel_format(axis='y', useOffset=False, style='plain')
    axes[0].legend(frameon=False)
    labels = [m['label'] for m in methods.values()]
    main_times = [m['main_seconds'] for m in methods.values()]
    repeated_times = [m['retraining_seconds'] for m in methods.values()]
    axes[1].bar(labels, main_times, color='#205b94', label='Основной отбор')
    axes[1].bar(labels, repeated_times, bottom=main_times, color='#7bb9ca', label='Повторные обучения, сумма')
    for i, m in enumerate(methods.values()):
        axes[1].annotate(f'{m["total_seconds"]:.1f}', (i, m['total_seconds']), ha='center', xytext=(0, 4), textcoords='offset points')
    axes[1].set(title='Время всей процедуры', ylabel='Секунды ↓')
    axes[1].margins(y=0.24)
    axes[1].legend(frameon=False, fontsize=8)
    memories = [m['main_allocated_mib'] for m in methods.values()]
    axes[2].bar(labels, memories, color=['#205b94', '#138a83'])
    for i, value in enumerate(memories):
        axes[2].annotate(f'{value:.1f}', (i, value), ha='center', xytext=(0, 4), textcoords='offset points')
    axes[2].set(title='Память основного отбора', ylabel='Peak allocated, MiB ↓')
    axes[2].margins(y=0.20)
    for ax in axes:
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle('California N=16, одна селекция на реализацию, T4\nИсточник: интерфейс Colab; архив ещё не проверен локально', fontsize=12)
    fig.savefig(OUT / 'comparison.png', dpi=180)
    plt.close(fig)

    lines = ['# Сравнение TabPack — наблюдения из интерфейса Colab', '',
             '**Источник — значения, прочитанные оркестратором в интерфейсе Colab. Это не отчёт из локально проверенного архива.** '
             'Обучение и GPU-проверка завершены, но перенос архива и его локальная целостность пока не подтверждены.', '',
             'California Housing, 16 кандидатов, Tesla T4, PyTorch 2.7.1+cu126. По одной основной селекции на реализацию и три повторных обучения. '
             'Одинаковые номера seed не означают одинаковые начальные веса и батчи.', '',
             '## Качество по номинальным seed', '',
             '| Seed | Авторская RMSE | Наша RMSE | Наша − авторская |', '|---:|---:|---:|---:|']
    for i, (a, o) in enumerate(zip(author['rmse'], own['rmse'], strict=True), 1):
        lines.append(f'| {i} | {a:.9f} | {o:.9f} | {o-a:+.9f} |')
    lines += [f'| Среднее | {author["mean_rmse"]:.9f} | {own["mean_rmse"]:.9f} | {gap:+.9f} |',
              f'| Population SD | {author["population_sd_rmse"]:.9f} | {own["population_sd_rmse"]:.9f} | — |', '',
              f'Средняя ошибка нашей реализации выше на {gap:.6f} ({gap/author["mean_rmse"]*100:.3f}%). '
              'Во всех трёх сопоставлениях по номерам seed её RMSE выше. Это описательное сопоставление, не эксперимент с парными начальными весами.', '',
              '## Стоимость и итоговые ансамбли', '',
              '| Реализация | Main, с | Retraining, с | Всего, с | Main allocated / reserved, MiB | Batch latency, мс | Участников main / eval 1,2,3 |',
              '|---|---:|---:|---:|---|---:|---|']
    for m in methods.values():
        lines.append(f'| {m["label"]} | {m["main_seconds"]:.2f} | {m["retraining_seconds"]:.2f} | {m["total_seconds"]:.2f} | {m["main_allocated_mib"]:.2f} / {m["main_reserved_mib"]:.2f} | {m["latency_batch_seconds"]*1000:.3f} | {m["main_members"]} / {m["evaluation_members"]} |')
    lines += ['', f'Полное время нашей процедуры — {ratio:.5f}× авторской, то есть примерно +{(ratio-1)*100:.2f}%. '
              'Основной отбор медленнее примерно на 19.42%, сумма повторных обучений меньше на 3.83%, batch latency выше на 28.65%. '
              '**Это не сравнение скорости одного одинакового шага:** после основного отбора выбрано 10 checkpoint у авторской реализации и 8 у нашей; последующие ансамбли также различаются.', '',
              'Исходное логическое число параметров одинаково: 3 667 600. Среднее финальное число — 2 523 701.33 у авторской реализации и 2 899 286 у нашей (+14.88%). '
              'Это дополнительно ограничивает интерпретацию времени и памяти как чистой эффективности реализации.', '',
              'Операционные точечные границы (разность RMSE ≤ 0.005 и отношение полного времени ≤ 1.10) выполнены. '
              '**Статистическая эквивалентность не установлена.** Одна селекция на метод, три условных повтора, фиксированный порядок «авторская → наша», '
              'различия инициализации/RNG и состава ансамблей не позволяют переносить вывод на другие конфигурации. '
              'Test не использовался для подбора в этом запуске; в проекте он уже просматривался ранее.', '',
              '![График по наблюдениям из Colab](comparison.png)', '',
              'Время включает передачу train/validation на GPU, обучение, создание predictor и per-epoch progress logging с flush. Исключены предобработка и сериализация результатов/моделей после обучения. Исторический config с сокращённой формулировкой исключения I/O не переписывался.', '',
              '## Что было показано проверкой в Colab', '',
              '- Время GPU-проверки: 2026-11-29 16:51:38.409541 UTC.',
              '- Шесть файлов предсказаний, 4 128 test-объектов; максимальная абсолютная разность повторных предсказаний равна нулю у каждого из шести predictor.',
              '- Проверено 10 completion-маркеров, 21 исходный файл и 8 файлов данных.',
              '- Чистый полный запуск стартовал около 16:44 UTC; измерения прерванного duplicate attempt исключены.', '',
              'Архив в Colab: `/content/tabpack-comparison-20261129-verified.zip`. Показанные метаданные: **110 826 215 байт**, SHA-256 '
              '`085ab8eab33f7048a7f3cf310584dd22f9dfc7bb130d4a5a903676b38f9497c0`. '
              '**Этот SHA-256 ещё не пересчитан по локально полученному архиву.**', '',
              'Файлы `ui_observations.json` и `per_seed_ui.csv` сохраняют происхождение этих чисел. '
              'Этот отчёт не заменяет локальную проверку сырых результатов и сохранение весов.', '']
    (OUT / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(OUT / 'report.md')


if __name__ == '__main__':
    main()
