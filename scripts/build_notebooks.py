#!/usr/bin/env python3
"""Generate small, linear notebooks from shared setup and explicit experiment cells."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap

from build_notebook_bundle import ROOT, build as build_bundle


def cell(kind: str, name: str, text: str) -> dict:
    source = textwrap.dedent(text).strip() + '\n'
    result = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': source.splitlines(True)}
    if kind == 'code':
        compile(source, name, 'exec')
        result.update(execution_count=None, outputs=[])
    return result


def md(name: str, text: str) -> dict:
    return cell('markdown', name, text)


def code(name: str, text: str) -> dict:
    return cell('code', name, text)


def common_cells(bundle: dict) -> list[dict]:
    """Keep only imports and explicit setup calls in notebooks."""
    return [
        md(
            'project-title',
            '## 1. Открыть проект\n\n'
            'Локально используйте клон репозитория. В Colab загрузите один '
            '`tabpack-notebook-code.zip` через «Файлы». Доступ к Drive не нужен.',
        ),
        code(
            'project',
            f'''
            from pathlib import Path
            from datetime import datetime
            import hashlib
            import json
            import sys

            candidates = [Path.cwd(), *Path.cwd().parents, Path.cwd() / 'rs-tabPack']
            ROOT = next((p for p in candidates if (p / 'src/notebook_tools.py').is_file()), None)
            ARCHIVE = None if ROOT else Path('/content/tabpack-notebook-code.zip')
            EXPECTED_SHA = {bundle['sha256']!r}
            if ROOT is None:
                if not ARCHIVE.is_file():
                    raise FileNotFoundError('Загрузите tabpack-notebook-code.zip через «Файлы».')
                if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED_SHA:
                    raise ValueError('ZIP и ноутбук из разных сборок.')
            sys.path.insert(0, str(ROOT / 'src') if ROOT else str(ARCHIVE) + '/src')
            ''',
        ),
        code(
            'open-project',
            '''
            from notebook_tools import (
                open_project, prepare_environment, run_script, run_full_repeat,
                read_json, show_csv, show_report, fresh_project, export_results, download,
            )

            ROOT = open_project(ROOT, ARCHIVE, EXPECTED_SHA)
            print('Проект:', ROOT)
            ''',
        ),
        md(
            'environment-title',
            '## 2. Подготовить окружение\n\n'
            'Служебный модуль устанавливает закреплённые версии в отдельный Python. '
            'Для полного обучения в Colab выберите T4 GPU.',
        ),
        code(
            'environment',
            '''
            PYTHON = prepare_environment(ROOT)
            RUN_NAME = datetime.now().strftime('%Y%m%d-%H%M%S')
            ''',
        ),
    ]


def data_cells(dataset: str = 'california') -> list[dict]:
    fetcher = 'fetch_data.py' if dataset == 'california' else 'fetch_higgs_data.py'
    return [
        md(
            'data-title',
            f'''
            ## 3. Загрузить и проверить данные

            Используем сохранённые исходные train/validation/test разбиения {dataset}.
            Загрузчик сверяет размеры и SHA-256. Предобработка внутри runner
            обучается только на train; test не используется для выбора ансамбля.
        ''',
        ),
        code(
            'data',
            f'''
            run_script(ROOT, PYTHON, 'fetch_upstream.py')
            run_script(ROOT, PYTHON, {fetcher!r})
        ''',
        ),
    ]


def settings(text: str, description: str) -> list[dict]:
    return [
        md(
            'settings-title',
            '## 4. Зафиксировать эксперимент\n\n' + textwrap.dedent(description).strip(),
        ),
        code('settings', text),
    ]


def archive_cells(kind: str, dataset: str = 'california') -> list[dict]:
    return [
        md(
            'archive-title',
            '''
            ## 7. Сохранить результат

            Архив включает результаты, веса, исходники, предобработку и исходные данные.
            Рядом сохраняется его размер и SHA-256. В Colab скачайте ZIP и проверьте
            контрольную сумму локально **до отключения среды**. Если автоматическое
            скачивание не сработало, используйте «Файлы → меню ZIP → Скачать».
        ''',
        ),
        code(
            'archive',
            f'''
            ARCHIVE = ROOT / 'exports' / f'{kind}-{{RUN_NAME}}.zip'
            folders = [RESULTS, REPORTS, ROOT / 'src', ROOT / 'scripts',
                       ROOT / 'vendor', ROOT / 'data/{dataset}', ROOT / 'docs']
            export_results(ROOT, folders, ARCHIVE)
            download(ARCHIVE)
        ''',
        ),
    ]


def comparison_cells() -> list[dict]:
    return (
        data_cells()
        + settings(
            '''
        QUICK_TEST = False
        PAPER_MODE = False
        RUN_ABLATIONS = False
        N_MODELS = 16
        N_RETRAININGS = 3
        MAIN_SEED = 0
        DEVICE = 'cpu' if QUICK_TEST else 'cuda'
        RESULTS = ROOT / 'results/comparison' / RUN_NAME
        REPORTS = ROOT / 'reports/comparison' / RUN_NAME
    ''',
            '''
        Один новый отбор на реализацию и три условных переобучения после него.
        Это исторически использованный ограниченный протокол. Для трёх новых
        отборов используйте `TabPack_full_comparison.ipynb`.
        ReLU, ширина 384, общий исходный HP-пул; реализации выбирают свои ансамбли.
        Одинаковые номера seed не означают одинаковые веса и порядок батчей.
        `PAPER_MODE` отдельно включает N=64 и 10 переобучений; это не весь benchmark.
    ''',
        )
        + [
            md(
                'training-title',
                '## 5. Обучить и выбрать ансамбли\n\n`QUICK_TEST` — только техническая проверка, не результат исследования.',
            ),
            code(
                'training',
                '''
            arguments = [
                '--suite', 'all' if RUN_ABLATIONS else 'reproduction',
                '--device', DEVICE, '--n-models', N_MODELS, '--seeds', N_RETRAININGS,
                '--main-seed', MAIN_SEED, '--output', RESULTS,
            ]
            if QUICK_TEST:
                arguments += ['--quick']
            if PAPER_MODE and not QUICK_TEST:
                arguments += ['--paper']
            run_script(ROOT, PYTHON, 'run_comparison.py', *arguments)
        ''',
            ),
            md(
                'report-title',
                '## 6. Проверить модели и посмотреть результат\n\nReplay заново получает прогнозы из сохранённых весов. Это не дополнительное обучение.',
            ),
            code(
                'verification',
                '''
            run_script(ROOT, PYTHON, 'verify_comparison.py', '--run-dir', RESULTS, '--device', DEVICE)
            run_script(ROOT, PYTHON, 'summarize_comparison.py', '--run-dir', RESULTS, '--output-dir', REPORTS)
        ''',
            ),
            code('report', 'show_report(REPORTS)'),
        ]
        + archive_cells('comparison')
    )


def variant_cells(kind: str) -> list[dict]:
    activation = kind == 'activation'
    variants = 'ReLU / GELU / SiLU' if activation else 'ширины ReLU MLP 256 / 384 / 512'
    return (
        data_cells()
        + settings(
            f'''
        QUICK_TEST = False
        N_MODELS = 16
        SELECTION_SEEDS = [10, 20, 30]
        DEVICE = 'cpu' if QUICK_TEST else 'cuda'
        RESULTS = ROOT / 'results/{kind}' / RUN_NAME
        REPORTS = ROOT / 'reports/{kind}' / RUN_NAME
    ''',
            f'''
        Сравниваем {variants}: три полных отбора на вариант, всего девять обучений.
        После отбора ансамбли не переобучаются. Для каждого seed общий HP-пул;
        порядок вариантов циклически меняется. Test не участвует в отборе.
        Полный протокол — `docs/{kind.upper()}_PROTOCOL.md`.
        `QUICK_TEST=True` включает сокращённые данные и две эпохи; в полном режиме
        искусственного ограничения эпох нет. Размеры и RNG могут расходиться после pruning.
    ''',
        )
        + [
            md(
                'training-title',
                '## 5. Обучить варианты\n\nВсе варианты выполняются последовательно на одной GPU.',
            ),
            code(
                'training',
                f'''
            arguments = [
                '--device', DEVICE, '--run-dir', RESULTS,
                '--n-models', N_MODELS, '--seeds', *SELECTION_SEEDS,
            ]
            if QUICK_TEST:
                arguments += ['--quick']
            run_script(ROOT, PYTHON, 'run_{kind}_study.py', *arguments)
        ''',
            ),
            md(
                'report-title',
                '## 6. Проверить прогнозы, сравнить метрики\n\nСначала replay сохранённых моделей, затем таблицы и графики. Три отбора дают описательное сравнение.',
            ),
            code(
                'verification',
                f'''
            verification = RESULTS / f'verification-{{DEVICE}}.json'
            run_script(
                ROOT, PYTHON, 'verify_{kind}_study.py',
                '--run-dir', RESULTS, '--data-root', ROOT / 'data/california',
                '--device', DEVICE, '--output', verification,
            )
            run_script(ROOT, PYTHON, 'summarize_{kind}_study.py',
                       '--run-dir', RESULTS, '--output-dir', REPORTS)
        ''',
            ),
            code('report', 'show_report(REPORTS)'),
        ]
        + archive_cells(kind)
    )


def full_comparison_cells() -> list[dict]:
    cells = data_cells() + settings(
        '''
        N_MODELS = 16
        N_RETRAININGS = 3
        DEVICE = 'cuda'
        PLAN = [(0, 'upstream-first'), (10, 'own-first'), (20, 'upstream-first')]
        SERIES = ROOT / f'results/full_comparison_{RUN_NAME}'
        REPORTS = ROOT / 'reports/full_comparison' / RUN_NAME
    ''',
        '''
        Три независимых отбора для каждой реализации: main seed 0/10/20.
        После них переобучения с seed 1–3 / 11–13 / 21–23. Всего 24 этапа обучения.
        ReLU, ширина 384, без ограничения эпох. Один GPU, порядок реализаций указан в PLAN.
        Единица повторности — полный отбор; девять переобучений не считаются
        девятью независимыми полными экспериментами. Test уже просматривался:
        исследование разведочное. Старые результаты не добавляются к новой серии.
    ''',
    )
    cells += [
        md(
            'training-title',
            '## 5. Провести три полных повтора\n\n'
            'Каждый вызов обучает две реализации, проверяет шесть predictors '
            'и сохраняет отдельный ZIP. В Colab начинается его скачивание; '
            'наличие файла на компьютере проверьте отдельно до отключения среды.',
        ),
        code(
            'training',
            '''
            for main_seed, method_order in PLAN:
                run_full_repeat(
                    ROOT, PYTHON, SERIES, main_seed, method_order,
                    n_models=N_MODELS, n_retrainings=N_RETRAININGS, device=DEVICE,
                )
            ''',
        ),
    ]
    return cells + [
        md(
            'report-title',
            '''
            ## 6. Сравнить независимые отборы

            Сначала усредняем три переобучения внутри каждого отбора, затем
            среднее и population SD трёх средних. Три повтора не устанавливают
            статистическую эквивалентность. Проверка весов не является повтором обучения.
        ''',
        ),
        code(
            'report-build',
            '''
            run_script(ROOT, PYTHON, 'summarize_full_comparison.py',
                       '--series-dir', SERIES, '--output', REPORTS)
        ''',
        ),
        code('report', 'show_report(REPORTS)'),
        md(
            'archive-title',
            '## 7. Сохранить сводный отчёт\n\nТри ZIP с весами уже созданы отдельно; здесь сохраняем всю серию и её отчёт.',
        ),
        code(
            'archive',
            '''
            ARCHIVE = ROOT / 'exports' / f'full-comparison-{RUN_NAME}.zip'
            export_results(ROOT, [SERIES, REPORTS], ARCHIVE)
            download(ARCHIVE)
        ''',
        ),
    ]


def architecture_cells() -> list[dict]:
    return (
        data_cells()
        + settings(
            '''
        EXPERIMENT = 'activations'  # activations / widths / single / all
        SMOKE_TEST = True
        N_MODELS = 16
        MAIN_SEEDS = [0, 1, 2]
        SINGLE_TRIALS = 4
        VARIANTS = {
            'activations': ['relu', 'gelu', 'silu'],
            'widths': ['relu', 'width_256', 'width_512'],
            'single': ['single_matched'],
            'all': ['relu', 'gelu', 'silu', 'width_256', 'width_512', 'single_matched'],
        }
        DEVICE = 'cpu' if SMOKE_TEST else 'cuda'
        RESULTS = ROOT / 'results/architecture' / RUN_NAME
        REPORTS = RESULTS
    ''',
            '''
        Дополнительный исследовательский блок: активации, ширины или одна большая сеть.
        По умолчанию сохранён прежний smoke-режим. Для полного опыта выключите SMOKE_TEST.
        Одинаковое число параметров не означает одинаковые время и пиковую память.
        Одиночная сеть выбирается по validation среди SINGLE_TRIALS конфигураций.
        Этот notebook не заменяет завершённые отдельные activation/width blocks.
    ''',
        )
        + [
            md('training-title', '## 5. Обучить выбранные варианты'),
            code(
                'training',
                '''
            arguments = [
                '--device', DEVICE, '--n-models', N_MODELS,
                '--main-seeds', *MAIN_SEEDS, '--single-trials', SINGLE_TRIALS,
                '--variants', *VARIANTS[EXPERIMENT], '--output', RESULTS,
            ]
            if SMOKE_TEST:
                arguments += ['--quick']
            run_script(ROOT, PYTHON, 'run_architecture_study.py', *arguments)
        ''',
            ),
            md(
                'report-title',
                '''
            ## 6. Посмотреть таблицу

            Runner проверяет сохранённые этапы при возобновлении. Отдельного
            независимого replay для этого общего architecture runner пока нет;
            наличие таблицы не означает такую проверку. Для activation/width
            используйте специальные notebooks с их verifier.
        ''',
            ),
            code('report', "rows = show_csv(RESULTS / 'summary.csv')"),
        ]
        + archive_cells('architecture')
    )


def tier3_cells() -> list[dict]:
    return (
        data_cells()
        + settings(
            '''
        QUICK_TEST = True
        MODEL_COUNTS = [16, 32]  # 64 — отдельный дополнительный запуск.
        MAIN_SEED = 0
        N_RETRAININGS = 3
        DEVICE = 'cpu' if QUICK_TEST else 'cuda'
        RUN_DIRS = []
        REPORTS = ROOT / 'reports/tier3' / RUN_NAME
    ''',
            '''
        Основной вопрос: как число кандидатов меняет качество, время и память TabPack.
        Сохраняем прежний ограниченный протокол: один отбор на N, затем три
        условных переобучения. Для нескольких независимых отборов предназначен
        `scripts/run_scale_study.py`. QUICK_TEST — только техническая проверка.
    ''',
        )
        + [
            md('training-title', '## 5. Провести сравнение размеров ансамбля'),
            code(
                'training',
                '''
            for n_models in ([16] if QUICK_TEST else MODEL_COUNTS):
                pointer = ROOT / f'results/tier3-{RUN_NAME}-N{n_models}.json'
                arguments = [
                    '--device', DEVICE, '--n-models', n_models,
                    '--main-seed', MAIN_SEED, '--evaluation-seeds', N_RETRAININGS,
                    '--result-pointer', pointer,
                ]
                if QUICK_TEST:
                    arguments += ['--quick-test']
                run_script(ROOT, PYTHON, 'run_colab_reproduction.py', *arguments)
                RUN_DIRS.append(Path(read_json(pointer)['run_dir']))
        ''',
            ),
            md(
                'report-title',
                '''
            ## 6. Посмотреть результаты

            Каждый отчёт различает обучение исходного пула и условные переобучения.
            Runner сохраняет и проверяет метрики при возобновлении; отдельный
            независимый replay всех весов этим ноутбуком не выполняется.
        ''',
            ),
            code(
                'report',
                '''
            from IPython.display import Markdown, display

            for result_dir in RUN_DIRS:
                display(Markdown((result_dir / 'report.md').read_text()))
        ''',
            ),
            md(
                'archive-title',
                '## 7. Сохранить все варианты\n\nСохраняются веса, выбранные конфигурации, предобработка, журналы и точные исходники.',
            ),
            code(
                'archive',
                '''
            ARCHIVE = ROOT / 'exports' / f'tier3-{RUN_NAME}.zip'
            folders = [*RUN_DIRS, ROOT / 'src', ROOT / 'scripts', ROOT / 'vendor',
                       ROOT / 'data/california', ROOT / 'docs']
            export_results(ROOT, folders, ARCHIVE)
            download(ARCHIVE)
        ''',
            ),
        ]
    )


def higgs_cells() -> list[dict]:
    return (
        data_cells('higgs')
        + settings(
            '''
        # Тот же ограниченный follow-up: N16/N64, один общий selection seed 10.
        MAIN_SEED = 10
        MODEL_COUNTS = [16, 64]
        EVALUATION_SEEDS = [1, 2, 3]
        DEVICE = 'cuda'
        MINUTES = 60
        WORK = fresh_project(ROOT, ROOT / '.notebook-runs')
        ARCHIVE = ROOT / 'exports' / f'higgs-{RUN_NAME}.zip'
    ''',
            '''
        Сравнение N16/N64 на Higgs Small: два отбора с main seed 10 и по три
        условных переобучения с seed 1/2/3. Это не три независимых отбора.
        Используется прежний ограниченный driver с полным GPU replay шести моделей.
        Начало полного обучения допускается только в первые пять минут окна;
        окно включает техническую проверку, обучение, replay и архивирование.
        WORK — отдельная копия исходников и данных: старые результаты не смешиваются.
    ''',
        )
        + [
            md(
                'training-title',
                '## 5. Выполнить ограниченный блок\n\nDriver печатает текущий этап; подробности сохраняются в его журналах.',
            ),
            code(
                'training',
                '''
            from datetime import timedelta, timezone

            if (MAIN_SEED, MODEL_COUNTS, EVALUATION_SEEDS, DEVICE) != (10, [16, 64], [1, 2, 3], 'cuda'):
                raise ValueError('Для другого протокола нужен другой runner; эти настройки фиксированы.')
            ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
            started = datetime.now(timezone.utc)
            deadline = (started + timedelta(minutes=MINUTES)).isoformat()
            latest_start = (started + timedelta(minutes=5)).isoformat()
            run_script(
                WORK, PYTHON, 'execute_higgs_additional.py',
                '--deadline-utc', deadline, '--latest-full-start-utc', latest_start,
                '--archive', ARCHIVE,
            )
        ''',
            ),
            md('report-title', '## 6. Проверить завершение и посмотреть метрики'),
            code(
                'report',
                '''
            status = read_json(WORK / 'higgs-driver-status.json')
            verification = read_json(WORK / 'higgs-verification-cuda.json')
            if status['status'] != 'verified' or verification['predictors_verified'] != 6:
                raise RuntimeError('Блок не завершён или replay не прошёл.')
            for summary in sorted((WORK / 'results/higgs-runs').glob('*/summary.json')):
                result = read_json(summary)
                if not result['smoke']:
                    print(summary.parent.name, result['mean_accuracy'], result['std_accuracy_ddof0'])
        ''',
            ),
            md(
                'archive-title',
                '## 7. Скачать проверенный архив\n\nDriver уже сохранил веса, входы, исходники и проверки. Сверьте его SHA-256 после скачивания.',
            ),
            code(
                'archive',
                '''
            print(json.dumps(read_json(WORK / 'higgs-archive.json'), indent=2))
            download(ARCHIVE)
        ''',
            ),
        ]
    )


def epoch_cells() -> list[dict]:
    return (
        data_cells()
        + settings(
            '''
            QUICK_TEST = False
            DEVICE = 'cpu' if QUICK_TEST else 'cuda'
            PILOT = ROOT / 'results/epoch_study' / f'pilot-{RUN_NAME}'
            RESULTS = ROOT / 'results/epoch_study' / RUN_NAME
            REPORTS = ROOT / 'reports/epoch_study' / RUN_NAME
            ''',
            '''
            Packed против последовательного обучения целой эпохи каждой модели.
            Общая валидация, отбор и остановка — после эпохи всех активных моделей.
            N=16, ReLU384, согласованные начальные веса, батчи, dropout и padding.
            Три полных парных отбора: seeds 10/20/30; условных переобучений нет.
            Пять эпох без остановки — отдельная проверка одинакового объёма работы.
            Подробнее: `docs/EPOCH_STUDY_PROTOCOL.md`.
            ''',
        )
        + [
            md(
                'pilot-title',
                '## 5. Проверить обновления и стоимость\n\nCPU smoke не заменяет проверку на GPU.',
            ),
            code(
                'parity',
                '''
                import subprocess

                subprocess.run([str(PYTHON), '-m', 'unittest', 'discover',
                                '-s', str(ROOT / 'tests'), '-p', 'test_epoch_training.py', '-v'],
                               cwd=ROOT, check=True)
            ''',
            ),
            code(
                'pilot',
                '''
                arguments = ['--run-dir', PILOT, '--device', DEVICE, '--benchmark-only']
                if QUICK_TEST:
                    arguments += ['--quick']
                run_script(ROOT, PYTHON, 'run_epoch_study.py', *arguments)
                run_script(ROOT, PYTHON, 'verify_epoch_study.py', '--run-dir', PILOT,
                           '--device', DEVICE)
            ''',
            ),
            md(
                'training-title',
                '## 6. Выполнить полные парные отборы\n\nПорядок packed→sequential / sequential→packed / packed→sequential. После каждой пары runner сохраняет отдельный ZIP.',
            ),
            code(
                'training',
                '''
                arguments = ['--run-dir', RESULTS, '--device', DEVICE, '--seeds', 10, 20, 30]
                if QUICK_TEST:
                    arguments += ['--quick']
                run_script(ROOT, PYTHON, 'run_epoch_study.py', *arguments)
            ''',
            ),
            code(
                'verification',
                '''
                run_script(ROOT, PYTHON, 'verify_epoch_study.py', '--run-dir', RESULTS,
                           '--device', DEVICE)
                run_script(ROOT, PYTHON, 'summarize_epoch_study.py', '--run-dir', RESULTS,
                           '--output', REPORTS)
                show_report(REPORTS)
            ''',
            ),
            md(
                'numerics-title',
                '### Проверить численные расхождения\n\nКороткая проверка FP32/BF16 на размерах основных моделей. Это диагностика без отбора ансамбля; её числа не являются оценкой качества. Выполняется после всех измерений скорости.',
            ),
            code(
                'numerics',
                '''
                NUMERICS = RESULTS / 'numerics.json'
                arguments = ['--device', DEVICE, '--output', NUMERICS]
                if QUICK_TEST:
                    arguments += ['--quick']
                run_script(ROOT, PYTHON, 'check_epoch_numerics.py', *arguments)
            ''',
            ),
        ]
        + archive_cells('tabpack-epoch-execution')
    )


WORKFLOWS = {
    'epoch': (
        'TabPack_epoch_study.ipynb',
        'Packed и последовательное обучение внутри эпохи',
        epoch_cells,
    ),
    'comparison': (
        'TabPack_comparison.ipynb',
        'Наша и авторская реализации: один отбор',
        comparison_cells,
    ),
    'comparison-colab': (
        'TabPack_comparison_Colab.ipynb',
        'Наша и авторская реализации: один отбор',
        comparison_cells,
    ),
    'full-comparison': (
        'TabPack_full_comparison.ipynb',
        'Наша и авторская реализации: три полных повтора',
        full_comparison_cells,
    ),
    'activation': (
        'TabPack_activation_study.ipynb',
        'Влияние ReLU, GELU и SiLU',
        lambda: variant_cells('activation'),
    ),
    'width': (
        'TabPack_width_study.ipynb',
        'Влияние ширины скрытых слоёв',
        lambda: variant_cells('width'),
    ),
    'architecture': (
        'TabPack_architecture_study.ipynb',
        'Дополнительные архитектурные гипотезы',
        architecture_cells,
    ),
    'tier3': ('TabPack_Tier3.ipynb', 'Число базовых моделей на California Housing', tier3_cells),
    'higgs': ('TabPack_Higgs.ipynb', 'Число базовых моделей на Higgs Small', higgs_cells),
}


# Stable filenames for links shared earlier. Frozen inputs stay in Git history
# and experiment archives, not as executable copies inside notebook cells.
LEGACY_NOTEBOOKS = {
    'TabPack_full_comparison_20261205.ipynb': 'full-comparison',
    'TabPack_full_comparison_20261206.ipynb': 'full-comparison',
    'TabPack_Higgs_additional.ipynb': 'higgs',
    'TabPack_Higgs_retry.ipynb': 'higgs',
}
HISTORICAL_COMMIT = 'efd26e32298224018e180a8bb708473cdbf1cea7'


def build(selected=None) -> list[Path]:
    bundle = build_bundle()
    outputs = []
    names = list(selected or WORKFLOWS)
    targets = [(WORKFLOWS[name][0], name) for name in names]
    targets += [(filename, name) for filename, name in LEGACY_NOTEBOOKS.items() if name in names]
    for filename, name in targets:
        _, title, experiment = WORKFLOWS[name]
        notebook = {
            'nbformat': 4,
            'nbformat_minor': 5,
            'metadata': {
                'accelerator': 'GPU',
                'colab': {'name': filename, 'provenance': [], 'gpuType': 'T4'},
                'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
                'language_info': {'name': 'python'},
            },
            'cells': [
                md(
                    'intro',
                    f'# TabPack: {title}\n\nКод обучения лежит в `src/` и `scripts/`; здесь виден порядок эксперимента.\nЧисла прошлых запусков не выдаются за результат нового выполнения.',
                )
            ]
            + common_cells(bundle)
            + experiment(),
        }
        if filename in LEGACY_NOTEBOOKS:
            historical = (
                f'https://github.com/MilordEv/rs-tabPack/blob/{HISTORICAL_COMMIT}'
                f'/notebooks/{filename}'
            )
            notebook['cells'].insert(
                1,
                md(
                    'previous-filename',
                    'Имя файла сохранено для прежних ссылок. Здесь текущий сценарий '
                    'с вызовами модулей; это не точный исходник исторического запуска. '
                    f'[Неизменённый старый ноутбук]({historical}) сохранён в Git history. '
                    'Исходники проверенных запусков также лежат в архивах результатов.',
                ),
            )
        output = ROOT / 'notebooks' / filename
        output.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
        )
        outputs.append(output)
        print(output)
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workflows', nargs='*', choices=list(WORKFLOWS))
    arguments = parser.parse_args()
    build(arguments.workflows or None)
