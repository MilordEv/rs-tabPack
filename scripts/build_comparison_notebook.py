#!/usr/bin/env python3
"""Create a standalone notebook for Colab or a Linux GPU server."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text, name):
    return {'cell_type': 'markdown', 'id': name, 'metadata': {}, 'source': text.splitlines(True)}


def code(text, name):
    compile(text, name, 'exec')
    return {'cell_type': 'code', 'id': name, 'metadata': {}, 'source': text.splitlines(True),
            'execution_count': None, 'outputs': []}


def build():
    upstream = json.loads((ROOT / 'vendor/SOURCE.json').read_text())
    data = json.loads((ROOT / 'data/california/SOURCE.json').read_text())
    setup = '''from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import venv
from urllib.request import Request, urlopen

QUICK_TEST = False  # True — короткая проверка всех этапов на небольших данных.
PAPER_MODE = False  # True: 64 модели и 10 повторных обучений; по умолчанию 16 и 3.
RUN_ABLATIONS = False  # True — дополнительно проверить гипотезы.
N_MODELS = 16
N_SEEDS = 3

WORK = (Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'tabpack_comparison'
WORK.mkdir(parents=True, exist_ok=True)
if not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise RuntimeError('Для выбранных библиотек нужен Python 3.11–3.13.')
UPSTREAM = __UPSTREAM__
DATA = __DATA__
'''.replace('__UPSTREAM__', repr(upstream)).replace('__DATA__', repr(data))
    setup += '''
(WORK / 'vendor').mkdir(exist_ok=True)
(WORK / 'vendor/SOURCE.json').write_text(json.dumps(UPSTREAM, indent=2))
(WORK / 'data/california').mkdir(parents=True, exist_ok=True)
(WORK / 'data/california/SOURCE.json').write_text(json.dumps(DATA, indent=2))
ENV = WORK / '.venv'
PYTHON = ENV / 'bin/python'
if not PYTHON.is_file():
    venv.EnvBuilder(with_pip=False, system_site_packages=False).create(ENV)
version_check = """from importlib.metadata import version
expected = {'torch': '2.7.1', 'numpy': '2.2.6', 'scikit-learn': '1.6.1'}
assert all(version(name).split('+')[0] == wanted for name, wanted in expected.items())
"""
ready = subprocess.run([str(PYTHON), '-c', version_check], capture_output=True).returncode == 0
if not ready:
    if os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Сначала выполните разделы 1 и 2 на головном узле: на GPU-узлах ВШЭ нет интернета.')
    # Colab may omit ensurepip; the host pip can populate a pip-less venv.
    pip_command = [sys.executable, '-m', 'pip', '--python', str(PYTHON)]
    subprocess.run(pip_command + ['install', '--disable-pip-version-check', '-q', 'pip'], check=True)
    torch_command = pip_command + ['install', '--disable-pip-version-check', '-q', 'torch==2.7.1']
    if sys.platform == 'linux':
        torch_command += ['--index-url', 'https://download.pytorch.org/whl/cu126']
    print('Установка библиотек; в первый раз потребуется несколько минут.')
    subprocess.run(torch_command, check=True)
    subprocess.run([str(PYTHON), '-m', 'pip', 'install', '--disable-pip-version-check', '-q',
                    'numpy==2.2.6', 'scikit-learn==1.6.1'], check=True)
print('Окружение готово. Перезапуск ядра не нужен.')
'''
    source_names = [
        'src/seminar_tabpack.py', 'src/tabpack_own.py', 'src/own_training.py',
        'scripts/fetch_data.py', 'scripts/fetch_upstream.py',
        'scripts/run_colab_reproduction.py', 'scripts/run_comparison.py', 'scripts/verify_comparison.py', 'requirements.txt',
    ]
    implementation = '# Код эксперимента включён в этот ноутбук целиком.\n'
    for filename in source_names:
        contents = (ROOT / filename).read_text()
        delimiter = "'''" if "'''" not in contents else '"""' if '"""' not in contents else None
        literal = 'r' + delimiter + contents + delimiter if delimiter else repr(contents)
        implementation += f'\n# {filename}\ncontent = {literal}\n'
        implementation += f'target = WORK / {filename!r}\n'
        implementation += 'target.parent.mkdir(parents=True, exist_ok=True)\ntarget.write_text(content, encoding="utf-8")\n'
    implementation += '''
subprocess.run([str(PYTHON), str(WORK / 'scripts/fetch_upstream.py')], check=True)
subprocess.run([str(PYTHON), str(WORK / 'scripts/fetch_data.py')], check=True)
print('Авторский код и исходные разбиения California Housing загружены.')
'''
    launch = '''command = [str(PYTHON), '-u', str(WORK / 'scripts/run_comparison.py'),
           '--suite', 'all' if RUN_ABLATIONS else 'reproduction',
           '--n-models', str(N_MODELS), '--seeds', str(N_SEEDS)]
if QUICK_TEST:
    command += ['--quick', '--device', 'auto']
else:
    command += ['--device', 'cuda']
if PAPER_MODE and not QUICK_TEST:
    command += ['--paper']
subprocess.run(command, check=True)
'''
    display = '''
latest = json.loads((WORK / 'results/comparison/latest.json').read_text())
RESULTS = Path(latest['run_dir'])
subprocess.run([str(PYTHON), str(WORK / 'scripts/verify_comparison.py'),
                '--run-dir', str(RESULTS), '--device', 'cpu' if QUICK_TEST else 'cuda'], check=True)
report_text = (RESULTS / 'report.md').read_text()
try:
    from IPython.display import display, Markdown
except ImportError:
    print(report_text)
else:
    display(Markdown(report_text))
'''
    download = '''import shutil

archive = shutil.make_archive(str(RESULTS), 'zip', RESULTS)
try:
    from google.colab import files
except ImportError:
    print('Архив результатов:', archive)
else:
    files.download(archive)
'''
    notebook = {
        'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'accelerator': 'GPU', 'colab': {'name': 'TabPack_comparison.ipynb', 'provenance': [], 'gpuType': 'T4'},
                     'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}, 'language_info': {'name': 'python'}},
        'cells': [
            md('''# Своя реализация TabPack: качество, скорость и гипотезы

В Colab выберите GPU и нажмите «Выполнить все». На кластере ВШЭ сначала выполните Python-код разделов 1 и 2 из терминала головного узла, затем запустите весь ноутбук на выделенном GPU-узле из той же папки. Нужен Python 3.11–3.13. После подготовки интернет не требуется.

Сравниваем нашу независимую реализацию и авторский код на одних данных, начальных настройках и видеокарте. По умолчанию используем 16 исходных моделей и три повторных обучения выбранных конфигураций. Это ограниченное сравнение двух реализаций. `PAPER_MODE=True` отдельно включает 64 кандидата и десять повторных обучений; совпадение всего протокола статьи этим не устанавливается.

`RUN_ABLATIONS` добавляет проверки функций активации, ширины слоёв и одиночной сети сопоставимого размера. Они занимают дополнительное время. [Статья](https://proceedings.mlr.press/v306/gorishniy26a.html).
''', 'intro'),
            md('## 1. Настройки и библиотеки\n\nВерсии библиотек устанавливаются в отдельное окружение. `QUICK_TEST` нужен только для проверки программы: его числа нельзя сравнивать с качеством статьи.\n', 'setup-title'),
            code(setup, 'setup'),
            md('## 2. Код и данные\n\nСобственная архитектура, оптимизатор, обучение и выбор ансамбля включены в ноутбук. Авторский пакет скачивается отдельно для сравнения. Исходные выборки и их контрольные суммы сохраняются.\n', 'code-title'),
            code(implementation, 'implementation'),
            md('''## 3. Провести эксперимент

Для каждой реализации сначала выбираем ансамбль, затем повторно обучаем выбранные конфигурации с одинаковыми номерами seed. Реализации по-разному используют генераторы случайных чисел, поэтому начальные веса и порядок батчей не совпадают. Время измеряется на одном устройстве после его прогрева; отдельно измеряется выдача прогнозов. Подготовка данных и запись файлов во время обучения не включаются.

Сохраняются веса предикторов, предобработка, точные исходники, окружение и SHA-256 манифесты этапов. Повторное выполнение использует завершённые этапы после проверки манифестов. Результат относится к одному отбору на реализацию и не доказывает статистическую эквивалентность. Тестовые ответы не участвуют в выборе моделей.
''', 'train-title'),
            code(launch, 'training'),
            md('## 4. Результаты\n\nТаблица показывает качество, время и число параметров. Близость к статье или преимущество нашей реализации определяются полученными числами, а не заложены в программу.\n', 'report-title'),
            code(display, 'report'),
            md('## 5. Скачать результаты\n\nВ архиве будут отчёт, таблицы, прогнозы, веса, предобработка, исходники, окружение, контрольные суммы и журналы. Предикторы сериализованы через pickle: загружайте только собственные доверенные артефакты. В Colab начнётся скачивание; на кластере появится путь к архиву.\n', 'export-title'),
            code(download, 'export'),
        ],
    }
    output = ROOT / 'notebooks/TabPack_comparison.ipynb'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n')
    print(output)
    colab = json.loads(json.dumps(notebook))
    colab_name = 'TabPack_comparison_Colab.ipynb'
    colab['metadata']['colab']['name'] = colab_name
    heading, _, description = ''.join(colab['cells'][0]['source']).split('\n\n', 2)
    colab['cells'][0]['source'] = (
        heading + '\n\n'
        'Загрузите ноутбук в Google Colab, выберите T4 GPU в настройках среды '
        'и нажмите «Выполнить все». Дополнительные файлы не нужны: '
        'ноутбук сам установит библиотеки, загрузит код и данные.\n\n'
        + description
    ).splitlines(True)
    colab_output = output.with_name(colab_name)
    colab_output.write_text(json.dumps(colab, ensure_ascii=False, indent=2) + '\n')
    print(colab_output)


if __name__ == '__main__':
    build()
