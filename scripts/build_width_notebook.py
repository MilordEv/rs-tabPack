#!/usr/bin/env python3
"""Build the standalone notebook for the bounded ReLU width study."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    'src/seminar_tabpack.py', 'src/tabpack_own.py', 'src/own_training.py',
    'scripts/fetch_data.py', 'scripts/fetch_upstream.py',
    'scripts/run_colab_reproduction.py', 'scripts/run_comparison.py',
    'scripts/run_width_study.py', 'scripts/verify_width_study.py',
    'scripts/summarize_width_study.py', 'docs/WIDTH_PROTOCOL.md',
    'requirements.txt',
)


def markdown(text, name):
    return {'cell_type': 'markdown', 'id': name, 'metadata': {}, 'source': text.splitlines(True)}


def code(text, name, *, hidden=False):
    compile(text, name, 'exec')
    metadata = {'jupyter': {'source_hidden': True}, 'collapsed': True} if hidden else {}
    return {'cell_type': 'code', 'id': name, 'metadata': metadata,
            'source': text.splitlines(True), 'execution_count': None, 'outputs': []}


def embed_sources():
    """Keep readable exact source literals; the notebook needs no project upload."""
    result = '# Точные исходники включены в ноутбук. Эту служебную ячейку можно свернуть.\n'
    for name in SOURCE_FILES:
        contents = (ROOT / name).read_text(encoding='utf-8')
        delimiter = "'''" if "'''" not in contents else '"""' if '"""' not in contents else None
        literal = 'r' + delimiter + contents + delimiter if delimiter else repr(contents)
        result += f'\n# {name}\ncontent = {literal}\n'
        result += f'target = WORK / {name!r}\n'
        result += 'target.parent.mkdir(parents=True, exist_ok=True)\n'
        result += 'target.write_text(content, encoding="utf-8")\n'
    return result + '''
subprocess.run([str(PYTHON), str(WORK / 'scripts/fetch_upstream.py')], check=True)
subprocess.run([str(PYTHON), str(WORK / 'scripts/fetch_data.py')], check=True)
print('Код и исходные разбиения California загружены и проверены по контрольным суммам.')
'''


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

WORK = (Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'tabpack_width_study'
WORK.mkdir(parents=True, exist_ok=True)
if not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise RuntimeError('Нужен Python 3.11–3.13 для выбранных версий библиотек.')
os.environ.setdefault('MPLCONFIGDIR', str(WORK / '.matplotlib'))
UPSTREAM = __UPSTREAM__
DATA = __DATA__
(WORK / 'vendor').mkdir(exist_ok=True)
(WORK / 'vendor/SOURCE.json').write_text(json.dumps(UPSTREAM, indent=2))
(WORK / 'data/california').mkdir(parents=True, exist_ok=True)
(WORK / 'data/california/SOURCE.json').write_text(json.dumps(DATA, indent=2))

ENV = WORK / '.venv'
PYTHON = ENV / 'bin/python'
if not PYTHON.is_file():
    # В Colab может отсутствовать ensurepip: окружение заполняет pip основного Python.
    venv.EnvBuilder(with_pip=False, system_site_packages=False).create(ENV)
expected = {'torch': '2.7.1', 'numpy': '2.2.6', 'scikit-learn': '1.6.1', 'matplotlib': '3.11.2'}
version_check = "from importlib.metadata import version; expected = " + repr(expected) + "; assert all(version(k).split('+')[0] == v for k, v in expected.items())"
ready = subprocess.run([str(PYTHON), '-c', version_check], capture_output=True).returncode == 0
if not ready:
    if os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Подготовьте библиотеки и данные на головном узле до запуска на GPU-узле без интернета.')
    pip = [sys.executable, '-m', 'pip', '--python', str(PYTHON)]
    subprocess.run(pip + ['install', '-q', 'pip'], check=True)
    torch_install = pip + ['install', '-q', 'torch==2.7.1']
    if sys.platform == 'linux':
        torch_install += ['--index-url', 'https://download.pytorch.org/whl/cu126']
    subprocess.run(torch_install, check=True)
    subprocess.run(pip + ['install', '-q', 'numpy==2.2.6', 'scikit-learn==1.6.1', 'matplotlib==3.11.2'], check=True)
print('Окружение готово. Перезапускать ядро не нужно.')
'''.replace('__UPSTREAM__', repr(upstream)).replace('__DATA__', repr(data))
    settings = '''QUICK_TEST = False  # True — только техническая проверка, не результат исследования.
SELECTION_SEEDS = [10, 20, 30]
N_MODELS = 16
RUN_NAME = 'width-16-seeds-10-20-30'  # Для изменённого протокола выберите новое имя.

RESULTS = WORK / 'results/width' / ('smoke-' + RUN_NAME if QUICK_TEST else RUN_NAME)
REPORTS = WORK / 'reports/width' / RESULTS.name
DEVICE = 'cpu' if QUICK_TEST else 'cuda'
print('Режим:', 'SMOKE' if QUICK_TEST else 'Полный: 9 обучений, три сопоставляемых seed')
print('Каталог результатов:', RESULTS)
'''
    launch = '''command = [str(PYTHON), '-u', str(WORK / 'scripts/run_width_study.py'),
           '--device', DEVICE, '--run-dir', str(RESULTS), '--n-models', str(N_MODELS),
           '--seeds', *map(str, SELECTION_SEEDS)]
if QUICK_TEST:
    command += ['--quick']
subprocess.run(command, cwd=WORK, check=True)
'''
    report = '''verification = RESULTS / f'verification-{DEVICE}.json'
subprocess.run([str(PYTHON), str(WORK / 'scripts/verify_width_study.py'),
                '--run-dir', str(RESULTS), '--data-root', str(WORK / 'data/california'),
                '--device', DEVICE, '--output', str(verification)], cwd=WORK, check=True)
subprocess.run([str(PYTHON), str(WORK / 'scripts/summarize_width_study.py'),
                '--run-dir', str(RESULTS), '--output-dir', str(REPORTS)], cwd=WORK, check=True)

from IPython.display import display, Markdown, Image
report_text = (REPORTS / 'report.md').read_text()
display(Markdown(report_text))
for figure in sorted(REPORTS.glob('*.png')):
    display(Image(filename=str(figure)))
'''
    archive = '''import zipfile

verification_record = json.loads(verification.read_text())
assert verification_record['status'] == 'passed', 'Сначала должна пройти проверка моделей'
assert (REPORTS / 'report.md').is_file(), 'Сначала сформируйте отчёт'

# Сохраняем модели, точные исходники, окружение, предсказания и исходные данные.
# Распаковка такого архива должна идти в отдельный каталог, а не поверх репозитория.
ARCHIVE = WORK / (RESULTS.name + '-complete.zip')
folders = [RESULTS, REPORTS, WORK / 'data/california', WORK / 'src', WORK / 'scripts']
files_to_archive = {path for folder in folders for path in folder.rglob('*')
                    if path.is_file() and '__pycache__' not in path.parts}
files_to_archive.update([WORK / 'vendor/SOURCE.json', WORK / 'requirements.txt',
                         WORK / 'docs/WIDTH_PROTOCOL.md'])
with zipfile.ZipFile(ARCHIVE, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(files_to_archive):
        archive.write(path, path.relative_to(WORK))
with zipfile.ZipFile(ARCHIVE) as archive:
    assert archive.testzip() is None, 'Нарушена целостность ZIP'
manifest = {'file': ARCHIVE.name, 'bytes': ARCHIVE.stat().st_size,
            'sha256': hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            'run_directory': str(RESULTS.relative_to(WORK)),
            'verification': verification_record['status']}
ARCHIVE.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\\n')
print(json.dumps(manifest, indent=2))
try:
    from google.colab import files
except ImportError:
    print('Архив:', ARCHIVE)
else:
    files.download(str(ARCHIVE))
'''
    notebook = {
        'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {
            'accelerator': 'GPU',
            'colab': {'name': 'TabPack_width_study.ipynb', 'provenance': [], 'gpuType': 'T4'},
            'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
            'language_info': {'name': 'python'},
        },
        'cells': [
            markdown('''# TabPack: ширина 256, 384 и 512 на California Housing

Отдельный блок архитектурного расширения: меняем только ширину скрытых слоёв ReLU MLP в нашей реализации, запускаем три полных отбора на вариант. Всего девять обучений; дополнительных переобучений выбранного ансамбля нет. В Colab выберите T4 GPU. Нужен Python 3.11–3.13; дополнительные файлы загружать не требуется.
''', 'intro'),
            markdown('''## 1. Окружение и данные

Библиотеки ставятся в отдельное окружение. Исходные train/validation/test разбиения и закреплённый авторский пакет загружаются с проверкой контрольных сумм. Авторский пакет нужен общим вспомогательным функциям; все девять отборов выполняются нашей реализацией. Служебная ячейка содержит точные исходники и может быть свёрнута.
''', 'setup-title'),
            code(setup, 'setup'),
            code(embed_sources(), 'implementation', hidden=True),
            markdown('''## 2. Протокол

16 кандидатов, ReLU; общая предобработка fit только на train. Для каждого seed `[10, 20, 30]` ширины 256/384/512 получают общий пул гиперпараметров. Размеры тензоров и начальные параметры различаются; одинаковый seed не означает одинаковую инициализацию или RNG-траекторию. Test не участвует в отборе. Базовый вариант ширины 384 также обучается заново в этом блоке.

Порядок: seed 10 — 256/384/512, seed 20 — 384/512/256, seed 30 — 512/256/384. Метрики: RMSE, время, память, размер ансамбля и разнообразие ошибок выбранных checkpoint. Три независимых отбора не дают доказательства статистического превосходства. Полный протокол сохранён в `docs/WIDTH_PROTOCOL.md`.

`QUICK_TEST=True` использует сокращённые данные, два кандидата каждой из трёх настоящих ширин и две эпохи; это проверка программы. В полном режиме искусственного ограничения эпох нет. При изменении кода или условий выберите новое `RUN_NAME`, чтобы не смешать результаты.
''', 'protocol-title'),
            code(settings, 'settings'),
            markdown('''## 3. Обучение и отбор

Запуски идут последовательно на одной GPU; повторный запуск ячейки переиспользует только завершённые этапы с правильными контрольными суммами. Время включает обучение, перенос train/validation, создание predictor и журнал прогресса; предобработка, последующая сериализация и диагностики измеряются вне этого интервала.
''', 'run-title'),
            code(launch, 'training'),
            markdown('''## 4. Проверка и отчёт

Сначала заново получаем validation/test предсказания из сохранённых моделей и проверяем контрольные суммы, метрики и общий пул гиперпараметров. Затем строим таблицы и графики. Разнообразие измеряется среди выбранных checkpoint, а не всех 16 исходных кандидатов; несколько checkpoint могут принадлежать одной исходной модели.
''', 'report-title'),
            code(report, 'report'),
            markdown('''## 5. Сохранить результаты

Архив включает веса, предобработку, контрольные суммы, точные исходники, исходные данные и отчёт. После скачивания сверяйте показанный SHA-256. Сохраните архив вне временной среды до отключения Colab. Если скачивание во встроенном браузере не работает, откройте блокнот в обычном Chrome и скачайте созданный ZIP через панель **Файлы → меню файла → Скачать**. Подключать Google Диск не нужно.

Predictor и предобработка сериализованы через pickle: открывайте только доверенные артефакты собственного проекта. На локальной машине распакуйте архив отдельно, затем выполните `scripts/verify_width_study.py --run-dir <каталог запуска> --data-root data/california --device cpu` из распакованной папки.
''', 'archive-title'),
            code(archive, 'archive'),
        ],
    }
    output = ROOT / 'notebooks/TabPack_width_study.ipynb'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    build()
