#!/usr/bin/env python3
"""Build a readable Colab notebook and a checksum-pinned, self-contained input ZIP."""
from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_NAME = 'tabpack-higgs-additional-input-20261130.zip'
FILES = (
    'src/higgs_experiment.py',
    'src/seminar_tabpack.py',
    'scripts/run_higgs.py',
    'scripts/run_colab_reproduction.py',
    'scripts/execute_higgs_additional.py',
    'scripts/verify_higgs_additional.py',
    'requirements.txt',
    'docs/HIGGS_ADDITIONAL_PROTOCOL.md',
    'vendor/SOURCE.json',
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_files() -> dict[str, bytes]:
    paths = {ROOT / name for name in FILES}
    for directory in ('vendor/tabpack', 'data/higgs'):
        paths.update(
            path
            for path in (ROOT / directory).rglob('*')
            if path.is_file()
            and '__pycache__' not in path.parts
            and '.git' not in path.parts
            and path.suffix != '.pyc'
        )
    if any(path.is_symlink() for path in paths):
        raise ValueError('Input files must not be symlinks')
    return {str(path.relative_to(ROOT)): path.read_bytes() for path in sorted(paths)}


def cell(kind: str, name: str, text: str) -> dict:
    if kind == 'code':
        compile(text, name, 'exec')
    result = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': text.splitlines(True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def build() -> None:
    sources = source_files()
    manifest = {name: sha256(contents) for name, contents in sources.items()}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    payload = {**sources, 'SOURCE_SHA256SUMS.json': manifest_bytes}
    destination = ROOT / 'results/archives' / INPUT_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Fixed timestamps and permissions make repeated builds byte-identical.
    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, contents in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, contents, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
    data = buffer.getvalue()
    if destination.exists() and destination.read_bytes() != data:
        raise FileExistsError(
            f'Existing input archive differs; preserve it and choose a new run label: {destination}'
        )
    destination.write_bytes(data)
    expected_sha = sha256(data)
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(payload)
        assert all(archive.read(name) == contents for name, contents in payload.items())
    setup = '''from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import PurePosixPath

if not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise RuntimeError('Для выбранных библиотек нужен Python 3.11–3.13.')
if subprocess.run(['nvidia-smi', '-L'], capture_output=True).returncode != 0:
    raise RuntimeError('Сначала подключите GPU в Colab: Среда выполнения → Сменить тип → T4.')
BASE = Path('/content') if Path('/content').is_dir() else Path.cwd()
SESSION = Path(tempfile.mkdtemp(prefix='tabpack_higgs_additional_', dir=BASE))
ENV = SESSION / 'venv'
PYTHON = ENV / 'bin/python'
venv.EnvBuilder(with_pip=False, system_site_packages=False).create(ENV)
pip = [sys.executable, '-m', 'pip', '--python', str(PYTHON)]
subprocess.run(pip + ['install', '-q', 'pip'], check=True)
subprocess.run(pip + ['install', '-q', 'torch==2.7.1', '--index-url',
                     'https://download.pytorch.org/whl/cu126'], check=True)
subprocess.run(pip + ['install', '-q', 'numpy==2.2.6', 'scikit-learn==1.6.1'], check=True)
check = """import torch, numpy, sklearn
assert torch.__version__.split('+')[0] == '2.7.1'
assert numpy.__version__ == '2.2.6' and sklearn.__version__ == '1.6.1'
assert torch.cuda.is_available()
assert 'T4' in torch.cuda.get_device_name(), 'Протокол требует T4; другое устройство фиксируется отдельным протоколом.'
print('GPU:', torch.cuda.get_device_name(), '| PyTorch:', torch.__version__)
"""
subprocess.run([str(PYTHON), '-c', check], check=True)
print('Изолированное окружение готово:', SESSION)
'''
    upload = (
        '''from google.colab import files

INPUT_NAME = __INPUT_NAME__
INPUT_SHA256 = __INPUT_SHA__
INPUT_BYTES = __INPUT_BYTES__
print('Загрузите один файл:', INPUT_NAME)
uploaded = files.upload()
if set(uploaded) != {INPUT_NAME}:
    raise ValueError('Нужен ровно указанный входной ZIP; ничего не распаковано.')
input_bytes = uploaded[INPUT_NAME]
if len(input_bytes) != INPUT_BYTES or hashlib.sha256(input_bytes).hexdigest() != INPUT_SHA256:
    raise ValueError('Размер или SHA-256 входного архива не совпал; ничего не распаковано.')
INPUT = SESSION / INPUT_NAME
INPUT.write_bytes(input_bytes)
del uploaded, input_bytes
WORK = SESSION / 'frozen_input'
if WORK.exists():
    raise FileExistsError('Этот вход уже распакован. Для нового запуска начните новую сессию.')

with zipfile.ZipFile(INPUT) as archive:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError('Повторяющиеся пути в ZIP')
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if (path.is_absolute() or '..' in path.parts or '\\\\' in info.filename
                or not path.parts or ':' in path.parts[0]
                or str(path) != info.filename or info.is_dir()
                or stat.S_ISLNK(info.external_attr >> 16)):
            raise ValueError('Небезопасный путь ZIP: ' + info.filename)
    if archive.testzip() is not None:
        raise ValueError('Ошибка ZIP CRC')
    hashes = json.loads(archive.read('SOURCE_SHA256SUMS.json'))
    if set(hashes) != set(names) - {'SOURCE_SHA256SUMS.json'}:
        raise ValueError('Манифест должен покрывать все входные файлы ровно один раз')
    for name, expected in hashes.items():
        if hashlib.sha256(archive.read(name)).hexdigest() != expected:
            raise ValueError('Не совпал hash: ' + name)
    WORK.mkdir()
    for name in names:
        target = WORK / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))
print('Проверены и распакованы', len(hashes), 'файлов:', WORK)
'''.replace(
            '__INPUT_NAME__', repr(INPUT_NAME)
        )
        .replace('__INPUT_SHA__', repr(expected_sha))
        .replace('__INPUT_BYTES__', str(len(data)))
    )
    config = '''# Явно задайте окно запуска в UTC. Даты не обновляются автоматически.
# Пример исходного часового блока: 09:55 UTC = 12:55 Москвы.
DEADLINE_UTC = '2026-11-30T09:55:00Z'
LATEST_FULL_START_UTC = '2026-11-30T09:10:00Z'

def parse_utc(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Укажите часовой пояс Z или +00:00 в обеих датах.')
    return parsed.astimezone(timezone.utc)

latest, deadline = map(parse_utc, (LATEST_FULL_START_UTC, DEADLINE_UTC))
if not datetime.now(timezone.utc) < latest < deadline:
    raise ValueError('Обновите обе даты: сейчас < последний старт < дедлайн.')
print('Последний старт полного блока:', latest)
print('Дедлайн:', deadline)
print('Протокол: N=16 → 64; main seed 10; evaluation seeds 1, 2, 3.')
'''
    launch = '''if 'process' in globals() and process.poll() is None:
    raise RuntimeError('Driver уже работает. Используйте ячейку мониторинга.')
if (WORK / 'higgs-driver-status.json').exists():
    raise RuntimeError('В этой папке уже есть попытка. Проверьте её статус; повторный driver запрещён.')
ARCHIVE = SESSION / 'tabpack-higgs-additional-20261130-verified.zip'
DRIVER_LOG = SESSION / 'driver.log'
command = [str(PYTHON), '-u', str(WORK / 'scripts/execute_higgs_additional.py'),
           '--deadline-utc', DEADLINE_UTC, '--latest-full-start-utc', LATEST_FULL_START_UTC,
           '--archive', str(ARCHIVE)]
with DRIVER_LOG.open('w') as output:
    process = subprocess.Popen(command, cwd=WORK, stdout=output, stderr=subprocess.STDOUT,
                               env={**os.environ, 'PYTHONUNBUFFERED': '1'})
print('Driver PID:', process.pid)
print('Логи:', DRIVER_LOG)
print('Обучение идёт в фоне. Следующая ячейка показывает состояние; её можно повторять.')
'''
    monitor = '''status_path = WORK / 'higgs-driver-status.json'
if status_path.exists():
    status = json.loads(status_path.read_text())
    print(json.dumps(status, indent=2, ensure_ascii=False))
    stage = status.get('stage')
    stage_log = WORK / ('higgs-' + stage + '.log') if stage else None
    if stage_log and stage_log.exists():
        print('\\nПоследние строки текущего этапа:')
        print('\\n'.join(stage_log.read_text(errors='replace').splitlines()[-12:]))
else:
    print('Driver ещё готовит окружение/манифест или завершился до первого этапа.')
print('\\nDriver log:')
print('\\n'.join(DRIVER_LOG.read_text(errors='replace').splitlines()[-8:]))
if 'process' in globals():
    print('Код завершения (None = работает):', process.poll())
'''
    download = '''# Только после полного GPU replay и создания проверенного архива.
status = json.loads((WORK / 'higgs-driver-status.json').read_text())
verification = json.loads((WORK / 'higgs-verification-cuda.json').read_text())
archive_record = json.loads((WORK / 'higgs-archive.json').read_text())
if status['status'] != 'verified' or verification['status'] != 'passed' or verification['predictors_verified'] != 6:
    raise RuntimeError('Полный блок ещё не прошёл проверку. Скачивание как готового результата запрещено.')
if ARCHIVE.stat().st_size != archive_record['bytes']:
    raise ValueError('Размер итогового архива изменился')
value = hashlib.sha256()
with ARCHIVE.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        value.update(block)
if value.hexdigest() != archive_record['sha256']:
    raise ValueError('SHA-256 итогового архива изменился')
with zipfile.ZipFile(ARCHIVE) as archive:
    if archive.testzip() is not None:
        raise ValueError('Ошибка CRC итогового архива')
print(json.dumps(archive_record, indent=2))
files.download(str(ARCHIVE))
print('После скачивания сохраните показанный SHA-256 и проверьте архив локально.')
'''
    cells = [
        cell(
            'markdown',
            'intro',
            '''# Higgs: дополнительная пара N=16 и N=64

Основная гипотеза проекта — влияние числа начальных кандидатов TabPack.
Этот блок добавляет **один независимый seed отбора 10**; после каждого отбора
проводятся три условных переобучения (seed 1, 2, 3). Они не являются тремя
независимыми отборами. Используется авторская реализация, полный Higgs Small,
одна T4, последовательное выполнение. Test не участвует в отборе.

Блокнот **подготовлен, но не выполнен**. Нужен сопутствующий ZIP
`tabpack-higgs-additional-input-20261130.zip`; он содержит код, данные и
протокол. Доступ к Google Диску и токены не требуются. Примерный ориентир —
36 минут чистого обучения плюс установка, проверки и сохранение; время нового
seed может отличаться. При истечении дедлайна частичный запуск не становится
завершённым исследованием.
''',
        ),
        cell(
            'markdown',
            'setup-title',
            '## 1. Подключить T4 и установить отдельное окружение\n\nВыберите **Среда выполнения → Сменить тип → T4 GPU**. Прямые зависимости закреплены; транзитивные версии запишутся в `pip-freeze.txt`.\n',
        ),
        cell('code', 'setup', setup),
        cell(
            'markdown',
            'upload-title',
            '## 2. Загрузить и проверить входной архив\n\nВыберите сопутствующий ZIP. Перед распаковкой проверяются закреплённые SHA-256 и размер, CRC, безопасные пути и полное покрытие манифестом. Для каждой попытки используется отдельная папка.\n',
        ),
        cell('code', 'upload', upload),
        cell(
            'markdown',
            'config-title',
            '## 3. Явно задать временное окно\n\nДля нового дня измените обе даты. Между последним стартом и дедлайном оставьте минимум 45–60 минут; установка выполняется до этого. Смена времени не меняет число seed или критерии остановки.\n',
        ),
        cell('code', 'configuration', config),
        cell(
            'markdown',
            'launch-title',
            '## 4. Запустить один блок\n\nDriver сначала выполняет технический smoke и replay, затем N=16, N=64 и проверку всех шести сохранённых predictors. При дедлайне незавершённый этап сохраняется как частичный. Одновременные GPU-задания не запускайте.\n',
        ),
        cell('code', 'launch', launch),
        cell(
            'markdown',
            'monitor-title',
            '## 5. Посмотреть состояние\n\nЯчейку можно выполнять повторно. `incomplete` означает незавершённый блок: изучите ошибку и журналы. `verified` вместе с итоговым `higgs-archive.json` означает готовность к скачиванию, а не сохранение вне Colab.\n',
        ),
        cell('code', 'monitor', monitor),
        cell(
            'markdown',
            'download-title',
            '## 6. Скачать только проверенный результат\n\nАрхив содержит точные исходники, данные, веса, предобработку, предсказания, журналы и проверки. Если браузер не скачивает файл, используйте панель **Файлы → меню ZIP → Скачать**. После переноса необходима независимая локальная проверка; до неё блок не закрыт.\n',
        ),
        cell('code', 'download', download),
    ]
    notebook = {
        'nbformat': 4,
        'nbformat_minor': 5,
        'metadata': {
            'accelerator': 'GPU',
            'colab': {'name': 'TabPack_Higgs_additional.ipynb', 'gpuType': 'T4', 'provenance': []},
            'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
            'language_info': {'name': 'python'},
        },
        'cells': cells,
    }
    notebook_path = ROOT / 'notebooks/TabPack_Higgs_additional.ipynb'
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    metadata = {
        'status': 'prepared_not_run',
        'archive': INPUT_NAME,
        'bytes': len(data),
        'sha256': expected_sha,
        'zip_entries': len(payload),
        'input_files': len(sources),
        'source_manifest_sha256': sha256(manifest_bytes),
        'source_commit': commit,
        'source_sha256': manifest,
        'notebook': str(notebook_path.relative_to(ROOT)),
        'notebook_sha256': sha256(notebook_path.read_bytes()),
        'note': 'Prepared input and notebook, not evidence of full GPU execution or final delivery.',
    }
    (ROOT / 'results/archives/higgs_additional_input_20261130.json').write_text(
        json.dumps(metadata, indent=2) + '\n'
    )
    print(
        json.dumps(
            {key: metadata[key] for key in ('status', 'archive', 'bytes', 'sha256', 'input_files')}
        )
    )


if __name__ == '__main__':
    build()
