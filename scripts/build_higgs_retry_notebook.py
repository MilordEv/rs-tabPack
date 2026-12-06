"""Prepare a fresh attempt without changing the frozen Higgs training inputs."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def build():
    template = ROOT / 'notebooks/TabPack_Higgs_additional.ipynb'
    notebook = json.loads(template.read_text())
    replacements = {
        'config-title': '''## 3. Зафиксировать новое часовое окно

Это повтор прерванной попытки с тем же main seed 10, а не новый независимый
seed. Исходная попытка остаётся в истории. Данные, исходники и правила обучения
не меняются. Новое окно фиксируется один раз после установки и проверки входа.
Если Colab снова отключится, наличие завершённой пары нельзя предполагать.
''',
        'configuration': '''from datetime import timedelta

# Один час после подготовки, включая smoke, обучение, replay и упаковку.
# Повторное выполнение ячейки не продлевает уже зафиксированный дедлайн.
DECISION_PATH = WORK / 'higgs-launch-decision.json'
if DECISION_PATH.exists():
    decision = json.loads(DECISION_PATH.read_text())
else:
    started = datetime.now(timezone.utc)
    decision = {
        'recorded_utc': started.isoformat(),
        'deadline_utc': (started + timedelta(minutes=60)).isoformat(),
        'actual_latest_full_start_utc': (started + timedelta(minutes=5)).isoformat(),
        'input_sha256': INPUT_SHA256,
        'attempt_kind': 'retry_same_main_seed_10',
        'reason': 'Previous runtime became inaccessible after a Colab GPU quota refusal.',
        'scientific_protocol_changed': False,
    }
    with DECISION_PATH.open('x') as stream:
        json.dump(decision, stream, indent=2)
DEADLINE_UTC = decision['deadline_utc']
LATEST_FULL_START_UTC = decision['actual_latest_full_start_utc']
latest = datetime.fromisoformat(LATEST_FULL_START_UTC)
deadline = datetime.fromisoformat(DEADLINE_UTC)
if not datetime.now(timezone.utc) < latest < deadline:
    raise RuntimeError('Окно истекло. Сохраните эту попытку; не продлевайте её после просмотра результатов.')
print(json.dumps(decision, ensure_ascii=False, indent=2))
''',
    }
    for cell in notebook['cells']:
        if cell['id'] == 'upload':
            # The Files panel uses the standard browser chooser when the
            # embedded files.upload widget is unavailable. All checks below
            # remain identical to the frozen input notebook.
            source = ''.join(cell['source'])
            source = source.replace(
                "print('Загрузите один файл:', INPUT_NAME)\nuploaded = files.upload()\n"
                "if set(uploaded) != {INPUT_NAME}:\n"
                "    raise ValueError('Нужен ровно указанный входной ZIP; ничего не распаковано.')\n"
                "input_bytes = uploaded[INPUT_NAME]",
                "panel_upload = Path('/content') / INPUT_NAME\n"
                "if panel_upload.is_file():\n"
                "    input_bytes = panel_upload.read_bytes()\n"
                "else:\n"
                "    print('Загрузите один файл:', INPUT_NAME)\n"
                "    uploaded = files.upload()\n"
                "    if set(uploaded) != {INPUT_NAME}:\n"
                "        raise ValueError('Нужен ровно указанный входной ZIP; ничего не распаковано.')\n"
                "    input_bytes = uploaded[INPUT_NAME]\n"
                "    del uploaded",
            ).replace('del uploaded, input_bytes', 'del input_bytes')
            cell['source'] = source.splitlines(True)
        if cell['id'] == 'upload-title':
            cell['source'] += [
                '\nЕсли встроенный выбор файла не работает, загрузите ZIP через '
                '**Файлы → Загрузить в сессионное хранилище** до выполнения '
                'ячейки. Она проверит тот же архив из `/content`.\n'
            ]
        if cell['id'] in replacements:
            cell['source'] = replacements[cell['id']].splitlines(True)
        if cell['id'] == 'intro':
            cell['source'] += [
                '\nПовтор после недоступности GPU: исходный запуск не считается завершённым.\n'
            ]
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
            compile(''.join(cell['source']), cell['id'], 'exec')
    output = ROOT / 'notebooks/TabPack_Higgs_retry.ipynb'
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
    print(output)


if __name__ == '__main__':
    build()
