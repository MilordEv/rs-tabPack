"""Small, dependency-free helpers used by the experiment notebooks.

Training and selection stay in the existing runners. These helpers only prepare
an isolated Python environment, invoke a script, and preserve its artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import venv
import zipfile


def open_project(project: Path | None, archive: Path | None, expected_sha: str) -> Path:
    """Use a checkout, or validate and extract the uploaded source bundle."""
    import stat
    import tempfile
    from pathlib import PurePosixPath

    if project is not None:
        return project.resolve()
    if archive is None or not archive.is_file():
        raise FileNotFoundError('Загрузите tabpack-notebook-code.zip через панель «Файлы».')
    if file_sha256(archive) != expected_sha:
        raise ValueError('ZIP и ноутбук из разных сборок.')
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        hashes = json.loads(source.read('SOURCE_SHA256SUMS.json'))
        if len(names) != len(set(names)) or set(names) != {*hashes, 'SOURCE_SHA256SUMS.json'}:
            raise ValueError('Неверный список файлов в ZIP.')
        for entry in source.infolist():
            path = PurePosixPath(entry.filename)
            if (
                path.is_absolute()
                or '..' in path.parts
                or '\\' in entry.filename
                or str(path) != entry.filename
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
            ):
                raise ValueError('Небезопасный путь в ZIP: ' + entry.filename)
        for name, digest in hashes.items():
            if hashlib.sha256(source.read(name)).hexdigest() != digest:
                raise ValueError('Не совпал SHA-256: ' + name)
        if source.testzip() is not None:
            raise ValueError('Ошибка CRC архива.')
        root = Path(tempfile.mkdtemp(prefix='tabpack-code-', dir=archive.parent))
        source.extractall(root)
    return root


VERSIONS = {
    'torch': '2.7.1',
    'numpy': '2.2.6',
    'scikit-learn': '1.6.1',
    'matplotlib': '3.11.2',
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_environment(project: Path) -> Path:
    """Install the recorded library versions without changing the notebook kernel."""
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError('Для закреплённых библиотек нужен Python 3.11–3.13.')
    python = project / '.notebook-venv/bin/python'
    if not python.is_file():
        venv.EnvBuilder(with_pip=False).create(python.parents[1])
    check = (
        'from importlib.metadata import version; '
        f'expected = {VERSIONS!r}; '
        'assert all(version(k).split("+")[0] == v for k, v in expected.items())'
    )
    if subprocess.run([str(python), '-c', check], capture_output=True).returncode == 0:
        return python
    if os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Подготовьте окружение и данные на головном узле до GPU allocation.')
    pip = [sys.executable, '-m', 'pip', '--python', str(python)]
    subprocess.run([*pip, 'install', '-q', 'pip'], check=True)
    torch_install = [*pip, 'install', '-q', f'torch=={VERSIONS["torch"]}']
    if sys.platform == 'linux':
        torch_install += ['--index-url', 'https://download.pytorch.org/whl/cu126']
    subprocess.run(torch_install, check=True)
    packages = [f'{name}=={version}' for name, version in VERSIONS.items() if name != 'torch']
    subprocess.run([*pip, 'install', '-q', *packages], check=True)
    subprocess.run([str(python), '-c', check], check=True)
    return python


def run_script(project: Path, python: Path, name: str, *arguments) -> None:
    """Run one visible workflow step; propagate failures and stream its output."""
    script = project / 'scripts' / name
    if not script.is_file():
        raise FileNotFoundError(script)
    # Colab's inline backend is unavailable inside the isolated environment.
    environment = {
        **os.environ,
        'MPLCONFIGDIR': str(project / '.matplotlib'),
        'MPLBACKEND': 'Agg',
    }
    subprocess.run(
        [str(python), '-u', str(script), *map(str, arguments)],
        cwd=project,
        env=environment,
        check=True,
    )


def run_full_repeat(
    project: Path,
    python: Path,
    series: Path,
    main_seed: int,
    method_order: str,
    *,
    n_models: int,
    n_retrainings: int,
    device: str,
) -> Path:
    """Run one selection pair, replay all six predictors, and export the pair."""
    run = series / f'main-{main_seed}'
    run_script(
        project,
        python,
        'run_comparison.py',
        '--suite',
        'reproduction',
        '--device',
        device,
        '--n-models',
        n_models,
        '--seeds',
        n_retrainings,
        '--main-seed',
        main_seed,
        '--eval-seed-offset',
        main_seed,
        '--method-order',
        method_order,
        '--output',
        run,
    )
    run_script(project, python, 'verify_comparison.py', '--run-dir', run, '--device', device)
    archive = project / 'exports' / f'{series.name}-main-{main_seed}.zip'
    export_full_repeat(run, archive)
    download(archive)
    return run


def show_report(directory: Path) -> None:
    from IPython.display import Image, Markdown, display

    display(Markdown((directory / 'report.md').read_text(encoding='utf-8')))
    for figure in sorted(directory.glob('*.png')):
        display(Image(filename=str(figure)))


def show_csv(path: Path) -> list[dict]:
    """Display a small CSV table without adding pandas to training dependencies."""
    import csv
    import html
    from IPython.display import HTML, display

    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        columns = reader.fieldnames or []
    header = ''.join(f'<th>{html.escape(name)}</th>' for name in columns)
    body = ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(str(row[name]))}</td>' for name in columns) + '</tr>'
        for row in rows
    )
    display(HTML(f'<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'))
    return rows


def export_results(project: Path, folders: list[Path], archive: Path) -> Path:
    """Save the selected folders, preserving their paths relative to the project."""
    paths = {
        path
        for folder in folders
        for path in folder.rglob('*')
        if path.is_file() and '__pycache__' not in path.parts
    }
    requirements = project / 'requirements.txt'
    if requirements.is_file():
        paths.add(requirements)
    if not paths:
        raise ValueError('Нет результатов для сохранения.')
    if any(
        path.is_symlink() or not path.resolve().is_relative_to(project.resolve()) for path in paths
    ):
        raise ValueError('Архив содержит внешний путь или символическую ссылку.')
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Never silently replace a previously downloaded research artifact.
    if archive.exists():
        raise FileExistsError(f'Архив уже существует: {archive}. Выберите другое имя.')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
        for path in sorted(paths):
            output.write(path, path.relative_to(project))
    with zipfile.ZipFile(archive) as saved:
        if saved.testzip() is not None:
            raise ValueError('Ошибка CRC архива.')
    record = {'file': archive.name, 'bytes': archive.stat().st_size, 'sha256': file_sha256(archive)}
    archive.with_suffix('.manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))
    return archive


def export_full_repeat(run: Path, archive: Path) -> Path:
    """Use the one-repeat ZIP layout accepted by import_full_comparison.py."""
    if archive.exists():
        raise FileExistsError(f'Архив уже существует: {archive}. Выберите другое имя.')
    verification = read_json(run / 'verification.json')
    if verification['status'] != 'passed' or verification['prediction_files_checked'] != 6:
        raise ValueError('Сначала должен пройти replay всех шести predictors.')
    manifest = {
        str(path.relative_to(run)): file_sha256(path)
        for path in sorted(run.rglob('*'))
        if path.is_file() and path.name != 'SHA256.json'
    }
    (run / 'SHA256.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return export_results(run.parent, [run], archive)


def download(archive: Path) -> None:
    if not archive.is_file():
        raise FileNotFoundError(archive)
    print('Сохраните архив вне временной среды:', archive)
    try:
        from google.colab import files
    except ImportError:
        return
    files.download(str(archive))


def fresh_project(project: Path, parent: Path) -> Path:
    """Give workflows with fingerprint-based output paths their own source root."""
    import shutil
    import tempfile

    parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix='tabpack-', dir=parent))
    for folder in ('src', 'scripts', 'tests', 'vendor', 'data', 'docs'):
        shutil.copytree(
            project / folder,
            workspace / folder,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'),
        )
    shutil.copy2(project / 'requirements.txt', workspace / 'requirements.txt')
    return workspace
