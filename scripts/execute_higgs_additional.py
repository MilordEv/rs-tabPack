#!/usr/bin/env python3
"""Run one bounded additional Higgs pair from a frozen, isolated input root."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def now() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Use a timezone-qualified UTC deadline')
    return parsed.astimezone(timezone.utc)


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + '\n')


def frozen_inputs() -> list[Path]:
    paths = []
    for name in ('src', 'scripts', 'vendor', 'data/higgs'):
        paths.extend(
            path
            for path in (ROOT / name).rglob('*')
            if path.is_file()
            and '__pycache__' not in path.parts
            and '.git' not in path.parts
            and path.suffix != '.pyc'
        )
    paths.extend(ROOT / name for name in ('requirements.txt', 'docs/HIGGS_ADDITIONAL_PROTOCOL.md'))
    if any(path.is_symlink() for path in paths):
        raise ValueError('Frozen inputs must not contain symlinks')
    return sorted(set(paths))


def run_stage(name: str, command: list[str], deadline: datetime, status: dict) -> None:
    if now() >= deadline:
        raise TimeoutError(f'Deadline reached before {name}')
    status['stage'] = name
    status['updated_utc'] = now().isoformat()
    save_json(ROOT / 'higgs-driver-status.json', status)
    print(f'[{now().isoformat()}] {name}', flush=True)
    log_path = ROOT / f'higgs-{name}.log'
    started = time.perf_counter()
    with log_path.open('w') as output:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**os.environ, 'PYTHONUNBUFFERED': '1'},
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                if now() >= deadline:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise TimeoutError(f'Deadline interrupted {name}; partial attempts preserved')
                time.sleep(2)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        if process.returncode:
            raise RuntimeError(
                f'{name} failed with exit {process.returncode}; inspect {log_path.name}'
            )
    status['completed_stages'].append(
        {
            'name': name,
            'seconds': time.perf_counter() - started,
            'command': command,
            'log': log_path.name,
        }
    )
    save_json(ROOT / 'higgs-driver-status.json', status)


def package_archive(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f'Refusing to replace archive: {output}')
    output = output.resolve()
    inputs = frozen_inputs()
    inputs.extend(
        path
        for path in (ROOT / 'results/higgs-runs').rglob('*')
        if path.is_file() and '__pycache__' not in path.parts
    )
    inputs.extend(path for path in ROOT.glob('higgs-*') if path.is_file())
    inputs.extend(
        [ROOT / 'SOURCE_SHA256SUMS.json', ROOT / 'environment.json', ROOT / 'pip-freeze.txt']
    )
    files = sorted(set(path for path in inputs if path.resolve() != output))
    if any(path.is_symlink() for path in files):
        raise ValueError('Archive input contains a symlink')
    sums = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    manifest = ROOT / 'ARCHIVE_SHA256SUMS.json'
    save_json(manifest, sums)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in files + [manifest]:
            archive.write(path, path.relative_to(ROOT))
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f'ZIP CRC failed: {bad}')
        entries = len(archive.infolist())
    return {
        'path': str(output),
        'bytes': output.stat().st_size,
        'sha256': sha256(output),
        'entries': entries,
        'crc': 'passed',
    }


def main(args) -> None:
    if (ROOT / '.git').exists():
        raise RuntimeError('Execute in an isolated frozen input root, not the working Git checkout')
    if (ROOT / 'higgs-driver-status.json').exists():
        raise FileExistsError(
            'Driver status exists; preserve this attempt and use a fresh input root'
        )
    deadline = parse_time(args.deadline_utc)
    latest_start = parse_time(args.latest_full_start_utc)
    manifest = {str(path.relative_to(ROOT)): sha256(path) for path in frozen_inputs()}
    manifest_path = ROOT / 'SOURCE_SHA256SUMS.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Existing frozen-input manifest differs')
    save_json(manifest_path, manifest)
    import numpy as np
    import sklearn
    import torch

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; CPU is only allowed for --smoke-only')
    if args.device == 'cpu' and not args.smoke_only:
        raise RuntimeError('Full additional pair requires CUDA')
    save_json(
        ROOT / 'environment.json',
        {
            'started_utc': now().isoformat(),
            'python': platform.python_version(),
            'platform': platform.platform(),
            'torch': torch.__version__,
            'numpy': np.__version__,
            'sklearn': sklearn.__version__,
            'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
            'source_manifest_sha256': sha256(manifest_path),
            'argv': sys.argv,
        },
    )
    frozen = subprocess.run(
        [sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True
    )
    (ROOT / 'pip-freeze.txt').write_text(frozen.stdout)
    status = {
        'status': 'running',
        'started_utc': now().isoformat(),
        'deadline_utc': deadline.isoformat(),
        'scope': 'smoke only' if args.smoke_only else 'N16/N64 main seed 10, eval seeds 1/2/3',
        'completed_stages': [],
    }
    python = sys.executable
    try:
        run_stage(
            'smoke',
            [
                python,
                'scripts/run_higgs.py',
                '--smoke',
                '--device',
                args.device,
                '--n-models',
                '2',
                '--main-seed',
                '10',
                '--seeds',
                '1',
            ],
            deadline,
            status,
        )
        run_stage(
            'smoke-verification',
            [
                python,
                'scripts/verify_higgs_additional.py',
                '--smoke',
                '--device',
                args.device,
                '--output',
                'higgs-verification-smoke.json',
            ],
            deadline,
            status,
        )
        if not args.smoke_only:
            if now() >= latest_start:
                raise TimeoutError('Latest full-block start passed; no full training started')
            for size in (16, 64):
                run_stage(
                    f'full-n{size}',
                    [
                        python,
                        'scripts/run_higgs.py',
                        '--device',
                        args.device,
                        '--n-models',
                        str(size),
                        '--main-seed',
                        '10',
                        '--seeds',
                        '1',
                        '2',
                        '3',
                    ],
                    deadline,
                    status,
                )
            run_stage(
                'full-verification',
                [
                    python,
                    'scripts/verify_higgs_additional.py',
                    '--device',
                    args.device,
                    '--output',
                    'higgs-verification-cuda.json',
                ],
                deadline,
                status,
            )
        status.update(
            status='verified',
            stage='packaging',
            finished_training_utc=now().isoformat(),
            delivery='pending external preservation',
        )
        save_json(ROOT / 'higgs-driver-status.json', status)
        archive = package_archive(args.archive)
        save_json(ROOT / 'higgs-archive.json', archive)
        print(
            json.dumps(
                {
                    'status': 'verified_archive_ready',
                    'smoke_only': args.smoke_only,
                    'archive': archive,
                }
            ),
            flush=True,
        )
    except BaseException as error:
        status.update(
            status='incomplete',
            error=f'{type(error).__name__}: {error}',
            updated_utc=now().isoformat(),
        )
        save_json(ROOT / 'higgs-driver-status.json', status)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline-utc', required=True)
    parser.add_argument('--latest-full-start-utc', default='2026-11-30T09:10:00Z')
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--smoke-only', action='store_true')
    main(parser.parse_args())
