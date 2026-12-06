#!/usr/bin/env python3
"""Run the frozen width grid sequentially, verify it, and preserve a Colab bundle.

Use an already prepared environment and source/data checkout. This driver does
not install packages, mount Drive, or publish credentials or artifacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='20261129-t4')
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name:
        parser.error('Run name must be a single directory name')
    root = Path(__file__).resolve().parents[1]
    output = root / 'results/width' / args.run_name
    smoke = root / 'results/width' / (args.run_name + '-smoke')
    report = root / 'reports/width' / args.run_name
    status_file = root / 'width-driver-status.json'
    if status_file.exists():
        raise RuntimeError('Driver status exists; inspect the prior attempt before resuming')
    env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(root / '.matplotlib'))
    python = sys.executable
    status = {'status': 'running', 'started_utc': now(), 'stages': [], 'run_dir': str(output)}

    def save():
        temporary = status_file.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(status_file)

    def stage(name, command, timeout):
        status['current_stage'] = name
        save()
        started = time.monotonic()
        with (root / f'width-{name}.log').open('x') as log:
            result = subprocess.run(
                command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
        status['stages'].append(
            {'name': name, 'returncode': result.returncode, 'seconds': time.monotonic() - started}
        )
        save()
        result.check_returncode()

    save()
    try:
        stage(
            'tests',
            [python, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_width*.py', '-v'],
            180,
        )
        stage(
            'smoke',
            [
                python,
                '-u',
                'scripts/run_width_study.py',
                '--device',
                'cuda',
                '--quick',
                '--run-dir',
                str(smoke),
            ],
            300,
        )
        stage(
            'smoke-verification',
            [python, 'scripts/verify_width_study.py', '--device', 'cuda', '--run-dir', str(smoke)],
            300,
        )
        stage(
            'full',
            [
                python,
                '-u',
                'scripts/run_width_study.py',
                '--device',
                'cuda',
                '--n-models',
                '16',
                '--seeds',
                '10',
                '20',
                '30',
                '--run-dir',
                str(output),
            ],
            3000,
        )
        stage(
            'verification',
            [python, 'scripts/verify_width_study.py', '--device', 'cuda', '--run-dir', str(output)],
            300,
        )
        stage(
            'report',
            [
                python,
                'scripts/summarize_width_study.py',
                '--run-dir',
                str(output),
                '--output-dir',
                str(report),
            ],
            180,
        )
        status['status'] = 'verified_on_gpu'
    except Exception as error:
        status['status'] = 'failed'
        status['error'] = f'{type(error).__name__}: {error}'
    status['finished_utc'] = now()
    status['current_stage'] = 'archive'
    save()

    suffix = 'verified' if status['status'] == 'verified_on_gpu' else 'partial'
    archive_path = root.parent / f'tabpack-width-{args.run_name}-{suffix}.zip'
    if archive_path.exists():
        raise RuntimeError(f'Refuse to replace {archive_path}')
    file_hashes = {}
    with zipfile.ZipFile(archive_path, 'x', zipfile.ZIP_DEFLATED) as archive:
        files = []
        for directory in (
            output,
            smoke,
            report,
            root / 'src',
            root / 'scripts',
            root / 'tests',
            root / 'data/california',
            root / 'vendor',
        ):
            files.extend(
                p
                for p in directory.rglob('*')
                if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'
            )
        files += [root / 'docs/WIDTH_PROTOCOL.md', root / 'requirements.txt', status_file]
        files += list(root.glob('width-*.log'))
        files += [root / 'install.log'] if (root / 'install.log').exists() else []
        for path in sorted(set(files)):
            name = path.relative_to(root).as_posix()
            archive.write(path, name)
            file_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        archive.writestr(
            'ARCHIVE_SHA256SUMS',
            ''.join(f'{digest}  {name}\n' for name, digest in sorted(file_hashes.items())),
        )
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Archive CRC verification failed')
        entries = len(archive.namelist())
    status['archive'] = {
        'path': str(archive_path),
        'bytes': archive_path.stat().st_size,
        'sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        'zip_entries': entries,
        'crc': 'passed',
    }
    status['current_stage'] = 'finished'
    status['local_transfer_verified'] = False
    save()
    print(json.dumps(status, indent=2), flush=True)
    return 0 if status['status'] == 'verified_on_gpu' else 1


if __name__ == '__main__':
    raise SystemExit(main())
