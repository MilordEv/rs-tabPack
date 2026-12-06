#!/usr/bin/env python3
"""Import a trusted Colab width archive, replay its models and rebuild reports.

Supply the SHA-256 printed by the completed Colab job. The archived verifier
and model pickle files are executable project artifacts; the checksum must
come from that trusted job, not an arbitrary accompanying download.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = Path('results/width/20261129-t4')
ARCHIVE_NAME = 'tabpack-width-20261129-verified.zip'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def validate_archive(path, expected_sha256):
    """Check the whole archive, safe member names and every payload digest."""
    require(
        re.fullmatch(r'[0-9a-f]{64}', expected_sha256) is not None,
        'Expected SHA-256 must be 64 hexadecimal characters',
    )
    require(sha256(path) == expected_sha256, 'Archive SHA-256 differs from the trusted Colab value')
    with zipfile.ZipFile(path) as bundle:
        entries = bundle.infolist()
        names, files = set(), set()
        for entry in entries:
            name = entry.filename
            pure = PurePosixPath(name)
            canonical = pure.as_posix()
            require(
                name
                and not pure.is_absolute()
                and '..' not in pure.parts
                and '\\' not in name
                and ':' not in name
                and name.rstrip('/') == canonical
                and canonical != '.',
                f'Unsafe ZIP path: {name}',
            )
            require(canonical not in names, f'Duplicate ZIP path: {name}')
            names.add(canonical)
            require(
                not stat.S_ISLNK(entry.external_attr >> 16), f'ZIP symlink is forbidden: {name}'
            )
            if not entry.is_dir():
                files.add(name)
        require(bundle.testzip() is None, 'ZIP CRC verification failed')
        require('ARCHIVE_SHA256SUMS' in files, 'Missing ARCHIVE_SHA256SUMS')
        hashes = {}
        for line in bundle.read('ARCHIVE_SHA256SUMS').decode('utf-8').splitlines():
            digest, separator, name = line.partition('  ')
            require(
                separator and re.fullmatch(r'[0-9a-f]{64}', digest) and name not in hashes,
                'Malformed or duplicate archive checksum entry',
            )
            hashes[name] = digest
        require(
            set(hashes) == files - {'ARCHIVE_SHA256SUMS'},
            'Archive checksum manifest does not cover exactly all payload files',
        )
        for name, digest in hashes.items():
            with bundle.open(name) as handle:
                require(
                    hashlib.file_digest(handle, 'sha256').hexdigest() == digest,
                    f'Payload SHA-256 differs: {name}',
                )
    return {'zip_entries': len(entries), 'zip_crc': 'passed', 'payload_files_checked': len(hashes)}


def import_archive(args):
    archive, output, report = (
        args.archive.resolve(),
        args.output.resolve(),
        args.report_dir.resolve(),
    )
    expected = args.sha256.lower()
    metadata_path = ROOT / 'results/archives/width_20261129.json'
    preserved = ROOT / 'results/archives' / ARCHIVE_NAME
    require(
        not output.exists(), f'Extraction directory already exists; choose a new --output: {output}'
    )
    require(
        not report.exists(), f'Report directory already exists; choose a new --report-dir: {report}'
    )
    require(
        not report.is_relative_to(output), 'Report directory must be outside the extracted bundle'
    )
    require(
        not metadata_path.exists(),
        f'Archive metadata already exists; review it before importing again: {metadata_path}',
    )
    checks = validate_archive(archive, expected)
    if preserved.exists():
        require(
            sha256(preserved) == expected,
            'An existing preserved archive has different bytes; refusing to overwrite',
        )
    else:
        preserved.parent.mkdir(parents=True, exist_ok=True)
        with archive.open('rb') as source, preserved.open('xb') as target:
            shutil.copyfileobj(source, target)
    require(sha256(preserved) == expected, 'Preserved archive copy failed its checksum')
    metadata = {
        'archive': ARCHIVE_NAME,
        'bytes': preserved.stat().st_size,
        'sha256': expected,
        **checks,
        'imported_utc': datetime.now(timezone.utc).isoformat(),
        'extracted_root': str(output),
        'run_dir': str(output / RUN_PATH),
        'report': str(report / 'report.md'),
        'status': 'archive_verified',
        'publication': {'status': 'pending'},
        'pending': ['CPU replay', 'report', 'GitHub publication'],
    }

    def save():
        metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')

    save()
    try:
        output.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(preserved) as bundle:
            bundle.extractall(output)
        run = output / RUN_PATH
        scripts = run / 'source_snapshot/scripts'
        gpu_verification = json.loads((run / 'verification-cuda.json').read_text())
        require(
            gpu_verification['status'] == 'passed'
            and gpu_verification.get('quick') is False
            and gpu_verification['completed_runs'] == 9
            and gpu_verification['split_prediction_arrays_checked'] == 18,
            'Archive does not contain a verified full GPU study',
        )
        require((scripts / 'verify_width_study.py').is_file(), 'Missing archived verifier')
        require((scripts / 'summarize_width_study.py').is_file(), 'Missing archived report builder')
        verification = run / 'verification-cpu.json'
        require(
            not verification.exists(),
            'CPU verification already exists in the bundle; refusing to overwrite',
        )
        subprocess.run(
            [
                sys.executable,
                str(scripts / 'verify_width_study.py'),
                '--run-dir',
                str(run),
                '--data-root',
                str(output / 'data/california'),
                '--device',
                'cpu',
                '--output',
                str(verification),
            ],
            cwd=output,
            check=True,
        )
        result = json.loads(verification.read_text())
        require(
            result['status'] == 'passed'
            and result.get('quick') is False
            and result['fingerprint'] == gpu_verification['fingerprint']
            and result['completed_runs'] == 9
            and result['split_prediction_arrays_checked'] == 18,
            'CPU verification did not pass the full nine-run grid',
        )
        metadata['verification_cpu'] = result
        metadata['pending'] = ['report', 'GitHub publication']
        save()
        subprocess.run(
            [
                sys.executable,
                str(scripts / 'summarize_width_study.py'),
                '--run-dir',
                str(run),
                '--output-dir',
                str(report),
            ],
            cwd=output,
            check=True,
        )
        require((report / 'report.md').is_file(), 'Report was not created')
        metadata.update(
            status='locally_verified', pending=['GitHub publication and server digest verification']
        )
    except Exception as error:
        metadata.update(status='failed', error=f'{type(error).__name__}: {error}')
        save()
        raise
    save()
    print(
        json.dumps(
            {
                'status': metadata['status'],
                'archive': str(preserved),
                'report': metadata['report'],
                'publication': 'pending',
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--sha256', required=True, help='SHA-256 printed by the trusted Colab job')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/width/imported-20261129')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'reports/width_20261129')
    import_archive(parser.parse_args())


if __name__ == '__main__':
    main()
