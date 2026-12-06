#!/usr/bin/env python3
"""Import one trusted epoch-study pair into a fresh local directory.

The SHA256 must be the value printed by the trusted training job. The importer
checks paths and every declared payload before writing; it never executes the
archived sources or loads pickle files. Replay is a separate, explicit step.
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
import zipfile


SHA256_PATTERN = re.compile(r'[0-9a-f]{64}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def safe_name(name):
    """Accept only the canonical relative POSIX file paths written by our runner."""
    pure = PurePosixPath(name)
    require(
        name
        and '\x00' not in name
        and not pure.is_absolute()
        and '..' not in pure.parts
        and '\\' not in name
        and ':' not in name
        and pure.as_posix() == name
        and name != '.',
        f'Unsafe ZIP/manifest path: {name!r}',
    )
    return pure


def unique_object(items):
    result = {}
    for key, value in items:
        require(key not in result, f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def read_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


def inspect_bundle(bundle):
    """Check archive layout, manifest coverage, CRCs and hashes without extraction."""
    entries = bundle.infolist()
    require(entries, 'Empty ZIP archive')
    names = set()
    for entry in entries:
        pure = safe_name(entry.filename)
        require(entry.orig_filename == entry.filename, 'Noncanonical ZIP filename')
        require(entry.filename not in names, f'Duplicate ZIP entry: {entry.filename}')
        names.add(entry.filename)
        mode = stat.S_IFMT(entry.external_attr >> 16)
        require(mode != stat.S_IFLNK, f'ZIP symlink is forbidden: {entry.filename}')
        require(
            not entry.is_dir() and mode in (0, stat.S_IFREG),
            f'Only regular ZIP files are accepted: {entry.filename}',
        )
        require(len(pure.parts) >= 2, 'Files must be inside a single run directory')
    roots = {PurePosixPath(name).parts[0] for name in names}
    require(len(roots) == 1, 'Expected exactly one archive run directory')
    root = next(iter(roots))
    manifest_name = f'{root}/bundle-manifest.json'
    require(manifest_name in names, 'Missing bundle-manifest.json')
    require(bundle.getinfo(manifest_name).file_size <= 16 * 1024**2, 'Manifest is too large')
    manifest = read_json(bundle.read(manifest_name))
    require(
        manifest.get('schema') == 1 and manifest.get('study') == 'epoch_execution',
        'Wrong epoch-study bundle schema',
    )
    seed = manifest.get('selection_seed')
    require(type(seed) is int and seed >= 0, 'Invalid bundle seed')
    fingerprint = manifest.get('fingerprint')
    require(
        isinstance(fingerprint, str) and SHA256_PATTERN.fullmatch(fingerprint),
        'Invalid configuration fingerprint',
    )
    files = manifest.get('files')
    require(isinstance(files, dict) and files, 'Manifest files must be a nonempty object')
    for name, digest in files.items():
        safe_name(name)
        require(name != 'bundle-manifest.json', 'Manifest must not include itself')
        require(
            isinstance(digest, str) and SHA256_PATTERN.fullmatch(digest),
            f'Invalid payload SHA256: {name}',
        )
    expected_names = {f'{root}/{name}' for name in files} | {manifest_name}
    require(names == expected_names, 'Manifest must cover exactly all ZIP payload files')
    for name, digest in files.items():
        with bundle.open(f'{root}/{name}') as source:
            actual = hashlib.file_digest(source, 'sha256').hexdigest()
        require(actual == digest, f'Payload SHA256 differs: {name}')
    require('config.json' in files, 'Missing archived configuration')
    config = read_json(bundle.read(f'{root}/config.json'))
    actual_fp = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    require(actual_fp == fingerprint, 'Configuration fingerprint differs')
    require(
        config.get('study') == 'epoch_execution' and seed in config.get('selection_seeds', []),
        'Configuration and bundle seed/study differ',
    )
    return dict(
        run_name=root,
        selection_seed=seed,
        fingerprint=fingerprint,
        payload_files_checked=len(files),
        zip_entries=len(entries),
        zip_crc='passed',
        manifest=manifest,
    )


def validate_archive(path, expected_sha256):
    """Require the independently obtained outer SHA before parsing archive contents."""
    require(
        isinstance(expected_sha256, str) and SHA256_PATTERN.fullmatch(expected_sha256),
        'Expected SHA256 must contain exactly 64 lowercase hexadecimal characters',
    )
    with Path(path).open('rb') as source:
        require(
            hashlib.file_digest(source, 'sha256').hexdigest() == expected_sha256,
            'Archive SHA256 differs from the trusted training-job value',
        )
        source.seek(0)
        with zipfile.ZipFile(source) as bundle:
            return inspect_bundle(bundle)


def import_archive(archive, expected_sha256, destination):
    """Extract checked regular files into an exclusively created directory.

    Existing destinations, including empty directories and dangling symlinks,
    are rejected. Failed imports remove only the directory this call created.
    No training code, model unpickling or network access occurs here.
    """
    archive = Path(archive).resolve()
    destination = Path(destination).absolute()
    require(
        not destination.exists() and not destination.is_symlink(),
        f'Destination already exists; choose a fresh --destination: {destination}',
    )
    checks = validate_archive(archive, expected_sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # mkdir is exclusive, so a concurrent import cannot replace existing work.
    destination.mkdir(exist_ok=False)
    try:
        with archive.open('rb') as source:
            require(
                hashlib.file_digest(source, 'sha256').hexdigest() == expected_sha256,
                'Archive changed before extraction',
            )
            source.seek(0)
            with zipfile.ZipFile(source) as bundle:
                current = inspect_bundle(bundle)
                require(current == checks, 'Archive layout changed before extraction')
                for entry in bundle.infolist():
                    target = destination.joinpath(*PurePosixPath(entry.filename).parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(entry) as payload, target.open('xb') as output:
                        shutil.copyfileobj(payload, output)
            source.seek(0)
            require(
                hashlib.file_digest(source, 'sha256').hexdigest() == expected_sha256,
                'Archive changed during extraction',
            )
        run = destination / checks['run_name']
        for name, digest in checks['manifest']['files'].items():
            require(sha256(run / name) == digest, f'Extracted payload differs: {name}')
        receipt = {
            'status': 'archive_verified_and_imported',
            'imported_utc': datetime.now(timezone.utc).isoformat(),
            'archive': str(archive),
            'archive_sha256': expected_sha256,
            'archive_bytes': archive.stat().st_size,
            'run_dir': str(run),
            **{key: value for key, value in checks.items() if key != 'manifest'},
            'checkpoint_replay': 'not_performed_by_importer',
        }
        with (destination / 'import-receipt.json').open('x') as output:
            json.dump(receipt, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write('\n')
        return receipt
    except BaseException:
        shutil.rmtree(destination)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument(
        '--sha256', required=True, help='SHA256 printed by the trusted training job'
    )
    parser.add_argument(
        '--destination',
        type=Path,
        required=True,
        help='Fresh directory for exactly one paired-seed archive',
    )
    args = parser.parse_args()
    receipt = import_archive(args.archive, args.sha256.lower(), args.destination)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
