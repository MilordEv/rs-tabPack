#!/usr/bin/env python3
"""Preserve and import one full-repeat ZIP after checking its external SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def import_repeat(archive, expected_sha256, main_seed, series_dir, archive_dir):
    actual = sha256(archive)
    if actual != expected_sha256.lower():
        raise ValueError(f'Archive SHA-256 mismatch: {actual}')
    run_name = f'main-{main_seed}'
    destination = series_dir / run_name
    if destination.exists():
        raise FileExistsError(f'Existing results will not be overwritten: {destination}')
    series_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)
    preserved = archive_dir / archive.name
    if preserved.exists() and sha256(preserved) != actual:
        raise FileExistsError(f'An archive with different bytes already exists: {preserved}')

    with tempfile.TemporaryDirectory(prefix='.import-', dir=series_dir) as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(archive) as zipped:
            names = [entry.filename for entry in zipped.infolist()]
            if len(names) != len(set(names)):
                raise ValueError('Duplicate ZIP entries')
            for entry in zipped.infolist():
                path = PurePosixPath(entry.filename)
                if path.is_absolute() or '..' in path.parts or path.parts[0] != run_name:
                    raise ValueError(f'Unexpected ZIP path: {entry.filename}')
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError(f'Symbolic link in ZIP: {entry.filename}')
            bad = zipped.testzip()
            if bad is not None:
                raise ValueError(f'ZIP CRC failure: {bad}')
            zipped.extractall(staging)

        run = staging / run_name
        manifest_path = run / 'SHA256.json'
        manifest = json.loads(manifest_path.read_text())
        files = {
            str(path.relative_to(run)): path
            for path in run.rglob('*')
            if path.is_file() and path != manifest_path
        }
        if set(files) != set(manifest):
            raise ValueError('SHA256.json does not cover the exact archived file set')
        for name, path in files.items():
            if sha256(path) != manifest[name]:
                raise ValueError(f'File checksum mismatch: {name}')
        config = json.loads((run / 'config.json').read_text())
        if config['main_seed'] != main_seed or config['seeds'] != list(
            range(main_seed + 1, main_seed + 4)
        ):
            raise ValueError('Unexpected selection or retraining seeds')
        if config['quick'] or config['n_models'] != 16 or config['max_epochs'] is not None:
            raise ValueError('Expected the full N=16 run without an epoch cap')
        summary = json.loads((run / 'summary.json').read_text())
        if summary['status'] != 'complete':
            raise ValueError('The archived experiment is incomplete')

        # Preserve the original ZIP unchanged; never replace an existing different archive.
        if not preserved.exists():
            shutil.copyfile(archive, preserved)
        if sha256(preserved) != actual:
            raise ValueError('Preserved archive checksum mismatch')
        run.rename(destination)

    evidence = {
        'status': 'archive_verified_and_imported',
        'main_seed': main_seed,
        'archive': str(preserved),
        'bytes': preserved.stat().st_size,
        'sha256': actual,
        'manifest_files_checked': len(files),
        'run_dir': str(destination),
        'independent_model_replay_complete': False,
    }
    (series_dir / f'import-main-{main_seed}.json').write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + '\n'
    )
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument(
        '--expected-sha256', required=True, help='Digest printed by Colab before download'
    )
    parser.add_argument('--main-seed', required=True, type=int, choices=[0, 10, 20])
    parser.add_argument(
        '--series-dir', type=Path, default=ROOT / 'results/full_comparison_20261206'
    )
    parser.add_argument('--archive-dir', type=Path, default=ROOT / 'results/archives')
    args = parser.parse_args()
    print(
        json.dumps(
            import_repeat(
                args.archive.resolve(),
                args.expected_sha256,
                args.main_seed,
                args.series_dir.resolve(),
                args.archive_dir.resolve(),
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == '__main__':
    main()
