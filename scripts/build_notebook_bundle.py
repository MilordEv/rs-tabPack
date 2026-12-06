#!/usr/bin/env python3
"""Build a small reproducible source ZIP for notebooks in a private repository."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'tabpack-notebook-code.zip'


def source_files(root: Path = ROOT) -> dict[str, bytes]:
    paths = [root / 'requirements.txt', root / 'vendor/SOURCE.json']
    for folder in ('src', 'scripts', 'tests'):
        paths += sorted((root / folder).glob('*.py'))
    paths += sorted((root / 'docs').glob('*PROTOCOL*.md'))
    paths += [
        root / f'docs/{name}'
        for name in (
            'ARCHITECTURE_STUDY.md',
            'SCALE_STUDY.md',
            'HIGGS_STUDY.md',
            'NOTEBOOK_STYLE.md',
        )
    ]
    paths = [path for path in paths if path.is_file()]
    paths += [root / f'data/{dataset}/SOURCE.json' for dataset in ('california', 'higgs')]
    upstream = json.loads((root / 'vendor/SOURCE.json').read_text())
    paths += [root / 'vendor/tabpack' / item['path'] for item in upstream['files']]
    # Explicit roots and extensions exclude credentials, local data and all results.
    if any(path.is_symlink() for path in paths):
        raise ValueError('Source bundle must not contain symlinks')
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(set(paths))}


def build(root: Path = ROOT) -> dict:
    sources = source_files(root)
    hashes = {name: hashlib.sha256(contents).hexdigest() for name, contents in sources.items()}
    payload = {
        **sources,
        'SOURCE_SHA256SUMS.json': (json.dumps(hashes, sort_keys=True, indent=2) + '\n').encode(),
    }
    destination = root / 'notebooks' / NAME
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, contents in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, contents, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    temporary.replace(destination)
    metadata = {
        'file': NAME,
        'bytes': destination.stat().st_size,
        'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
        'source_files': len(sources),
    }
    destination.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
