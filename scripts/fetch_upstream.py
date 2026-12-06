#!/usr/bin/env python3
"""Download the notebook's pinned upstream files and verify Git blob IDs."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
source = json.loads((ROOT / 'vendor/SOURCE.json').read_text())
for item in source['files']:
    relative = Path(item['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe upstream path')
    target = ROOT / 'vendor/tabpack' / relative
    if target.exists():
        cached = target.read_bytes()
        cached_digest = hashlib.sha1(
            b'blob ' + str(len(cached)).encode() + b'\0' + cached
        ).hexdigest()
        if len(cached) != item['bytes'] or cached_digest != item['git_blob_sha1']:
            raise FileExistsError(f'Refusing to overwrite modified file: {target}')
        continue
    url = f"https://raw.githubusercontent.com/yandex-research/tabpack/{source['commit']}/{relative.as_posix()}"
    with urlopen(
        Request(url, headers={'User-Agent': 'TabPack-Reproduction'}), timeout=60
    ) as response:
        raw = response.read()
    digest = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if len(raw) != item['bytes'] or digest != item['git_blob_sha1']:
        raise ValueError(f'Upstream checksum mismatch: {relative}')
    if target.exists() and target.read_bytes() != raw:
        raise FileExistsError(f'Refusing to overwrite modified file: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
print('Pinned upstream files verified.')
