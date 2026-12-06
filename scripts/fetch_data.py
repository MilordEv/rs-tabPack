#!/usr/bin/env python3
"""Fetch only California Housing tar members listed in SOURCE.json.

Existing files are verified, never silently replaced. The full archive is not
downloaded; HTTP Range support is required. Uses only the Python standard library.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "california"


class FetchError(Exception):
    """A message safe to show without leaking a signed redirect URL."""


def load_source(data_dir):
    try:
        source = json.loads((data_dir / "SOURCE.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise FetchError("Cannot read valid SOURCE.json in the data directory.") from None
    if not isinstance(source, dict):
        raise FetchError("SOURCE.json must contain an object.")
    url = source.get("source_url", "")
    revision = source.get("hf_revision", "")
    if (
        not isinstance(revision, str)
        or not re.fullmatch(r"[0-9a-f]{40}", revision)
        or url
        != ("https://huggingface.co/datasets/rototoHF/tabm-data/resolve/" f"{revision}/data.tar")
    ):
        raise FetchError("SOURCE.json must use the pinned TabM Hugging Face archive URL.")
    files = source.get("files")
    if not isinstance(files, list) or not files:
        raise FetchError("SOURCE.json has no file entries.")
    seen = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise FetchError("Invalid file entry in SOURCE.json.")
        name = entry.get("path")
        if not isinstance(name, str):
            raise FetchError("Invalid file path in SOURCE.json.")
        parts = PurePosixPath(name).parts
        if (
            len(parts) != 2
            or parts[0] != "california"
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", parts[1])
            or parts[1] in {".", "..", "SOURCE.json"}
            or name in seen
        ):
            raise FetchError("Unsafe or duplicate file path in SOURCE.json.")
        seen.add(name)
        if any(
            type(entry.get(key)) is not int or entry[key] < 0 for key in ("size", "offset_data")
        ):
            raise FetchError("Invalid file size or offset in SOURCE.json.")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise FetchError("Invalid SHA256 in SOURCE.json.")
    return url, files


def verify_file(path, entry):
    if path.is_symlink() or not path.is_file():
        raise FetchError(f"{path.name}: expected a regular file.")
    if path.stat().st_size != entry["size"]:
        raise FetchError(f"{path.name}: size mismatch; remove the file to download again.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise FetchError(f"{path.name}: SHA256 mismatch; remove the file to download again.")


def download_file(url, path, entry, timeout):
    size = entry["size"]
    start = entry["offset_data"]
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False
        ) as target:
            temporary = Path(target.name)
            digest = hashlib.sha256()
            received = 0
            if size:
                end = start + size - 1
                request = Request(
                    url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                        "User-Agent": "Research-Seminar-California-Downloader",
                    },
                )
                with urlopen(request, timeout=timeout) as response:
                    if response.status != 206:
                        raise FetchError(f"{path.name}: server did not honor HTTP Range.")
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)",
                        response.headers.get("Content-Range", ""),
                    )
                    if (
                        match is None
                        or int(match[1]) != start
                        or int(match[2]) != end
                        or int(match[3]) <= end
                    ):
                        raise FetchError(f"{path.name}: unexpected Content-Range.")
                    while True:
                        chunk = response.read(min(65536, size - received + 1))
                        if not chunk:
                            break
                        received += len(chunk)
                        if received > size:
                            raise FetchError(f"{path.name}: response exceeds the requested size.")
                        target.write(chunk)
                        digest.update(chunk)
            if received != size:
                raise FetchError(f"{path.name}: incomplete response.")
            if digest.hexdigest() != entry["sha256"]:
                raise FetchError(f"{path.name}: downloaded SHA256 mismatch.")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
        temporary = None
    except HTTPError as error:
        raise FetchError(f"{path.name}: HTTP {error.code}.") from None
    except (URLError, TimeoutError, ConnectionError):
        raise FetchError(f"{path.name}: network request failed; retry later.") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing SOURCE.json (default: project data/california).",
    )
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="Network timeout in seconds (default: 30)."
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        url, files = load_source(args.data_dir)
        downloaded = 0
        for entry in files:
            path = args.data_dir / PurePosixPath(entry["path"]).name
            if path.exists() or path.is_symlink():
                verify_file(path, entry)
                print(f"Verified {path.name}")
            else:
                download_file(url, path, entry, args.timeout)
                print(f"Downloaded and verified {path.name} ({entry['size']} bytes)")
                downloaded += entry["size"]
        print(f"Ready: {len(files)} files verified; downloaded {downloaded} bytes.")
        return 0
    except FetchError as error:
        print(f"Error: {error}", file=sys.stderr)
    except OSError:
        print("Error: file or network I/O failed.", file=sys.stderr)
    except KeyboardInterrupt:
        print("Error: interrupted.", file=sys.stderr)
    except Exception:
        # Exceptions from HTTP clients can contain temporary signed redirect URLs.
        print("Error: data fetch failed; no unverified file was installed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
