"""Archive-boundary tests only; synthetic payloads are never experiment results."""
import hashlib
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
import warnings
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from import_higgs_additional_archive import sha256, validate_archive


class ImportHiggsAdditionalArchiveTests(unittest.TestCase):
    def bundle(self, folder, names=('data.txt',), *, symlink=False, altered=False, manifest=None):
        path = Path(folder) / 'bundle.zip'
        payload = b'archive guard fixture, not model results'
        hashes = {name: hashlib.sha256(payload).hexdigest() for name in names}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(path, 'w') as archive:
                for name in names:
                    entry = zipfile.ZipInfo(name)
                    if symlink:
                        entry.create_system = 3
                        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                    archive.writestr(entry, payload + (b'changed' if altered else b''))
                archive.writestr('ARCHIVE_SHA256SUMS.json', json.dumps(hashes) if manifest is None else manifest)
        return path

    def test_valid_archive_requires_trusted_outer_sha(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.bundle(folder)
            self.assertEqual(validate_archive(path, sha256(path)),
                             {'zip_entries': 2, 'zip_crc': 'passed', 'payload_files_checked': 1})
            with self.assertRaisesRegex(ValueError, 'Archive SHA-256 differs'):
                validate_archive(path, '0' * 64)

    def test_paths_duplicates_and_symlinks_are_rejected(self):
        cases = [('../escape',), ('/absolute',), ('dir/../escape',), ('C:\\escape',),
                 ('same', 'same'), ('dir//file',), ('./file',)]
        for names in cases:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as folder:
                path = self.bundle(folder, names)
                with self.assertRaises(ValueError):
                    validate_archive(path, sha256(path))
        with tempfile.TemporaryDirectory() as folder:
            path = self.bundle(folder, symlink=True)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                validate_archive(path, sha256(path))

    def test_modified_payload_and_inexact_manifest_are_rejected(self):
        for options in ({'altered': True}, {'manifest': '{}'}, {'manifest': '{"extra":"' + '0' * 64 + '"}'}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                path = self.bundle(folder, **options)
                with self.assertRaises(ValueError):
                    validate_archive(path, sha256(path))

    def test_duplicate_json_manifest_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.bundle(folder, manifest='{"data.txt":"' + '0' * 64 + '","data.txt":"' + '0' * 64 + '"}')
            with self.assertRaisesRegex(ValueError, 'Duplicate JSON key'):
                validate_archive(path, sha256(path))


if __name__ == '__main__':
    unittest.main()
