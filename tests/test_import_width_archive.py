"""Reject altered or unsafe bundles before extracting executable model artifacts."""
import hashlib
from pathlib import Path
import stat
import sys
import tempfile
import unittest
import warnings
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from import_width_archive import sha256, validate_archive


class ImportWidthArchiveTests(unittest.TestCase):
    def bundle(self, folder, names=('data.txt',), *, symlink=False, altered=False, omit=False):
        path = Path(folder) / 'bundle.zip'
        payload = b'known payload'
        digest = hashlib.sha256(payload).hexdigest()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(path, 'w') as archive:
                for name in names:
                    entry = zipfile.ZipInfo(name)
                    if symlink:
                        entry.create_system = 3
                        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                    archive.writestr(entry, payload + (b'altered' if altered else b''))
                manifest = '' if omit else ''.join(f'{digest}  {name}\n' for name in names)
                archive.writestr('ARCHIVE_SHA256SUMS', manifest)
        return path

    def test_good_bundle_checks_every_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.bundle(folder)
            self.assertEqual(validate_archive(path, sha256(path)),
                             {'zip_entries': 2, 'zip_crc': 'passed', 'payload_files_checked': 1})
            with self.assertRaisesRegex(ValueError, 'Archive SHA-256 differs'):
                validate_archive(path, '0' * 64)

    def test_unsafe_names_duplicate_entries_and_symlinks_are_rejected(self):
        cases = [('../escape',), ('/absolute',), ('dir/../escape',), ('C:\\escape',),
                 ('same', 'same'), ('dir//file',)]
        for names in cases:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as folder:
                path = self.bundle(folder, names)
                with self.assertRaises(ValueError):
                    validate_archive(path, sha256(path))
        with tempfile.TemporaryDirectory() as folder:
            path = self.bundle(folder, symlink=True)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                validate_archive(path, sha256(path))

    def test_changed_payload_and_incomplete_manifest_are_rejected(self):
        for options in ({'altered': True}, {'omit': True}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                path = self.bundle(folder, **options)
                with self.assertRaises(ValueError):
                    validate_archive(path, sha256(path))


if __name__ == '__main__':
    unittest.main()
