"""Import only complete, checksum-matched, path-safe epoch-study bundles."""

import hashlib
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from import_epoch_study import import_archive, sha256, validate_archive


class EpochStudyImportTests(unittest.TestCase):
    def make_bundle(
        self,
        folder,
        *,
        payload_name='weights.pt',
        changed=False,
        omit=False,
        extra=False,
        duplicate=False,
        symlink=False,
        bad_manifest_name=False,
        manifest_override=None,
    ):
        path = Path(folder) / 'bundle.zip'
        config = {'study': 'epoch_execution', 'selection_seeds': [10, 20, 30]}
        payloads = {'config.json': json.dumps(config).encode(), payload_name: b'trusted weights'}
        files = {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()}
        if omit:
            files.pop(payload_name)
        if bad_manifest_name:
            files['../outside'] = hashlib.sha256(b'outside').hexdigest()
        manifest = {
            'schema': 1,
            'study': 'epoch_execution',
            'selection_seed': 10,
            'fingerprint': hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            'files': files,
        }
        if manifest_override:
            manifest.update(manifest_override)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(path, 'w') as bundle:
                for name, payload in payloads.items():
                    entry = zipfile.ZipInfo(f'run/{name}')
                    if symlink and name == payload_name:
                        entry.create_system = 3
                        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                    bundle.writestr(
                        entry, payload + (b'altered' if changed and name == payload_name else b'')
                    )
                if extra:
                    bundle.writestr('run/undeclared.txt', b'undeclared')
                if duplicate:
                    bundle.writestr(f'run/{payload_name}', b'duplicate')
                bundle.writestr('run/bundle-manifest.json', json.dumps(manifest))
        return path

    def test_import_preserves_exact_payload_and_receipt_without_loading_models(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.make_bundle(folder)
            destination = Path(folder) / 'fresh'
            with mock.patch('pickle.load', side_effect=AssertionError('Must never load models')):
                checks = validate_archive(path, sha256(path))
                receipt = import_archive(path, sha256(path), destination)
            self.assertEqual(checks['payload_files_checked'], 2)
            self.assertEqual((destination / 'run/weights.pt').read_bytes(), b'trusted weights')
            self.assertEqual(receipt['archive_sha256'], sha256(path))
            self.assertEqual(receipt['checkpoint_replay'], 'not_performed_by_importer')
            self.assertEqual(json.loads((destination / 'import-receipt.json').read_text()), receipt)

    def test_outer_sha_is_required_and_checked_before_archive_parsing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.make_bundle(folder)
            for digest in (None, '', 'not-a-digest', '0' * 64):
                with self.subTest(digest=digest), mock.patch('zipfile.ZipFile') as parser:
                    with self.assertRaises(ValueError):
                        validate_archive(path, digest)
                    parser.assert_not_called()
            destination = Path(folder) / 'fresh'
            with self.assertRaisesRegex(ValueError, 'Archive SHA256 differs'):
                import_archive(path, '0' * 64, destination)
            self.assertFalse(destination.exists())

    def test_traversal_absolute_noncanonical_and_windows_names_are_rejected(self):
        for name in (
            '../../outside',
            '/absolute',
            'x/../outside',
            './weights',
            'x//weights',
            'C:\\outside',
            'x\\outside',
            'x:outside',
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                path = self.make_bundle(folder, payload_name=name)
                destination = Path(folder) / 'fresh'
                with self.assertRaisesRegex(ValueError, 'Unsafe'):
                    import_archive(path, sha256(path), destination)
                self.assertFalse(destination.exists())

    def test_symlinks_and_duplicate_zip_entries_are_rejected(self):
        for options, message in (
            ({'symlink': True}, 'symlink'),
            ({'duplicate': True}, 'Duplicate ZIP'),
        ):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                path = self.make_bundle(folder, **options)
                with self.assertRaisesRegex(ValueError, message):
                    validate_archive(path, sha256(path))

    def test_exact_manifest_coverage_and_payload_hashes_are_enforced(self):
        for options, message in (
            ({'extra': True}, 'exactly'),
            ({'omit': True}, 'exactly'),
            ({'changed': True}, 'Payload SHA256'),
            ({'bad_manifest_name': True}, 'Unsafe'),
            ({'manifest_override': {'fingerprint': '0' * 64}}, 'fingerprint'),
            ({'manifest_override': {'selection_seed': 40}}, 'seed/study'),
        ):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                path = self.make_bundle(folder, **options)
                with self.assertRaisesRegex(ValueError, message):
                    validate_archive(path, sha256(path))

    def test_existing_directory_file_and_dangling_symlink_are_never_overwritten(self):
        for kind in ('directory', 'file', 'symlink'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                path = self.make_bundle(folder)
                destination = Path(folder) / 'existing'
                if kind == 'directory':
                    destination.mkdir()
                    (destination / 'keep').write_text('keep')
                elif kind == 'file':
                    destination.write_text('keep')
                else:
                    destination.symlink_to(Path(folder) / 'missing')
                with self.assertRaisesRegex(ValueError, 'Destination already exists'):
                    import_archive(path, sha256(path), destination)
                if kind == 'directory':
                    self.assertEqual((destination / 'keep').read_text(), 'keep')
                elif kind == 'file':
                    self.assertEqual(destination.read_text(), 'keep')
                else:
                    self.assertTrue(destination.is_symlink())

    def test_failed_extraction_cleans_only_new_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.make_bundle(folder)
            destination = Path(folder) / 'fresh'
            sentinel = Path(folder) / 'keep'
            sentinel.write_text('unchanged')
            with mock.patch(
                'import_epoch_study.shutil.copyfileobj', side_effect=OSError('disk full')
            ):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    import_archive(path, sha256(path), destination)
            self.assertFalse(destination.exists())
            self.assertEqual(sentinel.read_text(), 'unchanged')

    def test_two_run_roots_and_duplicate_manifest_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.make_bundle(folder)
            with zipfile.ZipFile(path, 'a') as bundle:
                bundle.writestr('another/run.txt', b'extra root')
            with self.assertRaisesRegex(ValueError, 'exactly one archive run directory'):
                validate_archive(path, sha256(path))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'duplicate-key.zip'
            with zipfile.ZipFile(path, 'w') as bundle:
                bundle.writestr('run/bundle-manifest.json', '{"files": {}, "files": {}}')
            with self.assertRaisesRegex(ValueError, 'Duplicate JSON key'):
                validate_archive(path, sha256(path))


if __name__ == '__main__':
    unittest.main()
