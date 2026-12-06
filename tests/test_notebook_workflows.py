"""Notebook setup/export tests; these never install packages or fit models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]

from build_notebook_bundle import build as build_bundle, source_files
from build_notebooks import WORKFLOWS, common_cells
from notebook_tools import export_full_repeat, export_results, run_script


class NotebookWorkflowTests(unittest.TestCase):
    def make_bundle(self, directory, files):
        path = directory / 'code.zip'
        hashes = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
        with zipfile.ZipFile(path, 'w') as archive:
            for name, contents in files.items():
                archive.writestr(name, contents)
            archive.writestr('SOURCE_SHA256SUMS.json', json.dumps(hashes))
        return path, {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    def validation_source(self, bundle):
        cells = common_cells(bundle)
        return ''.join(next(cell for cell in cells if cell['id'] == 'check-bundle')['source'])

    def test_active_notebooks_have_small_compilable_cells(self):
        for filename, _, _ in WORKFLOWS.values():
            notebook = json.loads((ROOT / 'notebooks' / filename).read_text())
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    source = ''.join(cell['source'])
                    with self.subTest(notebook=filename, cell=cell['id']):
                        compile(source, cell['id'], 'exec')
                        self.assertLessEqual(len(source.splitlines()), 35)
                        self.assertEqual(cell['outputs'], [])
                        self.assertIsNone(cell['execution_count'])
                        self.assertNotIn('content = r', source)

    def test_source_bundle_is_deterministic(self):
        metadata = build_bundle()
        first = (ROOT / 'notebooks' / metadata['file']).read_bytes()
        self.assertEqual(build_bundle(), metadata)
        self.assertEqual((ROOT / 'notebooks' / metadata['file']).read_bytes(), first)

    def test_legacy_full_builders_leave_historical_notebooks_untouched(self):
        import build_full_comparison_notebook
        import build_full_comparison_recovery_notebook

        paths = [ROOT / f'notebooks/TabPack_full_comparison_{date}.ipynb' for date in ['20261205', '20261206']]
        before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        for module in [build_full_comparison_notebook, build_full_comparison_recovery_notebook]:
            with patch.object(module, 'build_notebooks') as build:
                module.build()
                build.assert_called_once_with(['full-comparison'])
        self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest() for path in paths], before)

    def test_bootstrap_unpacks_checked_source_into_a_fresh_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            sources = {'src/notebook_tools.py': (ROOT / 'src/notebook_tools.py').read_bytes()}
            archive, bundle = self.make_bundle(directory, sources)
            scope = {'ROOT': None, 'ARCHIVE': archive, 'Path': Path, 'hashlib': hashlib,
                     'json': json, 'zipfile': zipfile, 'sys': sys}
            exec(self.validation_source(bundle), scope)
            source = ''.join(next(c for c in common_cells(bundle) if c['id'] == 'open-project')['source'])
            source = source.replace("dir='/content'", f'dir={str(directory)!r}')
            original_path = sys.path.copy()
            try:
                exec(source, scope)
            finally:
                sys.path[:] = original_path
            self.assertTrue(scope['ROOT'].is_relative_to(directory))
            self.assertEqual((scope['ROOT'] / 'src/notebook_tools.py').read_bytes(), sources['src/notebook_tools.py'])

    def test_export_includes_root_requirements(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / 'results'
            results.mkdir()
            (results / 'metric.json').write_text('{}')
            (root / 'requirements.txt').write_text('numpy==2.2.6\n')
            archive = root / 'export.zip'
            export_results(root, [results], archive)
            with zipfile.ZipFile(archive) as saved:
                self.assertEqual(saved.read('requirements.txt'), b'numpy==2.2.6\n')
                self.assertIn('results/metric.json', saved.namelist())

    def test_full_comparison_keeps_three_full_selections(self):
        notebook = json.loads((ROOT / 'notebooks/TabPack_full_comparison.ipynb').read_text())
        sources = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
        self.assertIn("[(0, 'upstream-first'), (10, 'own-first'), (20, 'upstream-first')]", sources['settings'])
        self.assertIn('N_RETRAININGS = 3', sources['settings'])
        self.assertIn("'--eval-seed-offset', main_seed", sources['training-function'])
        self.assertNotIn('--quick', sources['training-function'])
        self.assertTrue(all(f'training-{seed}' in sources for seed in [0, 10, 20]))
        self.assertIn('SAVED_MAIN_0 = False', sources['confirm-0'])
        self.assertIn('SAVED_MAIN_10 = False', sources['confirm-10'])

    def test_bootstrap_checks_hash_before_unpacking(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive, bundle = self.make_bundle(directory, {'src/example.py': b'pass\n'})
            scope = {'ROOT': None, 'ARCHIVE': archive, 'Path': Path, 'hashlib': hashlib,
                     'json': json, 'zipfile': zipfile}
            exec(self.validation_source(bundle), scope)
            archive.write_bytes(archive.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'разных сборок'):
                exec(self.validation_source(bundle), scope)
            self.assertFalse((directory / 'src').exists())

    def test_bootstrap_rejects_traversal_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive, bundle = self.make_bundle(directory, {'../outside.py': b'pass\n'})
            scope = {'ROOT': None, 'ARCHIVE': archive, 'Path': Path, 'hashlib': hashlib,
                     'json': json, 'zipfile': zipfile}
            with self.assertRaisesRegex(ValueError, 'Небезопасный путь'):
                exec(self.validation_source(bundle), scope)
            self.assertFalse((directory.parent / 'outside.py').exists())

    def test_source_bundle_excludes_data_results_and_private_draft(self):
        files = source_files()
        self.assertIn('src/notebook_tools.py', files)
        self.assertIn('data/california/SOURCE.json', files)
        self.assertIn('data/higgs/SOURCE.json', files)
        self.assertNotIn('docs/CONTRIBUTIONS_AND_PLAN.md', files)
        self.assertFalse(any(name.startswith('results/') or name.endswith(('.npy', '.pt', '.npz')) for name in files))
        self.assertFalse(any('.git/' in name or '.venv/' in name for name in files))

    def test_script_failure_propagates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'scripts').mkdir()
            (root / 'scripts/example.py').write_text('raise SystemExit(7)\n')
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                run_script(root, Path(sys.executable), 'example.py')
            self.assertEqual(failure.exception.returncode, 7)

    def test_script_argument_boundaries_survive_spaces(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'scripts').mkdir()
            (root / 'scripts/example.py').write_text(
                'import json, sys\nfrom pathlib import Path\n'
                "Path('arguments.json').write_text(json.dumps(sys.argv[1:]))\n"
            )
            run_script(root, Path(sys.executable), 'example.py', '--output', 'path with spaces')
            self.assertEqual(json.loads((root / 'arguments.json').read_text()), ['--output', 'path with spaces'])

    def test_export_is_complete_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / 'results/main-0'
            run.mkdir(parents=True)
            (run / 'verification.json').write_text(json.dumps({'status': 'passed', 'prediction_files_checked': 6}))
            (run / 'predictor.pt').write_bytes(b'trusted-test-artifact')
            archive = root / 'exports/repeat.zip'
            export_full_repeat(run, archive)
            with zipfile.ZipFile(archive) as saved:
                self.assertIsNone(saved.testzip())
                manifest = json.loads(saved.read('main-0/SHA256.json'))
                self.assertEqual(hashlib.sha256(saved.read('main-0/predictor.pt')).hexdigest(), manifest['predictor.pt'])
            before = archive.read_bytes()
            with self.assertRaises(FileExistsError):
                export_full_repeat(run, archive)
            self.assertEqual(archive.read_bytes(), before)

    def test_export_refuses_unverified_repeat(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'verification.json').write_text(json.dumps({'status': 'failed', 'prediction_files_checked': 6}))
            with self.assertRaises(ValueError):
                export_full_repeat(root, root / 'should-not-exist.zip')
            self.assertFalse((root / 'should-not-exist.zip').exists())


if __name__ == '__main__':
    unittest.main()
