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
from build_notebooks import LEGACY_NOTEBOOKS, WORKFLOWS, common_cells
from notebook_tools import (
    export_full_repeat,
    export_results,
    open_project,
    run_full_repeat,
    run_script,
)


class NotebookWorkflowTests(unittest.TestCase):
    def make_bundle(self, directory, files):
        path = directory / 'code.zip'
        hashes = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
        with zipfile.ZipFile(path, 'w') as archive:
            for name, contents in files.items():
                archive.writestr(name, contents)
            archive.writestr('SOURCE_SHA256SUMS.json', json.dumps(hashes))
        return path, {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    def test_all_notebooks_are_small_compilable_workflows(self):
        expected = {value[0] for value in WORKFLOWS.values()} | set(LEGACY_NOTEBOOKS)
        self.assertEqual({p.name for p in (ROOT / 'notebooks').glob('*.ipynb')}, expected)
        for filename in expected:
            notebook = json.loads((ROOT / 'notebooks' / filename).read_text())
            lines = 0
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    source = ''.join(cell['source'])
                    lines += len(source.splitlines())
                    with self.subTest(notebook=filename, cell=cell['id']):
                        compile(source, cell['id'], 'exec')
                        self.assertLessEqual(len(source.splitlines()), 25)
                        self.assertLessEqual(len(source), 1500)
                        self.assertEqual(cell['outputs'], [])
                        self.assertIsNone(cell['execution_count'])
                        self.assertNotIn('content = r', source)
                        self.assertNotIn('extractall', source)
                        self.assertNotIn('def run_repeat', source)
            self.assertLessEqual(lines, 130, filename)

    def test_source_bundle_is_deterministic(self):
        metadata = build_bundle()
        first = (ROOT / 'notebooks' / metadata['file']).read_bytes()
        self.assertEqual(build_bundle(), metadata)
        self.assertEqual((ROOT / 'notebooks' / metadata['file']).read_bytes(), first)

    def test_legacy_builders_generate_the_short_workflows(self):
        import build_full_comparison_notebook
        import build_full_comparison_recovery_notebook
        import build_higgs_additional_notebook
        import build_higgs_retry_notebook

        for module, workflow in [
            (build_full_comparison_notebook, 'full-comparison'),
            (build_full_comparison_recovery_notebook, 'full-comparison'),
            (build_higgs_additional_notebook, 'higgs'),
            (build_higgs_retry_notebook, 'higgs'),
        ]:
            with patch.object(module, 'build_notebooks') as build:
                module.build()
                build.assert_called_once_with([workflow])

    def test_open_project_unpacks_checked_source_into_a_fresh_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            contents = b'VALUE = 17\n'
            archive, bundle = self.make_bundle(directory, {'src/example.py': contents})
            first = open_project(None, archive, bundle['sha256'])
            second = open_project(None, archive, bundle['sha256'])
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_relative_to(directory))
            self.assertEqual((first / 'src/example.py').read_bytes(), contents)

    def test_colab_bootstrap_imports_from_verified_zip_without_a_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            sources = {'src/notebook_tools.py': (ROOT / 'src/notebook_tools.py').read_bytes()}
            archive, bundle = self.make_bundle(directory, sources)
            cells = common_cells(bundle)
            bootstrap = ''.join(next(c for c in cells if c['id'] == 'project')['source'])
            bootstrap = bootstrap.replace(
                "Path('/content/tabpack-notebook-code.zip')", repr(str(archive))
            )
            # Keep archive a Path after substituting its location.
            bootstrap = bootstrap.replace(
                'None if ROOT else ' + repr(str(archive)),
                'None if ROOT else Path(' + repr(str(archive)) + ')',
            )
            opening = ''.join(next(c for c in cells if c['id'] == 'open-project')['source'])
            subprocess.run(
                [
                    sys.executable,
                    '-I',
                    '-c',
                    bootstrap + opening + "\nassert (ROOT / 'src/notebook_tools.py').is_file()",
                ],
                cwd=directory,
                check=True,
                capture_output=True,
            )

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
        self.assertIn(
            "[(0, 'upstream-first'), (10, 'own-first'), (20, 'upstream-first')]",
            sources['settings'],
        )
        self.assertIn('N_RETRAININGS = 3', sources['settings'])
        self.assertIn('for main_seed, method_order in PLAN:', sources['training'])
        self.assertIn('n_models=N_MODELS, n_retrainings=N_RETRAININGS', sources['training'])

    def test_full_repeat_preserves_arguments_and_verifies_before_export(self):
        events = []
        with (
            patch('notebook_tools.run_script', side_effect=lambda *a: events.append(a)),
            patch(
                'notebook_tools.export_full_repeat',
                side_effect=lambda *a: events.append(('export', *a)),
            ),
            patch(
                'notebook_tools.download', side_effect=lambda *a: events.append(('download', *a))
            ),
        ):
            run = run_full_repeat(
                ROOT,
                Path(sys.executable),
                ROOT / 'results/test',
                10,
                'own-first',
                n_models=16,
                n_retrainings=3,
                device='cuda',
            )
        training = events[0]
        self.assertEqual(training[2], 'run_comparison.py')
        self.assertEqual(training[training.index('--main-seed') + 1], 10)
        self.assertEqual(training[training.index('--eval-seed-offset') + 1], 10)
        self.assertEqual(training[training.index('--seeds') + 1], 3)
        self.assertEqual(training[training.index('--method-order') + 1], 'own-first')
        self.assertNotIn('--quick', training)
        self.assertEqual(events[1][2], 'verify_comparison.py')
        self.assertEqual(events[2], ('export', run, ROOT / 'exports/test-main-10.zip'))
        self.assertEqual(events[3][0], 'download')

    def test_bootstrap_checks_hash_before_unpacking(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive, bundle = self.make_bundle(directory, {'src/example.py': b'pass\n'})
            archive.write_bytes(archive.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'разных сборок'):
                open_project(None, archive, bundle['sha256'])
            self.assertFalse(any(directory.glob('tabpack-code-*')))

    def test_bootstrap_rejects_traversal_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive, bundle = self.make_bundle(directory, {'../outside.py': b'pass\n'})
            with self.assertRaisesRegex(ValueError, 'Небезопасный путь'):
                open_project(None, archive, bundle['sha256'])
            self.assertFalse((directory.parent / 'outside.py').exists())
            self.assertFalse(any(directory.glob('tabpack-code-*')))

    def test_source_bundle_excludes_data_results_and_private_draft(self):
        files = source_files()
        self.assertIn('src/notebook_tools.py', files)
        self.assertIn('data/california/SOURCE.json', files)
        self.assertIn('data/higgs/SOURCE.json', files)
        self.assertNotIn('docs/CONTRIBUTIONS_AND_PLAN.md', files)
        self.assertFalse(
            any(
                name.startswith('results/') or name.endswith(('.npy', '.pt', '.npz'))
                for name in files
            )
        )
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
            self.assertEqual(
                json.loads((root / 'arguments.json').read_text()), ['--output', 'path with spaces']
            )

    def test_export_is_complete_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / 'results/main-0'
            run.mkdir(parents=True)
            (run / 'verification.json').write_text(
                json.dumps({'status': 'passed', 'prediction_files_checked': 6})
            )
            (run / 'predictor.pt').write_bytes(b'trusted-test-artifact')
            archive = root / 'exports/repeat.zip'
            export_full_repeat(run, archive)
            with zipfile.ZipFile(archive) as saved:
                self.assertIsNone(saved.testzip())
                manifest = json.loads(saved.read('main-0/SHA256.json'))
                self.assertEqual(
                    hashlib.sha256(saved.read('main-0/predictor.pt')).hexdigest(),
                    manifest['predictor.pt'],
                )
            before = archive.read_bytes()
            with self.assertRaises(FileExistsError):
                export_full_repeat(run, archive)
            self.assertEqual(archive.read_bytes(), before)

    def test_export_refuses_unverified_repeat(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'verification.json').write_text(
                json.dumps({'status': 'failed', 'prediction_files_checked': 6})
            )
            with self.assertRaises(ValueError):
                export_full_repeat(root, root / 'should-not-exist.zip')
            self.assertFalse((root / 'should-not-exist.zip').exists())


if __name__ == '__main__':
    unittest.main()
