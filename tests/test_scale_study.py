"""Fast checks of study persistence; no models are trained."""
import importlib.util
import fcntl
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    'scale_study', Path(__file__).resolve().parents[1] / 'scripts/run_scale_study.py')
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


class PersistenceTest(unittest.TestCase):
    def test_second_study_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('scripts/run_scale_study.py', 'scripts/run_colab_reproduction.py',
                         'src/seminar_tabpack.py', 'vendor/SOURCE.json', 'data/california/SOURCE.json'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('test')
            (root / 'results').mkdir()
            with (root / 'results/.scale_study.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(study, 'ROOT', root), patch.object(sys, 'argv', ['study']):
                    with self.assertRaisesRegex(RuntimeError, 'Another scale study'):
                        study.main()

    def test_resume_preserves_all_completed_rows_and_rejects_foreign_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=root / 'study', main_seeds=[0, 10],
                                   models=[16, 32], evaluation_seeds=2, device='cpu', threads=1)
            config = {'test_configuration': 1}
            calls = []

            def fake_run(command, **kwargs):
                n = int(command[command.index('--n-models') + 1])
                seed = int(command[command.index('--main-seed') + 1])
                calls.append((seed, n))
                run = root / f'run-{seed}-{n}'
                run.mkdir(exist_ok=True)
                (run / 'config.json').write_text(json.dumps({'n_models': n, 'main_seed': seed}))
                (run / 'summary.json').write_text(json.dumps({
                    'status': 'passed', 'quick_test': False, 'test_rmse_by_seed': [{}, {}],
                    'test_rmse_mean': 0.4, 'test_rmse_std_ddof0': 0.01,
                    'main': {'wall_seconds': 1, 'peak_cuda_allocated_mib': None,
                             'peak_cuda_reserved_mib': None}}))
                pointer = Path(command[command.index('--result-pointer') + 1])
                pointer.write_text(json.dumps({'run_dir': str(run)}))

            with patch.object(study, 'ROOT', root), patch.object(study.subprocess, 'run', side_effect=fake_run):
                study.run_study(args, config)
                table = args.output / 'per_selection.csv'
                self.assertEqual(len(table.read_text().splitlines()), 5)
                calls.clear()

                def interrupted(command, **kwargs):
                    if calls:
                        raise RuntimeError('interrupted')
                    fake_run(command, **kwargs)

                with patch.object(study.subprocess, 'run', side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                        study.run_study(args, config)
                self.assertEqual(len(table.read_text().splitlines()), 5)
                with self.assertRaisesRegex(ValueError, 'different study'):
                    study.run_study(args, {'test_configuration': 2})


if __name__ == '__main__':
    unittest.main()
