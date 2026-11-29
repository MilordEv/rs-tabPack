"""Check interrupted/corrupted comparison artifacts and predictor preservation.

These tests use temporary files and a small CPU linear layer; no experiment is run.
"""

from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from run_comparison import comparison_lock, mark_complete, save_predictor, verify_complete


class ComparisonArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.fingerprint = 'configuration-a'
        self.artifact = self.directory / 'predictions.bin'
        self.artifact.write_bytes(b'completed predictions')

    def complete(self):
        mark_complete(self.directory, 'seed-1', [self.artifact.name], self.fingerprint)

    def test_parallel_run_is_rejected_and_lock_is_released_after_failure(self):
        with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
            with comparison_lock(self.directory):
                with self.assertRaisesRegex(RuntimeError, 'comparison'):
                    with comparison_lock(self.directory):
                        self.fail('A second run acquired the held lock')
                raise RuntimeError('simulated interruption')
        # An interrupted process must not leave a persistent ownership claim.
        with comparison_lock(self.directory):
            pass

    def test_files_without_completion_marker_are_not_resumable(self):
        self.assertFalse(verify_complete(self.directory, 'seed-1', self.fingerprint))

    def test_completed_phase_can_be_verified_repeatedly_without_changes(self):
        self.complete()
        before = {p.name: p.read_bytes() for p in self.directory.iterdir()}
        self.assertTrue(verify_complete(self.directory, 'seed-1', self.fingerprint))
        self.assertTrue(verify_complete(self.directory, 'seed-1', self.fingerprint))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.directory.iterdir()})

    def test_corrupted_artifact_is_rejected(self):
        self.complete()
        self.artifact.write_bytes(b'altered predictions')
        with self.assertRaisesRegex(ValueError, 'Incomplete or altered artifact'):
            verify_complete(self.directory, 'seed-1', self.fingerprint)

    def test_missing_artifact_is_rejected(self):
        self.complete()
        self.artifact.unlink()
        with self.assertRaisesRegex(ValueError, 'Incomplete or altered artifact'):
            verify_complete(self.directory, 'seed-1', self.fingerprint)

    def test_foreign_fingerprint_is_rejected(self):
        self.complete()
        with self.assertRaisesRegex(ValueError, 'Foreign configuration'):
            verify_complete(self.directory, 'seed-1', 'configuration-b')

    def test_incomplete_write_does_not_create_a_completion_marker(self):
        with self.assertRaises(FileNotFoundError):
            mark_complete(self.directory, 'seed-1',
                          [self.artifact.name, 'missing-model.pt'], self.fingerprint)
        self.assertFalse((self.directory / 'seed-1-complete.json').exists())

    def test_cpu_predictor_roundtrip_preserves_predictions_and_original_model(self):
        predictor = nn.Linear(3, 1).train()
        with torch.no_grad():
            predictor.weight.copy_(torch.tensor([[0.5, -1.0, 2.0]]))
            predictor.bias.fill_(0.25)
        inputs = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0]])
        expected = predictor(inputs).detach().clone()
        metadata = {
            'selected_hyperparameters': [{'optimizer': {'adamw_lr': 0.001}}],
            'shape_bounds': {'width': 3},
            'selected_indices': [7],
            'member_steps': [53],
        }
        path = self.directory / 'predictor.pt'
        save_predictor(path, {'predictor': predictor, **metadata})
        self.assertTrue(predictor.training)
        torch.testing.assert_close(predictor(inputs), expected, rtol=0, atol=0)

        # The file must contain an independent snapshot, not a live model reference.
        with torch.no_grad():
            predictor.weight.zero_()
        saved = torch.load(path, map_location='cpu', weights_only=False)
        restored = saved['predictor']
        self.assertFalse(restored.training)
        self.assertTrue(all(p.device.type == 'cpu' for p in restored.parameters()))
        torch.testing.assert_close(restored(inputs), expected, rtol=0, atol=0)
        self.assertEqual(saved['hyperparameters'], metadata['selected_hyperparameters'])
        for name in ('shape_bounds', 'selected_indices', 'member_steps'):
            self.assertEqual(saved[name], metadata[name])
        self.assertFalse(path.with_suffix('.pt.tmp').exists())


if __name__ == '__main__':
    unittest.main()
