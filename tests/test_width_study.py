"""Checks of paired widths, initialization audit and result integrity."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_width_study import (
    WIDTHS, execution_order, initial_parameter_audit, mark_complete,
    phase_complete, sample_hyperparameters,
)
from tabpack_own import PackedMLP


class WidthStudyTests(unittest.TestCase):
    def test_each_seed_has_every_width_and_each_width_has_every_position(self):
        order = execution_order([10, 20, 30])
        self.assertEqual(len(order), 9)
        for seed in (10, 20, 30):
            self.assertEqual({r['width'] for r in order if r['selection_seed'] == seed}, set(WIDTHS))
        for position in range(3):
            self.assertEqual({order[start + position]['width'] for start in (0, 3, 6)}, set(WIDTHS))

    def test_width_audit_is_repeatable_preserves_rng_and_counts_real_padding(self):
        hyperparameters = sample_hyperparameters(3, 10)
        torch.manual_seed(927)
        original_state = torch.random.get_rng_state().clone()
        audits = [initial_parameter_audit(hyperparameters, 10, width, 8, torch.device('cpu'))
                  for width in WIDTHS]
        self.assertTrue(torch.equal(original_state, torch.random.get_rng_state()))
        self.assertEqual(len({item['sha256'] for item in audits}), 3)
        self.assertEqual(audits[0], initial_parameter_audit(hyperparameters, 10, WIDTHS[0], 8, torch.device('cpu')))
        for width, audit in zip(WIDTHS, audits):
            model = PackedMLP(hyperparameters, n_features=8, d_out=1, width=width, activation='relu')
            self.assertEqual(audit['logical_parameters'], model.parameter_count(logical=True))
            self.assertEqual(audit['physical_parameters'], sum(p.numel() for p in model.parameters()))
            self.assertGreaterEqual(audit['physical_parameters'], audit['logical_parameters'])
        self.assertLess(audits[0]['logical_parameters'], audits[1]['logical_parameters'])
        self.assertLess(audits[1]['logical_parameters'], audits[2]['logical_parameters'])

    def test_truncated_completed_artifact_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'row.json').write_text('{}')
            mark_complete(directory, 'run', ['row.json'], 'config')
            with self.assertRaisesRegex(ValueError, 'Wrong artifact set'):
                phase_complete(directory, 'run', ['row.json', 'predictor.pt'], 'config')


if __name__ == '__main__':
    unittest.main()
