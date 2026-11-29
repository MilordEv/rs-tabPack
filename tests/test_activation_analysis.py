"""Analytical checks for ensemble diversity and strict artifact manifests; no training."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from verify_activation_study import diversity, verify_marker


class DiversityTests(unittest.TestCase):
    def test_opposite_errors_cancel_in_mean(self):
        y = np.zeros(3)
        members = np.array([[-1., 1.], [0., 0.], [1., -1.]])
        result = diversity(y, members.mean(axis=1), members)
        self.assertEqual(result['ensemble_rmse'], 0)
        self.assertAlmostEqual(result['mean_individual_rmse'], np.sqrt(2 / 3))
        self.assertAlmostEqual(result['ensemble_gain_vs_mean_individual_rmse'], np.sqrt(2 / 3))
        self.assertAlmostEqual(result['mean_pairwise_residual_correlation'], -1)
        self.assertEqual(result['valid_correlation_pairs'], 1)
        self.assertAlmostEqual(result['mean_prediction_disagreement_std'], 2 / 3)

    def test_singleton_and_constant_residual_have_no_correlation(self):
        y = np.arange(3.)
        members = (y + 1)[:, None]
        result = diversity(y, members[:, 0], members)
        self.assertIsNone(result['mean_pairwise_residual_correlation'])
        self.assertEqual(result['mean_prediction_disagreement_std'], 0)
        self.assertEqual(result['constant_residual_members'], 1)
        self.assertEqual(result['ensemble_gain_vs_mean_individual_rmse'], 0)

    def test_identical_nonconstant_errors_have_correlation_one(self):
        members = np.column_stack([np.arange(3.), np.arange(3.)])
        result = diversity(np.zeros(3), members[:, 0], members)
        self.assertAlmostEqual(result['mean_pairwise_residual_correlation'], 1)
        self.assertEqual(result['mean_prediction_disagreement_std'], 0)
        self.assertEqual(result['valid_correlation_pairs'], 1)

    def test_constant_residual_pairs_are_excluded_not_zero_filled(self):
        members = np.column_stack([np.ones(3), np.arange(3.), -np.arange(3.)])
        result = diversity(np.zeros(3), members.mean(axis=1), members)
        self.assertEqual(result['total_checkpoint_pairs'], 3)
        self.assertEqual(result['valid_correlation_pairs'], 1)
        self.assertAlmostEqual(result['mean_pairwise_residual_correlation'], -1)
        self.assertEqual(result['constant_residual_members'], 1)

    def test_nonfinite_member_predictions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            diversity(np.zeros(2), np.zeros(2), np.array([[1.], [np.nan]]))


class ManifestTests(unittest.TestCase):
    def test_valid_manifest_then_missing_member_and_empty_manifest_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'model').write_bytes(b'complete')
            marker = {'fingerprint': 'a', 'files': {'model': hashlib.sha256(b'complete').hexdigest()}}
            (root / 'run-complete.json').write_text(json.dumps(marker))
            self.assertEqual(verify_marker(root, 'run', ['model'], 'a')['files_checked'], 1)
            (root / 'model').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing or changed'):
                verify_marker(root, 'run', ['model'], 'a')
            marker['files'] = {}
            (root / 'run-complete.json').write_text(json.dumps(marker))
            with self.assertRaisesRegex(ValueError, 'Wrong completion file set'):
                verify_marker(root, 'run', ['model'], 'a')


if __name__ == '__main__':
    unittest.main()
