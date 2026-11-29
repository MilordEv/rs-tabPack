"""Fair-initialization and prediction-layout checks for the activation study."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from run_activation_study import (
    initial_parameter_hash, mark_complete, phase_complete,
    predict_members, sample_hyperparameters,
)
from own_training import EnsemblePredictor


class KnownMemberPack(nn.Module):
    def forward(self, features):
        return torch.stack((features[:, :1], 2 * features[:, :1] + 1))


class ActivationStudyTests(unittest.TestCase):
    def test_activation_change_preserves_initial_parameters_and_rng_state(self):
        hps = sample_hyperparameters(3, 10)
        torch.manual_seed(927)
        before = torch.random.get_rng_state().clone()
        hashes = [initial_parameter_hash(hps, 10, 32, activation, 8, torch.device('cpu'))
                  for activation in ('relu', 'gelu', 'silu')]
        self.assertEqual(len(set(hashes)), 1)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        other = initial_parameter_hash(hps, 20, 32, 'relu', 8, torch.device('cpu'))
        self.assertNotEqual(other, hashes[0])

    def test_member_outputs_preserve_row_order_units_and_ensemble(self):
        predictor = EnsemblePredictor(KnownMemberPack())
        # More than a batch checks that concatenation is along rows, not members.
        features = torch.arange(520, dtype=torch.float32)[:, None] / 100
        preprocessing = {'y_mean': 2.0, 'y_std': 3.0}
        ensemble, members = predict_members(predictor, features, preprocessing, torch.device('cpu'))
        self.assertEqual(members.shape, (520, 2))
        expected_members = np.column_stack((features[:, 0].numpy(), 2 * features[:, 0].numpy() + 1)) * 3 + 2
        np.testing.assert_array_equal(members, expected_members)
        expected_ensemble = predictor(features).numpy().reshape(-1) * 3 + 2
        np.testing.assert_array_equal(ensemble, expected_ensemble)
        np.testing.assert_allclose(ensemble, members.mean(axis=1), atol=2e-6, rtol=0)

    def test_phase_with_truncated_manifest_cannot_be_resumed(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'row.json').write_text('{}')
            mark_complete(directory, 'run', ['row.json'], 'same-config')
            with self.assertRaisesRegex(ValueError, 'Wrong artifact set'):
                phase_complete(directory, 'run', ['row.json', 'predictor.pt'], 'same-config')


if __name__ == '__main__':
    unittest.main()
