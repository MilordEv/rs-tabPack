"""Checks of exact-cardinality selection and actual checkpoint repacking."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_compression_study import exact_greedy, select_validation, compressed_payload
sys.path.insert(0, str(ROOT / 'src'))
from tabpack_own import PackedMLP
from own_training import EnsemblePredictor


class CompressionTests(unittest.TestCase):
    def test_exact_cardinality_keeps_worse_additions_and_breaks_ties_by_column(self):
        # Model zero is perfect; every additional model must worsen the score.
        members = np.column_stack([np.zeros(6), np.ones(6), np.ones(6), np.full(6, 2.)])
        selected, trace = exact_greedy(members, np.zeros(6), 4)
        self.assertEqual(selected, [0, 1, 2, 3])
        self.assertEqual(len(trace), 4)
        self.assertGreater(trace[1]['validation_rmse'], trace[0]['validation_rmse'])

    def test_policy_uses_validation_and_does_not_change_fixed_conditions(self):
        # All subsets have the same quality; the smallest condition is selected.
        selection = select_validation(np.ones((8, 6)), np.zeros(8), 10)
        self.assertEqual(selection['validation_policy_size_label'], '1')
        self.assertEqual(selection['conditions'], {'1': [0], '2': [0, 1], '4': [0, 1, 2, 3], 'full': list(range(6))})
        with self.assertRaises(ValueError):
            exact_greedy(np.ones((8, 3)), np.zeros(8), 4)

    def test_repacked_checkpoint_values_and_predictions_match_selected_columns(self):
        hp = [{'model': {'n_blocks': depth, 'dropout': .1, 'numerical_embeddings': {'d_embedding': dim, 'init_scale': .1}},
               'optimizer': {'adamw_lr': .001, 'weight_decay': .01, 'muon_lr': .01}}
              for depth, dim in [(1, 8), (3, 16), (2, 12)]]
        torch.manual_seed(1)
        pack = PackedMLP(hp, n_features=3, d_out=1, width=[16, 32, 24], activation='relu').eval()
        parent = {'predictor': EnsemblePredictor(pack).eval(), 'hyperparameters': pack.hyperparameters,
                  'selected_indices': [4, 4, 8], 'member_steps': [10, 20, 30]}
        output = compressed_payload(parent, [2, 0])
        self.assertEqual(output['selected_indices'], [8, 4])
        self.assertEqual(output['member_steps'], [30, 10])
        self.assertLess(output['predictor'].model_pack.parameter_count(logical=False), pack.parameter_count(logical=False))
        x = torch.randn(19, 3)
        with torch.inference_mode():
            expected = pack(x)[[2, 0]].mean(dim=0)
            actual = output['predictor'](x)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
        for new_id, old_id in enumerate([2, 0]):
            old = pack.export_member(old_id).state_dict()
            new = output['predictor'].model_pack.export_member(new_id).state_dict()
            self.assertEqual(old.keys(), new.keys())
            for name in old:
                torch.testing.assert_close(new[name], old[name], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
