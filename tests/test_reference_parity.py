"""Small numerical comparisons against the pinned author implementation.

The reference is imported only in these tests. These checks establish local
forward/update equivalence, not reproduction of a trained model's paper score.
Run: python -m unittest discover -s tests -p 'test_reference_parity.py' -v
"""

import contextlib
import inspect
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'vendor' / 'tabpack' / 'src'
sys.path.insert(0, str(ROOT / 'src'))

from tabpack_own import PackedMLP, PackedMuonAdamW
from own_training import greedy_ensemble


class ReferenceParityTests(unittest.TestCase):
    """Copy identical weights, then compare three heterogeneous optimizer steps."""

    measurements = {}

    @classmethod
    def setUpClass(cls):
        if not all((REFERENCE / 'tabpackage' / name).is_file()
                   for name in ('nn.py', 'optim.py', '_training.py')):
            raise unittest.SkipTest('The pinned vendor/tabpack reference is not present')
        sys.path.insert(0, str(REFERENCE))
        import tabpackage.nn
        import tabpackage.optim
        from tabpackage._training import make_optimizer_pack

        cls.reference_nn = tabpackage.nn
        cls.reference_optim = tabpackage.optim
        cls.make_reference_optimizer = staticmethod(make_optimizer_pack)
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    @staticmethod
    def parameter_pairs(own, reference):
        result = []
        for ours, theirs in [('weight', 'weight'), ('bias', 'bias'),
                             ('affine_weight', 'elementwise_affine_weight'),
                             ('affine_bias', 'elementwise_affine_bias')]:
            result.append((f'embeddings.{ours}', getattr(own.embeddings, ours),
                           getattr(reference.num_module, theirs)))
        for index, (ours, theirs) in enumerate(zip(own.blocks, reference.backbone.blocks)):
            result.extend([(f'blocks.{index}.weight', ours.weight, theirs.linear.weight),
                           (f'blocks.{index}.bias', ours.bias, theirs.linear.bias)])
        result.extend([('head.weight', own.head.weight, reference.output.weight),
                       ('head.bias', own.head.bias, reference.output.bias)])
        return result

    def compare(self, dtype, representative=False):
        depths, widths, dimensions = (
            ([1, 3, 2], [64, 128, 384], [8, 16, 32]) if representative
            else ([1, 3, 2], [8, 12, 16], [8, 12, 16])
        )
        features = 8 if representative else 4
        bounds = {'n_blocks': 3, 'width': 384, 'd_embedding': 32} if representative else {
            'n_blocks': 4, 'width': 20, 'd_embedding': 20}
        adam_lrs, muon_lrs, decays = [0.001, 0.003, 0.0007], [0.01, 0.02, 0.004], [0.02, 0.1, 0.007]
        hps = [
            {'model': {'n_blocks': depth, 'dropout': 0.0,
                       'numerical_embeddings': {'d_embedding': dimension, 'init_scale': 0.1}},
             'optimizer': {'adamw_lr': adam_lr, 'muon_lr': muon_lr, 'weight_decay': decay}}
            for depth, dimension, adam_lr, muon_lr, decay in zip(depths, dimensions, adam_lrs, muon_lrs, decays)
        ]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            own = PackedMLP(hps, n_features=features, width=widths, shape_bounds=bounds).eval()
            reference = self.reference_nn.TabPack(
                n_numerical_features=features, categorical_cardinalities=[], d_out=1,
                n_blocks=depths, d_block=widths, dropout=[0.0] * 3,
                max_n_blocks=bounds['n_blocks'], max_d_block=bounds['width'],
                numerical_embeddings={'type': self.reference_nn.CosineEmbeddingsPack,
                                      'd_embedding': dimensions, 'max_d_embedding': bounds['d_embedding'],
                                      'init_scale': [0.1] * 3}, pack_size=3,
            ).eval()
            with torch.no_grad():
                # Zero affine initialization would hide feature-stride and padding bugs.
                own.embeddings.affine_weight.normal_()
                own.embeddings.affine_bias.normal_()
                for _, ours, theirs in self.parameter_pairs(own, reference):
                    theirs.copy_(ours)
            inputs = torch.randn(7, features)
            targets = torch.randn(3, 7, 1)
            actual, expected = own(inputs), reference(inputs, None)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
            forward_difference = (actual - expected).abs().max().item()

            patch = contextlib.nullcontext()
            if dtype == 'float32':
                # Adapt only the reference's cast, retaining its independent formula.
                source = inspect.getsource(self.reference_optim._zeropower_via_newtonschulz5)
                self.assertEqual(source.count('X = G.bfloat16()'), 1)
                namespace = {'torch': torch}
                exec(source.replace('X = G.bfloat16()', 'X = G.float()'), namespace)
                patch = mock.patch.object(self.reference_optim, '_zeropower_via_newtonschulz5',
                                          namespace['_zeropower_via_newtonschulz5'])
            optimizer = PackedMuonAdamW(own, hps, muon_dtype=dtype)
            with patch:
                reference_optimizer = self.make_reference_optimizer(
                    reference, type=self.reference_optim.MuonAdamWPack,
                    adamw_lr=adam_lrs, muon_lr=muon_lrs, weight_decay=decays,
                )
                parameter_differences, gradient_differences = [], []
                for _ in range(3):
                    optimizer.zero_grad()
                    reference_optimizer.zero_grad()
                    (own(inputs) - targets).square().mean((1, 2)).sum().backward()
                    (reference(inputs, None) - targets).square().mean((1, 2)).sum().backward()
                    differences = []
                    for name, ours, theirs in self.parameter_pairs(own, reference):
                        self.assertIsNotNone(ours.grad, name)
                        self.assertIsNotNone(theirs.grad, name)
                        if not representative:
                            torch.testing.assert_close(ours.grad, theirs.grad, rtol=1e-5, atol=1e-6)
                        differences.append((ours.grad - theirs.grad).abs().max().item())
                    gradient_differences.append(max(differences))
                    optimizer.step()
                    reference_optimizer.step()
                    differences = []
                    for _, ours, theirs in self.parameter_pairs(own, reference):
                        if not representative:
                            torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=2e-6)
                        differences.append((ours - theirs).abs().max().item())
                    parameter_differences.append(max(differences))
            self.measurements[f'{dtype}_representative' if representative else dtype] = {
                'status': 'measured_unverified' if representative else 'passed', 'device': 'cpu', 'torch': torch.__version__,
                'initial_max_forward_difference': forward_difference,
                'max_gradient_difference_by_step': gradient_differences,
                'max_parameter_difference_by_step': parameter_differences,
                'depths': depths, 'widths': widths, 'embedding_dimensions': dimensions,
                'padding_bounds': own.shape_bounds, 'optimizer_steps': 3,
                'note': 'Same copied initial weights; local numerical test, not a paper-score experiment.',
            }

    def test_three_bfloat16_muon_adamw_steps_match_reference(self):
        self.compare('bfloat16')

    def test_three_float32_muon_adamw_steps_match_reference(self):
        self.compare('float32')

    @unittest.expectedFailure
    def test_three_bfloat16_steps_with_california_sized_dimensions(self):
        """Known unresolved numerical divergence at realistic model dimensions."""
        self.compare('bfloat16', representative=True)
        differences = self.measurements['bfloat16_representative']['max_parameter_difference_by_step']
        self.assertLessEqual(max(differences), 2e-6)

    def test_greedy_selection_matches_reference_on_fixed_candidate_pools(self):
        """The online trainer's selection primitive must use the same candidates."""
        import tabpackage.ensemble
        generator = torch.Generator().manual_seed(2026)
        for count, objects, max_size in [(2, 7, 2), (8, 15, 3), (12, 23, 12)]:
            for _ in range(10):
                predictions = torch.randn(count, objects, 1, generator=generator)
                target = torch.randn(objects, 1, generator=generator)
                ours, our_rmse = greedy_ensemble(predictions, target, max_size=max_size)
                reference, _ = tabpackage.ensemble.greedy_ensemble(
                    predictions,
                    score_fn=lambda x: -(x - target).square().flatten(1).mean(1).sqrt(),
                    max_ensemble_size=max_size,
                    with_replacement=False,
                )
                # Reference returns selected IDs in input order, while ours
                # returns greedy selection order; only membership affects mean.
                self.assertEqual(sorted(ours), reference.tolist())
                expected_rmse = (predictions[reference].mean(0) - target).square().mean().sqrt()
                torch.testing.assert_close(torch.tensor(our_rmse), expected_rmse, rtol=1e-6, atol=1e-7)

    def test_greedy_exact_tie_breaking_is_known_to_differ(self):
        """Document a real distinction without claiming full training parity."""
        import tabpackage.ensemble
        predictions = torch.tensor([[[1.0], [2.0]], [[0.0], [-3.0]],
                                    [[-2.0], [-1.0]], [[-2.0], [3.0]]])
        target = torch.zeros(2, 1)
        ours, _ = greedy_ensemble(predictions, target, max_size=2)
        reference, _ = tabpackage.ensemble.greedy_ensemble(
            predictions, score_fn=lambda x: -(x - target).square().flatten(1).mean(1).sqrt(),
            max_ensemble_size=2, with_replacement=False)
        self.assertEqual(ours, [0, 1])
        self.assertEqual(reference.tolist(), [0, 2])
        ours_prediction = predictions[ours].mean(0)
        reference_prediction = predictions[reference].mean(0)
        torch.testing.assert_close(ours_prediction.square().mean(), reference_prediction.square().mean())
        self.assertFalse(torch.equal(ours_prediction, reference_prediction))


if __name__ == '__main__':
    unittest.main()
