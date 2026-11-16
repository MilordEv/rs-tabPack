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

    def compare(self, dtype):
        depths, widths, dimensions = [1, 3, 2], [8, 12, 16], [8, 12, 16]
        adam_lrs, muon_lrs, decays = [0.001, 0.003, 0.0007], [0.01, 0.02, 0.004], [0.02, 0.1, 0.007]
        hps = [
            {'model': {'n_blocks': depth, 'dropout': 0.0,
                       'numerical_embeddings': {'d_embedding': dimension, 'init_scale': 0.1}},
             'optimizer': {'adamw_lr': adam_lr, 'muon_lr': muon_lr, 'weight_decay': decay}}
            for depth, dimension, adam_lr, muon_lr, decay in zip(depths, dimensions, adam_lrs, muon_lrs, decays)
        ]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            own = PackedMLP(hps, n_features=4, width=widths,
                            shape_bounds={'n_blocks': 4, 'width': 20, 'd_embedding': 20}).eval()
            reference = self.reference_nn.TabPack(
                n_numerical_features=4, categorical_cardinalities=[], d_out=1,
                n_blocks=depths, d_block=widths, dropout=[0.0] * 3,
                max_n_blocks=4, max_d_block=20,
                numerical_embeddings={'type': self.reference_nn.CosineEmbeddingsPack,
                                      'd_embedding': dimensions, 'max_d_embedding': 20,
                                      'init_scale': [0.1] * 3}, pack_size=3,
            ).eval()
            with torch.no_grad():
                # Zero affine initialization would hide feature-stride and padding bugs.
                own.embeddings.affine_weight.normal_()
                own.embeddings.affine_bias.normal_()
                for _, ours, theirs in self.parameter_pairs(own, reference):
                    theirs.copy_(ours)
            inputs = torch.randn(7, 4)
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
                        torch.testing.assert_close(ours.grad, theirs.grad, rtol=1e-5, atol=1e-6)
                        differences.append((ours.grad - theirs.grad).abs().max().item())
                    gradient_differences.append(max(differences))
                    optimizer.step()
                    reference_optimizer.step()
                    differences = []
                    for _, ours, theirs in self.parameter_pairs(own, reference):
                        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=2e-6)
                        differences.append((ours - theirs).abs().max().item())
                    parameter_differences.append(max(differences))
            self.measurements[dtype] = {
                'status': 'passed', 'device': 'cpu', 'torch': torch.__version__,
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


if __name__ == '__main__':
    unittest.main()
