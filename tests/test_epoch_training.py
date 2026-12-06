"""CPU equivalence checks for the execution-strategy experiment."""

import copy
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from epoch_training import _EpochEngine, train_epoch_mode
from tabpack_own import PackedMLP


def configurations():
    return [
        {
            'model': {'n_blocks': depth, 'dropout': dropout},
            'optimizer': {'muon_lr': 0.003, 'adamw_lr': 0.002, 'weight_decay': 0.01},
        }
        for depth, dropout in [(1, 0.2), (2, 0.35), (3, 0.1)]
    ]


class EpochTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(172)
        self.hp = configurations()
        self.initial = PackedMLP(
            self.hp, n_features=3, width=[4, 6, 8], activation=['relu', 'gelu', 'silu']
        )
        self.x, self.y = torch.randn(13, 3), torch.randn(13, 1)

    def engines(self):
        return [
            _EpochEngine(copy.deepcopy(self.initial), self.hp, 'float32', seed=73, execution=mode)
            for mode in ('packed', 'sequential')
        ]

    def assert_member_parity(self, packed, sequential):
        packed.model.eval()
        sequential.model.eval()
        torch.testing.assert_close(
            packed.model(self.x), sequential.model(self.x), rtol=2e-5, atol=2e-6
        )
        for index in range(len(packed.ids)):
            p = packed.model.export_member(index)
            s = sequential.model.export_member(index)
            for key, value in p.state_dict().items():
                torch.testing.assert_close(value, s.state_dict()[key], rtol=2e-5, atol=2e-6)

    def test_initialization_and_multiple_epochs_with_dropout(self):
        packed, sequential = self.engines()
        self.assertEqual(packed.initial_hash, sequential.initial_hash)
        self.assert_member_parity(packed, sequential)
        for _ in range(3):
            p_loss, p_steps = packed.train_epoch(self.x, self.y, 5)
            s_loss, s_steps = sequential.train_epoch(self.x, self.y, 5)
            self.assertEqual(p_steps, s_steps)
            torch.testing.assert_close(p_loss, s_loss, rtol=2e-5, atol=2e-6)
            self.assert_member_parity(packed, sequential)
            self.assertEqual(
                packed.audit()['random_stream_states_sha256'],
                sequential.audit()['random_stream_states_sha256'],
            )

    def test_sequential_finishes_all_batches_before_next_model(self):
        _, sequential = self.engines()
        order = []
        hooks = [
            model.register_forward_pre_hook(lambda module, args, i=i: order.append(i))
            for i, model in enumerate(sequential.model.models)
        ]
        try:
            sequential.train_epoch(self.x, self.y, 5)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(order, [0, 0, 0, 1, 1, 1, 2, 2, 2])

    def test_pruning_preserves_optimizer_and_random_streams(self):
        packed, sequential = self.engines()
        for engine in (packed, sequential):
            engine.train_epoch(self.x, self.y, 5)
            engine.subset([0, 2])
            self.assertEqual(engine.ids, [0, 2])
            engine.train_epoch(self.x, self.y, 5)
        self.assert_member_parity(packed, sequential)
        for key in ('random_stream_states_sha256', 'optimizer_steps_by_model', 'epoch_orders'):
            self.assertEqual(packed.audit()[key], sequential.audit()[key])
        self.assertEqual(packed.audit()['optimizer_steps_by_model'], {0: 6, 1: 3, 2: 6})

    def test_online_selection_shares_epoch_boundaries(self):
        data = {
            'train': {'x_num': self.x, 'y': self.y},
            'val': {'x_num': self.x[:7], 'y': self.y[:7]},
        }
        results = [
            train_epoch_mode(
                data,
                self.hp,
                seed=9,
                device='cpu',
                execution=mode,
                width=[4, 6, 8],
                max_epochs=3,
                batch_size=5,
                muon_dtype='float32',
                print_progress=False,
            )
            for mode in ('packed', 'sequential')
        ]
        p, s = results
        self.assertEqual(p['selected_indices'], s['selected_indices'])
        self.assertEqual(p['member_steps'], s['member_steps'])
        self.assertEqual(p['n_epochs'], s['n_epochs'])
        self.assertAlmostEqual(p['validation_rmse'], s['validation_rmse'], places=5)
        torch.testing.assert_close(p['predictor'](self.x), s['predictor'](self.x))

    def test_invalid_mode_fails_before_training(self):
        with self.assertRaisesRegex(ValueError, 'execution'):
            train_epoch_mode({}, [], seed=0, device='cpu', execution='unknown')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA parity requires a GPU')
    def test_cuda_fixed_work_fp32_and_bfloat16_observed_differences(self):
        """Three full epochs, dropout, heterogeneous embedding/depth/width.

        FP32 must remain numerically close. BF16 is an observation, not an
        assertion of exact equality: different batch kernels can amplify small
        rounding differences through Muon's Newton–Schulz iterations.
        """
        hp = copy.deepcopy(self.hp)
        for config, dim in zip(hp, (2, 3, 4)):
            config['model']['numerical_embeddings'] = {'d_embedding': dim, 'init_scale': 0.2}
        initial = PackedMLP(hp, n_features=3, width=[8, 12, 16]).cuda()
        with torch.no_grad():
            initial.embeddings.affine_weight.fill_(0.1)
            initial.embeddings.affine_bias.fill_(0.1)
        x, y = self.x.cuda(), self.y.cuda()
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            for dtype in ('float32', 'bfloat16'):
                with self.subTest(muon_dtype=dtype):
                    packed, sequential = [
                        _EpochEngine(copy.deepcopy(initial), hp, dtype, seed=73, execution=mode)
                        for mode in ('packed', 'sequential')
                    ]
                    for _ in range(3):
                        packed.train_epoch(x, y, 5)
                        sequential.train_epoch(x, y, 5)
                    packed.model.eval()
                    sequential.model.eval()
                    with torch.inference_mode():
                        p, s = packed.model(x), sequential.model(x)
                    self.assertTrue(torch.isfinite(p).all())
                    self.assertTrue(torch.isfinite(s).all())
                    parameter_diff = max(
                        float(
                            (value - sequential.model.export_member(i).state_dict()[key])
                            .abs()
                            .max()
                        )
                        for i in range(len(hp))
                        for key, value in packed.model.export_member(i).state_dict().items()
                    )
                    print(
                        f'CUDA parity {dtype}: prediction_max_abs={float((p-s).abs().max()):.9g}, '
                        f'parameter_max_abs={parameter_diff:.9g}',
                        flush=True,
                    )
                    self.assertEqual(packed.steps, sequential.steps)
                    self.assertEqual(
                        packed.audit()['random_stream_states_sha256'],
                        sequential.audit()['random_stream_states_sha256'],
                    )
                    if dtype == 'float32':
                        torch.testing.assert_close(p, s, rtol=3e-4, atol=3e-5)
                        self.assertLess(parameter_diff, 3e-4)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
            torch.backends.cudnn.allow_tf32 = old_cudnn_tf32


if __name__ == '__main__':
    unittest.main()
