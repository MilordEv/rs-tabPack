"""Protocol, real-model, integrity and paired-analysis checks; no training."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src'), str(ROOT / 'vendor/tabpack/src')]
from verify_width_study import initialization_audit, validate_model_width, validate_protocol_grid, verify_marker
from summarize_width_study import analyze
from tabpack_own import PackedMLP


class ProtocolTests(unittest.TestCase):
    def test_changed_full_grid_or_epoch_budget_is_rejected(self):
        config = {'widths': [256,384,512], 'activation': 'relu', 'preprocessing_seed': 0,
                  'selection_seeds': [10,20,30], 'n_models': 16, 'quick': False, 'max_epochs': None,
                  'batch_size':256, 'eval_batch_size':512, 'individual_patience':16,
                  'ensemble_patience':32, 'max_ensemble_size':32}
        validate_protocol_grid(config)
        for field, value in [('n_models', 2), ('selection_seeds', [0,1,2]), ('max_epochs', 10), ('activation','gelu')]:
            changed = config | {field:value}
            with self.assertRaises(ValueError):
                validate_protocol_grid(changed)
        validate_protocol_grid(config | {'quick':True, 'n_models':2, 'max_epochs':2})

    def test_manifest_rejects_modified_file_and_omitted_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'model.pt').write_bytes(b'preserved model bytes')
            marker = {'fingerprint':'test', 'files':{'model.pt':hashlib.sha256((root/'model.pt').read_bytes()).hexdigest()}}
            (root/'run-complete.json').write_text(json.dumps(marker))
            verify_marker(root, 'run', ['model.pt'], 'test')
            with self.assertRaises(ValueError):
                verify_marker(root, 'run', ['model.pt','predictions.npz'], 'test')
            (root/'model.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify_marker(root, 'run', ['model.pt'], 'test')


class ModelAuditTests(unittest.TestCase):
    def setUp(self):
        self.hps = [{'model': {'n_blocks':2, 'dropout':.1, 'numerical_embeddings':{'d_embedding':8, 'init_scale':.1}},
                     'optimizer':{'adamw_lr':.001,'weight_decay':.01,'muon_lr':.01}}]

    def test_real_model_width_and_activation_are_checked(self):
        model = PackedMLP(self.hps, n_features=3, d_out=1, width=256, activation='relu')
        validate_model_width(model, 256)
        with self.assertRaises(ValueError):
            validate_model_width(model, 384)
        model.specs[0]['activation'] = 'gelu'
        with self.assertRaises(ValueError):
            validate_model_width(model, 256)

    def test_initialization_is_reproducible_width_specific_and_rng_preserving(self):
        torch.manual_seed(99)
        state = torch.random.get_rng_state().clone()
        small = initialization_audit(self.hps, 10, 256, 3)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(small, initialization_audit(self.hps, 10, 256, 3))
        large = initialization_audit(self.hps, 10, 512, 3)
        self.assertNotEqual(small['sha256'], large['sha256'])
        self.assertGreater(large['logical'], small['logical'])
        self.assertGreaterEqual(small['physical'], small['logical'])


class AnalysisTests(unittest.TestCase):
    def test_paired_ratios_use_matching_seed_and_unmeasured_memory_stays_null(self):
        rows = {}
        for width in (256,384,512):
            for seed in (10,20,30):
                base = {10:1.,20:10.,30:100.}[seed]
                scale = {256:.5,384:1.,512:2.}[width]
                rows[(width,seed)] = {'width':width,'selection_seed':seed,'rmse_test':base*scale,'rmse_val':base*scale,
                    'train_seconds':base*scale,'peak_gpu_allocated_mib':None,'peak_gpu_reserved_mib':None,
                    'inference_batch_seconds':.01*scale,'inference_rows_per_second':512/(.01*scale),
                    'ensemble_members':4,'initial_logical_parameters':100,'initial_physical_parameters':120,
                    'final_logical_parameters':50,'final_physical_parameters':60}
        aggregate, effects = analyze({'selection_seeds':[10,20,30]}, rows)
        self.assertEqual(len(effects),6)
        for effect in effects:
            self.assertEqual(effect['train_seconds_ratio_vs_384'], .5 if effect['width']==256 else 2.)
            self.assertIsNone(effect['peak_gpu_allocated_mib_ratio_vs_384'])
        self.assertTrue(all(r['mean_peak_gpu_allocated_mib'] is None for r in aggregate))
        self.assertEqual(aggregate[1]['std_test_rmse_ddof0'], __import__('statistics').pstdev([1.,10.,100.]))


if __name__ == '__main__':
    unittest.main()
