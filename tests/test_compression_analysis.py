"""Independent compression-selection and integrity regression checks; no training."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from verify_compression_study import (
    check_canonical_labels, check_manifest, check_selection, fingerprint, independent_selection,
)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        # First checkpoint is perfect. Any second one worsens MSE, so a
        # stop-on-no-improvement implementation would incorrectly return K=1.
        self.members = np.array([[0., 2., -2., 3.], [0., 2., -2., 3.]])
        self.labels = np.zeros(2)

    def test_forced_cardinality_and_original_index_tie(self):
        selection = independent_selection(self.members, self.labels)
        self.assertEqual(selection['greedy_columns'], [0, 1, 2, 3])
        self.assertEqual(selection['conditions']['2'], [0, 1])
        self.assertGreater(selection['greedy_trace'][1]['validation_mse'], selection['greedy_trace'][0]['validation_mse'])
        self.assertEqual(selection['validation_policy_size_label'], '1')

    def test_changed_subset_or_policy_is_rejected(self):
        selection = independent_selection(self.members, self.labels)
        self.assertEqual(check_selection(selection, self.members, self.labels)['greedy_columns'], [0, 1, 2, 3])
        changed = deepcopy(selection)
        changed['conditions']['2'] = [0, 2]
        with self.assertRaisesRegex(ValueError, 'conditions differs'):
            check_selection(changed, self.members, self.labels)
        changed = deepcopy(selection)
        changed['validation_policy_size_label'] = 'full'
        with self.assertRaisesRegex(ValueError, 'validation_policy_size_label differs'):
            check_selection(changed, self.members, self.labels)

    def test_reference_is_driven_by_supplied_validation_labels(self):
        validation_choice = independent_selection(self.members, self.labels)
        opposite_labels = np.full(2, 3.)
        self.assertEqual(validation_choice['greedy_columns'][0], 0)
        self.assertEqual(independent_selection(self.members, opposite_labels)['greedy_columns'][0], 3)
        with self.assertRaisesRegex(ValueError, 'greedy_columns differs'):
            check_selection(validation_choice, self.members, opposite_labels)

    def test_permuted_labels_are_rejected_even_if_a_metric_could_match(self):
        labels = np.array([0., 1., 2.])
        check_canonical_labels(labels, labels.copy(), labels.copy())
        with self.assertRaisesRegex(ValueError, 'Canonical labels differ'):
            check_canonical_labels(labels, labels[::-1], labels)


class ManifestTests(unittest.TestCase):
    def test_complete_manifest_rejects_changed_bytes_and_missing_required_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'test': True}
            names = ['config.json', 'selection.json', 'summary.json', 'metrics.csv', 'preprocessing.pt']
            for seed in (10, 20, 30):
                for size in ('k-1', 'k-2', 'k-4', 'full'):
                    names.extend(f'seed-{seed}/{size}/{name}' for name in ('row.json', 'predictor.pt', 'predictions.npz'))
            hashes = {}
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'verifiable')
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            marker = {'fingerprint': fingerprint(config), 'files': hashes}
            (root / 'complete.json').write_text(json.dumps(marker))
            self.assertEqual(len(check_manifest(root, config)), len(names))
            (root / 'selection.json').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Bundle hash differs'):
                check_manifest(root, config)
            (root / 'selection.json').write_bytes(b'verifiable')
            del hashes['seed-10/k-1/predictor.pt']
            (root / 'complete.json').write_text(json.dumps(marker))
            with self.assertRaisesRegex(ValueError, 'Incomplete bundle manifest'):
                check_manifest(root, config)


if __name__ == '__main__':
    unittest.main()
