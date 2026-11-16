"""Behavioral checks for our implementation, independent of the author package.

Run with ``python -m unittest discover -s tests -p 'test_own.py' -v``.
The tests use small CPU models and need no downloaded data or GPU.
"""

import copy
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tabpack_own import PackedMLP, PackedMuonAdamW
from own_training import greedy_ensemble, train_own


def configurations(*, embeddings=True):
    result = []
    for depth, dimension in zip((1, 3, 2), (8, 12, 16)):
        model = {"n_blocks": depth, "dropout": 0.0}
        if embeddings:
            model["numerical_embeddings"] = {
                "d_embedding": dimension, "init_scale": 0.2,
            }
        result.append({
            "model": model,
            "optimizer": {
                "muon_lr": 0.01, "adamw_lr": 0.005, "weight_decay": 0.07,
            },
        })
    return result


class PackedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(107)

    def make_model(self, *, embeddings=True):
        model = PackedMLP(
            configurations(embeddings=embeddings), n_features=4,
            width=[8, 12, 16], activation=["relu", "gelu", "silu"],
            shape_bounds={"n_blocks": 4, "width": 20, "d_embedding": 20},
        )
        if embeddings:
            # The intended zero affine initialization would make every initial
            # prediction constant, hiding feature-stride and padding mistakes.
            with torch.no_grad():
                model.embeddings.affine_weight.uniform_(-0.8, 0.8)
                model.embeddings.affine_bias.uniform_(-0.2, 0.2)
        return model

    def test_export_matches_heterogeneous_pack_on_shared_and_independent_batches(self):
        """Padding, depth bypasses and feature strides must preserve each MLP."""
        for embeddings in (False, True):
            with self.subTest(embeddings=embeddings):
                model = self.make_model(embeddings=embeddings).eval()
                shared = torch.randn(11, 4)
                individual = torch.randn(3, 11, 4)
                for inputs in (shared, individual):
                    actual = model(inputs)
                    self.assertEqual(tuple(actual.shape), (3, 11, 1))
                    for index in range(3):
                        member = model.export_member(index).eval()
                        x = inputs if inputs.ndim == 2 else inputs[index]
                        torch.testing.assert_close(
                            actual[index], member(x), rtol=1e-5, atol=1e-6,
                        )

    def test_one_members_input_cannot_change_another_members_prediction(self):
        model = self.make_model().eval()
        inputs = torch.randn(3, 9, 4)
        before = model(inputs).detach()
        inputs[1] = inputs[1] * 3.0 + 2.0
        after = model(inputs).detach()
        torch.testing.assert_close(before[[0, 2]], after[[0, 2]], rtol=0, atol=0)
        # With no embeddings, dependence on the member's own input is immediate;
        # periodic affine scales may intentionally be zero at initialization.
        plain = self.make_model(embeddings=False).eval()
        original = torch.randn(3, 9, 4)
        changed = original.clone()
        changed[1] += 10
        self.assertFalse(torch.equal(plain(original)[1], plain(changed)[1]))

    def test_loss_of_one_member_has_no_gradients_in_other_members(self):
        model = self.make_model(embeddings=False)
        prediction = model(torch.randn(3, 7, 4))
        prediction[0].square().mean().backward()
        gradients = 0
        for parameter in model.parameters():
            if parameter.grad is None:
                continue
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertEqual(torch.count_nonzero(parameter.grad[1:]).item(), 0)
            gradients += torch.count_nonzero(parameter.grad[0]).item()
        self.assertGreater(gradients, 0)

    def test_logical_parameter_counts_equal_independent_exported_models(self):
        model = self.make_model()
        counts = []
        for index in range(model.n_models):
            expected = sum(p.numel() for p in model.export_member(index).parameters())
            self.assertEqual(model.parameter_count(index), expected)
            counts.append(expected)
        self.assertEqual(model.parameter_count(), sum(counts))
        physical = sum(p.numel() for p in model.parameters())
        self.assertEqual(model.parameter_count(logical=False), physical)
        self.assertGreater(physical, sum(counts))

    def test_export_does_not_consume_training_random_numbers(self):
        model = self.make_model()
        cpu_state = torch.random.get_rng_state().clone()
        cuda_states = ([state.clone() for state in torch.cuda.get_rng_state_all()]
                       if torch.cuda.is_initialized() else [])
        for index in (2, 0, 2, 1):
            model.export_member(index)
            self.assertTrue(torch.equal(cpu_state, torch.random.get_rng_state()))
            if cuda_states:
                for before, after in zip(cuda_states, torch.cuda.get_rng_state_all()):
                    self.assertTrue(torch.equal(before, after))

    def test_exported_single_mlp_can_learn_without_the_pack(self):
        """The ordinary MLP control is a trainable predictor, not a constant stub."""
        hp = [{"model": {"n_blocks": 2, "dropout": 0.0},
               "optimizer": {"muon_lr": 0.01, "adamw_lr": 0.005,
                             "weight_decay": 0.0}}]
        pack = PackedMLP(hp, n_features=3, width=24, activation="relu")
        member = pack.export_member(0)
        original = {key: value.detach().clone() for key, value in pack.state_dict().items()}
        inputs = torch.randn(64, 3)
        target = inputs @ torch.tensor([[0.7], [-1.2], [0.3]]) + 0.1
        optimizer = torch.optim.Adam(member.parameters(), lr=0.03)
        initial = (member(inputs) - target).square().mean().item()
        for _ in range(120):
            optimizer.zero_grad()
            loss = (member(inputs) - target).square().mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            prediction = member(inputs)
            final = (prediction - target).square().mean().item()
        self.assertTrue(torch.isfinite(prediction).all().item())
        self.assertLess(final, 0.1 * initial)
        self.assertGreater(prediction.std().item(), 0.1)
        # Exporting a control must not share mutable parameters with the pack.
        for key, value in pack.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]), key)


class PackedOptimizerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        torch.set_num_threads(1)
        self.hps = configurations()
        self.model = PackedMLP(self.hps, n_features=4, width=[8, 12, 16])
        self.optimizer = PackedMuonAdamW(self.model, self.hps, muon_dtype="float32")
        self.inputs = torch.randn(3, 12, 4)
        self.target = torch.randn(3, 12, 1)

    def update(self, mask):
        self.optimizer.zero_grad()
        loss = (self.model(self.inputs) - self.target).square().mean(dim=(1, 2)).sum()
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.optimizer.step(active_mask=mask)
        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter).all().item())

    def test_muon_and_adam_updates_are_finite_and_modify_parameters(self):
        previous = [p.detach().clone() for p in self.model.parameters()]
        for _ in range(4):
            self.update(torch.ones(3, dtype=torch.bool))
        self.assertTrue(any(not torch.equal(p, old)
                            for p, old in zip(self.model.parameters(), previous)))
        self.assertTrue(self.optimizer.state)
        state_keys = {key for state in self.optimizer.state.values() for key in state}
        self.assertIn("momentum_buffer", state_keys)
        self.assertIn("exp_avg", state_keys)
        self.assertIn("exp_avg_sq", state_keys)

    def test_inactive_member_freezes_weights_momentum_and_adam_clock(self):
        # Warm-up creates nonzero optimizer moments. Merely masking current
        # gradients is insufficient: momentum and decoupled decay must freeze too.
        self.update(torch.ones(3, dtype=torch.bool))
        previous = {p: p.detach().clone() for p in self.model.parameters()}
        states = {p: copy.deepcopy(state) for p, state in self.optimizer.state.items()}
        for _ in range(3):
            self.update(torch.tensor([True, False, True]))
        active_changed = False
        for parameter in self.model.parameters():
            self.assertTrue(torch.equal(parameter[1], previous[parameter][1]))
            active_changed |= not torch.equal(parameter[0], previous[parameter][0])
        self.assertTrue(active_changed)
        for parameter, state in self.optimizer.state.items():
            for name, value in state.items():
                if torch.is_tensor(value):
                    self.assertGreaterEqual(value.ndim, 1, name)
                    self.assertEqual(value.shape[0], 3, name)
                    self.assertTrue(torch.equal(value[1], states[parameter][name][1]), name)
        self.update(torch.ones(3, dtype=torch.bool))
        self.assertTrue(any(not torch.equal(p[1], old[1]) for p, old in previous.items()))


class EnsembleSelectionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_greedy_uses_complementary_predictions_without_replacement(self):
        target = torch.zeros(2, 1)
        candidates = torch.tensor([[[1.0], [1.0]], [[-2.0], [-2.0]], [[10.0], [10.0]]])
        chosen, score = greedy_ensemble(candidates, target, max_size=8)
        self.assertEqual(chosen, [0, 1])
        self.assertEqual(len(chosen), len(set(chosen)))
        self.assertAlmostEqual(score, 0.5)
        limited, limited_score = greedy_ensemble(candidates, target, max_size=1)
        self.assertEqual(limited, [0])
        self.assertAlmostEqual(limited_score, 1.0)

    def test_equal_quality_does_not_expand_ensemble_and_first_tie_wins(self):
        chosen, score = greedy_ensemble(torch.zeros(3, 4, 1), torch.zeros(4, 1))
        self.assertEqual(chosen, [0])
        self.assertEqual(score, 0.0)
        invalid = torch.zeros(3, 4, 1)
        invalid[1, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            greedy_ensemble(invalid, torch.zeros(4, 1))

    def test_stopped_models_best_checkpoint_can_enter_ensemble_later(self):
        """A previously unselected model remains useful after its early stop.

        Controlled validation predictions isolate checkpoint-pool behavior from
        optimization noise. Test labels are NaN so accidental use also fails.
        """
        hp = configurations(embeddings=False)[:2]
        datasets = {
            "train": {"x_num": torch.ones(2, 4), "y": torch.zeros(2, 1)},
            "val": {"x_num": torch.ones(2, 4), "y": torch.zeros(2, 1)},
            "test": {"x_num": torch.full((2, 4), float("nan")),
                     "y": torch.full((2, 1), float("nan"))},
        }
        # Epoch 1: model 1 wins; model 0 is not an ensemble member.
        # Epoch 2: model 0 worsens and stops. Its old [2,0] checkpoint,
        # unlike current [3,0], usefully complements the improved model 1.
        # Epoch 3 contains only the surviving model 1.
        validation = [
            torch.tensor([[[2.0], [0.0]], [[0.0], [1.0]]]),
            torch.tensor([[[3.0], [0.0]], [[-0.8], [0.0]]]),
            torch.tensor([[[-0.7], [0.0]]]),
        ]
        pools = []

        def record_pool(predictions, target, max_size):
            pools.append(predictions.detach().clone())
            return greedy_ensemble(predictions, target, max_size)

        with mock.patch("own_training._pack_predictions", side_effect=validation), \
                mock.patch("own_training.greedy_ensemble", side_effect=record_pool):
            result = train_own(
                datasets, hp, seed=4, device="cpu", width=8,
                max_epochs=3, batch_size=2, eval_batch_size=2,
                patience=0, ensemble_patience=3, muon_dtype="float32",
                print_progress=False,
            )
        self.assertEqual(result["model_history"][2]["ids"], [1])
        old_best = torch.tensor([[2.0], [0.0]])
        discarded_current = torch.tensor([[3.0], [0.0]])
        self.assertTrue(any(torch.equal(x, old_best) for x in pools[1]))
        self.assertFalse(any(torch.equal(x, discarded_current) for x in pools[1]))
        second = next(row for row in result["history"] if row["epoch"] == 2)
        self.assertIn({"id": 0, "step": 1}, second["members"])
        self.assertIn(0, result["selected_indices"])
        self.assertTrue(torch.isfinite(result["predictor"](torch.ones(2, 4))).all().item())


if __name__ == "__main__":
    unittest.main()
