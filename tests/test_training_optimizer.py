"""Offline tests for WildSentinel AdamW optimizer management."""

import io
import json
import unittest

from copy import deepcopy
from pathlib import Path

import torch
from torch.optim import AdamW, SGD

from wildsentinel.training.model import (
    FEATURE_EXTRACTION,
    FINE_TUNING,
    build_model,
)

from wildsentinel.training.optimizer import (
    build_optimizer,
    optimizer_summary,
    validate_optimizer_groups,
)


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "training.json"
)


def setUpModule():
    global ORIGINAL_THREADS

    ORIGINAL_THREADS = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(ORIGINAL_THREADS)


class OptimizerTestCase(unittest.TestCase):

    def setUp(self):
        state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, state)

        torch.random.default_generator.manual_seed(42)

        self.config = json.loads(
            CONFIG_PATH.read_text(encoding="utf-8")
        )

        self.model = build_model(
            self.config,
            pretrained=False,
        )

        self.optimizer = build_optimizer(
            self.model,
            self.config,
        )

    def change_stage(self, stage):
        self.model.set_stage(stage)

        self.optimizer = build_optimizer(
            self.model,
            self.config,
        )

    def summary(self):
        return optimizer_summary(
            self.model,
            self.optimizer,
        )

    def step(self, value=0.01):
        self.optimizer.zero_grad(set_to_none=True)

        for parameter in self.model.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.full_like(
                    parameter,
                    value,
                )

        self.optimizer.step()

    def snapshot(self):
        return {
            name: tensor.detach().clone()
            for name, tensor in self.model.state_dict().items()
        }


class TestOptimizerConstruction(OptimizerTestCase):

    def test_optimizer_type(self):
        self.assertIsInstance(self.optimizer, AdamW)

    def test_optimizer_name(self):
        self.assertEqual(
            self.summary()["optimizer"],
            "AdamW",
        )

    def test_empty_initial_state(self):
        self.assertEqual(len(self.optimizer.state), 0)

    def test_weight_decay(self):
        self.assertEqual(
            self.optimizer.param_groups[0]["weight_decay"],
            0.0001,
        )

    def test_betas(self):
        self.assertEqual(
            self.optimizer.param_groups[0]["betas"],
            (0.9, 0.999),
        )

    def test_epsilon(self):
        self.assertEqual(
            self.optimizer.param_groups[0]["eps"],
            1e-8,
        )

    def test_fresh_optimizer_instance(self):
        second = build_optimizer(
            self.model,
            self.config,
        )

        self.assertIsNot(self.optimizer, second)

    def test_invalid_model(self):
        with self.assertRaises(TypeError):
            build_optimizer(None, self.config)

    def test_invalid_optimizer_type(self):
        optimizer = SGD(
            self.model.parameters(),
            lr=0.01,
        )

        with self.assertRaises(TypeError):
            validate_optimizer_groups(
                self.model,
                optimizer,
            )

    def test_invalid_validation_model(self):
        with self.assertRaises(TypeError):
            validate_optimizer_groups(
                None,
                self.optimizer,
            )

    def test_configuration_mismatch(self):
        config = deepcopy(self.config)

        config["training"][FEATURE_EXTRACTION][
            "learning_rate"
        ] = 0.002

        with self.assertRaises(ValueError):
            build_optimizer(self.model, config)


class TestFeatureExtractionOptimizer(OptimizerTestCase):

    def test_stage(self):
        self.assertEqual(
            self.summary()["stage"],
            FEATURE_EXTRACTION,
        )

    def test_group_count(self):
        self.assertEqual(
            self.summary()["group_count"],
            1,
        )

    def test_group_name(self):
        self.assertEqual(
            self.optimizer.param_groups[0]["name"],
            "last_layer",
        )

    def test_learning_rate(self):
        self.assertEqual(
            self.optimizer.param_groups[0]["lr"],
            0.001,
        )

    def test_parameter_count(self):
        self.assertEqual(
            self.summary()["total_parameters"],
            2050,
        )

    def test_parameter_tensor_count(self):
        self.assertEqual(
            self.summary()["groups"][0]["parameter_tensors"],
            2,
        )

    def test_last_layer_membership(self):
        expected = {
            id(p)
            for p in self.model.classifier[3].parameters()
        }

        actual = {
            id(p)
            for p in self.optimizer.param_groups[0]["params"]
        }

        self.assertEqual(expected, actual)

    def test_frozen_parameter_exclusion(self):
        self.step()

        for parameter in self.model.parameters():
            if not parameter.requires_grad:
                self.assertNotIn(
                    parameter,
                    self.optimizer.state,
                )


class TestFineTuningOptimizer(OptimizerTestCase):

    def setUp(self):
        super().setUp()
        self.change_stage(FINE_TUNING)

    def test_group_count(self):
        self.assertEqual(len(self.optimizer.param_groups), 2)

    def test_backbone_learning_rate(self):
        self.assertEqual(
            self.optimizer.param_groups[0]["lr"],
            1e-5,
        )

    def test_classifier_learning_rate(self):
        self.assertEqual(
            self.optimizer.param_groups[1]["lr"],
            1e-4,
        )

    def test_learning_rate_ratio(self):
        first, second = self.optimizer.param_groups

        self.assertAlmostEqual(
            second["lr"] / first["lr"],
            10.0,
        )

    def test_total_parameters(self):
        self.assertEqual(
            self.summary()["total_parameters"],
            1519906,
        )

    def test_backbone_parameters(self):
        self.assertEqual(
            self.summary()["groups"][0]["parameters"],
            927008,
        )

    def test_classifier_parameters(self):
        self.assertEqual(
            self.summary()["groups"][1]["parameters"],
            592898,
        )

    def test_disjoint_groups(self):
        groups = self.optimizer.param_groups

        backbone = {
            id(p) for p in groups[0]["params"]
        }

        classifier = {
            id(p) for p in groups[1]["params"]
        }

        self.assertFalse(backbone & classifier)

    def test_complete_coverage(self):
        expected = {
            id(p)
            for p in self.model.parameters()
            if p.requires_grad
        }

        actual = {
            id(p)
            for group in self.optimizer.param_groups
            for p in group["params"]
        }

        self.assertEqual(expected, actual)

    def test_full_state_initialization(self):
        self.step()

        self.assertEqual(
            len(self.optimizer.state),
            142,
        )


class TestOptimizerValidation(OptimizerTestCase):

    def test_invalid_group_name(self):
        self.optimizer.param_groups[0]["name"] = "invalid"

        with self.assertRaises(ValueError):
            self.summary()

    def test_missing_parameter(self):
        self.optimizer.param_groups[0]["params"].pop()

        with self.assertRaises(ValueError):
            self.summary()

    def test_duplicate_parameter(self):
        parameters = self.optimizer.param_groups[0]["params"]

        parameters.append(parameters[0])

        with self.assertRaises(ValueError):
            self.summary()

    def test_parameter_order_mismatch(self):
        self.optimizer.param_groups[0]["params"].reverse()

        with self.assertRaises(ValueError):
            self.summary()

    def test_empty_parameter_group(self):
        self.optimizer.param_groups[0]["params"] = []

        with self.assertRaises(ValueError):
            self.summary()

    def test_invalid_learning_rates(self):
        for value in (
            0,
            -0.01,
            True,
            None,
            "0.001",
            float("nan"),
            float("inf"),
        ):
            with self.subTest(value=value):
                self.optimizer.param_groups[0]["lr"] = value

                with self.assertRaises(ValueError):
                    self.summary()

    def test_reduced_learning_rate(self):
        self.optimizer.param_groups[0]["lr"] *= 0.5

        validate_optimizer_groups(
            self.model,
            self.optimizer,
        )

        self.assertEqual(
            self.summary()["groups"][0]["learning_rate"],
            0.0005,
        )

    def test_wrong_model_parameters(self):
        second = build_model(
            self.config,
            pretrained=False,
        )

        with self.assertRaises(ValueError):
            validate_optimizer_groups(
                second,
                self.optimizer,
            )

    def test_previous_stage_rejected(self):
        self.model.set_stage(FINE_TUNING)

        with self.assertRaises(ValueError):
            self.summary()


class TestOptimizerMomentum(OptimizerTestCase):

    def test_lazy_initialization(self):
        self.assertEqual(len(self.optimizer.state), 0)

        self.step()

        self.assertEqual(len(self.optimizer.state), 2)

    def test_momentum_fields(self):
        self.step()

        for state in self.optimizer.state.values():
            self.assertIn("step", state)
            self.assertIn("exp_avg", state)
            self.assertIn("exp_avg_sq", state)

    def test_initial_momentum_values(self):
        self.step(0.01)

        for state in self.optimizer.state.values():
            torch.testing.assert_close(
                state["exp_avg"],
                torch.full_like(state["exp_avg"], 0.001),
                atol=1e-9,
                rtol=1e-6,
            )

            torch.testing.assert_close(
                state["exp_avg_sq"],
                torch.full_like(state["exp_avg_sq"], 1e-7),
                atol=1e-12,
                rtol=1e-6,
            )

    def test_momentum_shapes(self):
        self.step()

        for parameter, state in self.optimizer.state.items():
            self.assertEqual(
                parameter.shape,
                state["exp_avg"].shape,
            )

            self.assertEqual(
                parameter.shape,
                state["exp_avg_sq"].shape,
            )

    def test_step_counter(self):
        for _ in range(5):
            self.step()

        for state in self.optimizer.state.values():
            self.assertEqual(state["step"].item(), 5)

    def test_finite_momentum(self):
        self.step()

        for state in self.optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.isfinite(state[key]).all().item()
                )

    def test_nonnegative_second_moment(self):
        self.step(-0.01)

        for state in self.optimizer.state.values():
            self.assertTrue(
                (state["exp_avg_sq"] >= 0).all().item()
            )

    def test_zero_gradient_advances_counter(self):
        self.step(0.01)
        self.step(0.0)

        for state in self.optimizer.state.values():
            self.assertEqual(state["step"].item(), 2)

    def test_missing_gradient_preserves_state(self):
        self.step()

        before = self.snapshot()

        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer.step()

        for name, tensor in self.model.state_dict().items():
            self.assertTrue(
                torch.equal(tensor, before[name])
            )

        for state in self.optimizer.state.values():
            self.assertEqual(state["step"].item(), 1)

    def test_stage_transition_resets_momentum(self):
        self.step()

        previous = self.optimizer

        self.change_stage(FINE_TUNING)

        self.assertEqual(len(previous.state), 2)
        self.assertEqual(len(self.optimizer.state), 0)

    def test_stage_transition_preserves_weights(self):
        self.step()

        before = self.snapshot()

        self.change_stage(FINE_TUNING)

        for name, tensor in self.model.state_dict().items():
            self.assertTrue(
                torch.equal(tensor, before[name])
            )


class TestOptimizerCheckpoint(OptimizerTestCase):

    def test_checkpoint_roundtrip(self):
        for stage in (FEATURE_EXTRACTION, FINE_TUNING):

            with self.subTest(stage=stage):
                self.change_stage(stage)

                self.step()
                self.step()

                for group in self.optimizer.param_groups:
                    group["lr"] *= 0.5

                buffer = io.BytesIO()

                torch.save(
                    {
                        "model": self.model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "stage": self.model.stage,
                    },
                    buffer,
                )

                buffer.seek(0)

                checkpoint = torch.load(
                    buffer,
                    map_location="cpu",
                    weights_only=True,
                )

                restored_model = build_model(
                    self.config,
                    pretrained=False,
                )

                restored_model.load_state_dict(
                    checkpoint["model"]
                )

                restored_model.set_stage(checkpoint["stage"])

                restored = build_optimizer(
                    restored_model,
                    self.config,
                )

                restored.load_state_dict(
                    checkpoint["optimizer"]
                )

                validate_optimizer_groups(
                    restored_model,
                    restored,
                )

                self.assertEqual(
                    self.optimizer.state_dict()["param_groups"],
                    restored.state_dict()["param_groups"],
                )

                for model, optimizer in (
                    (self.model, self.optimizer),
                    (restored_model, restored),
                ):
                    optimizer.zero_grad(set_to_none=True)

                    for parameter in model.parameters():
                        if parameter.requires_grad:
                            parameter.grad = torch.full_like(
                                parameter,
                                0.03,
                            )

                    optimizer.step()

                for first, second in zip(
                    self.model.parameters(),
                    restored_model.parameters(),
                ):
                    self.assertTrue(torch.equal(first, second))

                left = self.optimizer.state_dict()["state"]
                right = restored.state_dict()["state"]

                self.assertEqual(left.keys(), right.keys())

                for key in left:
                    for field in (
                        "step",
                        "exp_avg",
                        "exp_avg_sq",
                    ):
                        self.assertTrue(
                            torch.equal(
                                left[key][field],
                                right[key][field],
                            )
                        )


if __name__ == "__main__":
    unittest.main()
