"""Offline unit tests for the WildSentinel training model."""

import io
import json
import unittest

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from torch import nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)

from wildsentinel.training.model import (
    EmptyFrameClassifier,
    FEATURE_EXTRACTION,
    FINE_TUNING,
    build_model,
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


class ModelTestCase(unittest.TestCase):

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

        self.images = torch.randn(4, 3, 64, 64)
        self.labels = torch.tensor([0, 1, 0, 1])

    def batch_norms(self):
        return [
            module
            for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]

    def snapshot(self):
        return {
            name: tensor.detach().clone()
            for name, tensor in self.model.state_dict().items()
        }

    def assert_state_equal(self, expected):
        actual = self.model.state_dict()

        self.assertEqual(expected.keys(), actual.keys())

        for name, tensor in expected.items():
            self.assertTrue(
                torch.equal(tensor, actual[name]),
                name,
            )

    def training_step(self):
        optimizer = torch.optim.AdamW(
            self.model.optimizer_groups()
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = self.model(self.images)

        loss = nn.functional.cross_entropy(
            outputs,
            self.labels,
        )

        loss.backward()
        optimizer.step()

        return loss


class TestModelArchitecture(ModelTestCase):

    def test_model_type(self):
        self.assertIsInstance(
            self.model,
            EmptyFrameClassifier,
        )

    def test_module_inheritance(self):
        self.assertIsInstance(self.model, nn.Module)

    def test_default_stage(self):
        self.assertEqual(
            self.model.stage,
            FEATURE_EXTRACTION,
        )

    def test_feature_blocks(self):
        self.assertEqual(len(self.model.features), 13)

    def test_classifier_structure(self):
        self.assertEqual(len(self.model.classifier), 4)
        self.assertIsInstance(
            self.model.classifier[0], nn.Linear
        )
        self.assertIsInstance(
            self.model.classifier[1], nn.Hardswish
        )
        self.assertIsInstance(
            self.model.classifier[2], nn.Dropout
        )
        self.assertIsInstance(
            self.model.classifier[3], nn.Linear
        )

    def test_classifier_dimensions(self):
        layer = self.model.classifier[3]
        self.assertEqual(layer.in_features, 1024)
        self.assertEqual(layer.out_features, 2)

    def test_dropout_probability(self):
        self.assertEqual(
            self.model.classifier[2].p,
            self.config["model"]["dropout"],
        )

    def test_total_parameters(self):
        self.assertEqual(
            self.model.parameter_summary()["total"],
            1519906,
        )

    def test_backbone_parameters(self):
        self.assertEqual(
            self.model.parameter_summary()["backbone"],
            927008,
        )

    def test_classifier_parameters(self):
        self.assertEqual(
            self.model.parameter_summary()["classifier"],
            592898,
        )

    def test_last_layer_parameters(self):
        self.assertEqual(
            self.model.parameter_summary()["last_layer"],
            2050,
        )

    def test_batch_norm_count(self):
        self.assertEqual(len(self.batch_norms()), 34)

    def test_offline_model_creation(self):
        with patch(
            "wildsentinel.training.model.mobilenet_v3_small",
            wraps=mobilenet_v3_small,
        ) as factory:
            build_model(self.config, pretrained=False)

        self.assertIsNone(
            factory.call_args.kwargs["weights"]
        )

    def test_pretrained_weight_selection(self):
        reference = mobilenet_v3_small(weights=None)

        with patch(
            "wildsentinel.training.model.mobilenet_v3_small",
            return_value=reference,
        ) as factory:
            build_model(self.config, pretrained=True)

        self.assertEqual(
            factory.call_args.kwargs["weights"],
            MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        )

    def test_invalid_pretrained_argument(self):
        for value in (1, 0, None, "true"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    build_model(
                        self.config,
                        pretrained=value,
                    )


class TestFeatureExtraction(ModelTestCase):

    def test_trainable_count(self):
        self.assertEqual(
            self.model.parameter_summary()["trainable"],
            2050,
        )

    def test_frozen_count(self):
        self.assertEqual(
            self.model.parameter_summary()["frozen"],
            1517856,
        )

    def test_trainable_names(self):
        names = {
            name
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }

        self.assertEqual(
            names,
            {
                "classifier.3.weight",
                "classifier.3.bias",
            },
        )

    def test_backbone_frozen(self):
        self.assertTrue(
            all(
                not p.requires_grad
                for p in self.model.features.parameters()
            )
        )

    def test_batch_norm_frozen(self):
        self.model.train()

        self.assertTrue(
            all(
                not layer.training
                for layer in self.batch_norms()
            )
        )

    def test_dropout_active(self):
        self.model.train()

        self.assertTrue(
            self.model.classifier[2].training
        )

    def test_optimizer_group_count(self):
        self.assertEqual(
            len(self.model.optimizer_groups()), 1
        )

    def test_optimizer_learning_rate(self):
        group = self.model.optimizer_groups()[0]

        self.assertEqual(group["name"], "last_layer")

        self.assertEqual(
            group["lr"],
            self.config["training"][
                FEATURE_EXTRACTION
            ]["learning_rate"],
        )

    def test_frozen_gradients(self):
        self.training_step()

        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
            else:
                self.assertIsNone(parameter.grad, name)

    def test_only_last_layer_changes(self):
        before = self.snapshot()

        self.training_step()

        changed = {
            name
            for name, tensor in self.model.state_dict().items()
            if not torch.equal(tensor, before[name])
        }

        self.assertEqual(
            changed,
            {
                "classifier.3.weight",
                "classifier.3.bias",
            },
        )


class TestFineTuning(ModelTestCase):

    def setUp(self):
        super().setUp()
        self.model.set_stage(FINE_TUNING)

    def test_all_parameters_trainable(self):
        self.assertTrue(
            all(
                p.requires_grad
                for p in self.model.parameters()
            )
        )

    def test_trainable_parameter_count(self):
        self.assertEqual(
            self.model.parameter_summary()["trainable"],
            1519906,
        )

    def test_no_frozen_parameters(self):
        self.assertEqual(
            self.model.parameter_summary()["frozen"],
            0,
        )

    def test_batch_norm_active(self):
        self.model.train()

        self.assertTrue(
            all(
                layer.training
                for layer in self.batch_norms()
            )
        )

    def test_optimizer_group_count(self):
        self.assertEqual(
            len(self.model.optimizer_groups()), 2
        )

    def test_optimizer_learning_rates(self):
        groups = self.model.optimizer_groups()

        settings = self.config["training"][FINE_TUNING]

        self.assertEqual(groups[0]["name"], "backbone")
        self.assertEqual(groups[1]["name"], "classifier")

        self.assertEqual(
            groups[0]["lr"],
            settings["backbone_learning_rate"],
        )

        self.assertEqual(
            groups[1]["lr"],
            settings["classifier_learning_rate"],
        )

    def test_disjoint_optimizer_groups(self):
        groups = self.model.optimizer_groups()

        first = {id(p) for p in groups[0]["params"]}
        second = {id(p) for p in groups[1]["params"]}

        self.assertFalse(first & second)

    def test_complete_optimizer_coverage(self):
        groups = self.model.optimizer_groups()

        actual = {
            id(p)
            for group in groups
            for p in group["params"]
        }

        expected = {
            id(p)
            for p in self.model.parameters()
            if p.requires_grad
        }

        self.assertEqual(actual, expected)

    def test_all_gradients_present(self):
        self.training_step()

        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(
                torch.isfinite(parameter.grad).all().item(),
                name,
            )

    def test_batch_norm_counters(self):
        before = [
            layer.num_batches_tracked.item()
            for layer in self.batch_norms()
        ]

        self.training_step()

        after = [
            layer.num_batches_tracked.item()
            for layer in self.batch_norms()
        ]

        self.assertEqual(
            after,
            [value + 1 for value in before],
        )

    def test_backbone_updated(self):
        before = [
            p.detach().clone()
            for p in self.model.features.parameters()
        ]

        self.training_step()

        self.assertTrue(
            any(
                not torch.equal(old, new)
                for old, new in zip(
                    before,
                    self.model.features.parameters(),
                )
            )
        )


class TestStageTransitions(ModelTestCase):

    def test_invalid_stage(self):
        for value in ("unknown", "", None, 123):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.model.set_stage(value)

    def test_invalid_stage_preserves_state(self):
        before = self.snapshot()

        with self.assertRaises(ValueError):
            self.model.set_stage("invalid")

        self.assert_state_equal(before)

        self.assertEqual(
            self.model.stage,
            FEATURE_EXTRACTION,
        )

    def test_transition_preserves_weights(self):
        self.training_step()

        before = self.snapshot()

        self.model.set_stage(FINE_TUNING)

        self.assert_state_equal(before)

    def test_reverse_transition_preserves_weights(self):
        self.model.set_stage(FINE_TUNING)
        self.training_step()

        before = self.snapshot()

        self.model.set_stage(FEATURE_EXTRACTION)

        self.assert_state_equal(before)

    def test_transition_clears_gradients(self):
        self.training_step()

        self.model.set_stage(FINE_TUNING)

        self.assertTrue(
            all(
                p.grad is None
                for p in self.model.parameters()
            )
        )

    def test_repeated_transition(self):
        for _ in range(3):
            self.model.set_stage(FINE_TUNING)
            self.model.set_stage(FEATURE_EXTRACTION)

        self.assertEqual(
            self.model.parameter_summary()["trainable"],
            2050,
        )

    def test_preserve_evaluation_mode(self):
        self.model.eval()

        self.model.set_stage(FINE_TUNING)

        self.assertFalse(self.model.training)

        self.assertTrue(
            all(
                not layer.training
                for layer in self.batch_norms()
            )
        )

    def test_invalid_training_mode(self):
        with self.assertRaises(ValueError):
            self.model.train(1)

    def test_config_isolation(self):
        initial = deepcopy(self.model.training_config)

        self.config["training"][FINE_TUNING][
            "backbone_learning_rate"
        ] = 0.5

        self.assertEqual(
            self.model.training_config,
            initial,
        )


class TestInferenceAndCheckpoint(ModelTestCase):

    def test_output_shape(self):
        self.model.eval()

        with torch.inference_mode():
            outputs = self.model(self.images)

        self.assertEqual(outputs.shape, (4, 2))

    def test_real_resolution(self):
        self.model.eval()

        images = torch.randn(2, 3, 224, 320)

        with torch.inference_mode():
            outputs = self.model(images)

        self.assertEqual(outputs.shape, (2, 2))

    def test_finite_logits(self):
        self.model.eval()

        with torch.inference_mode():
            outputs = self.model(self.images)

        self.assertTrue(torch.isfinite(outputs).all().item())

    def test_deterministic_evaluation(self):
        self.model.eval()

        with torch.inference_mode():
            first = self.model(self.images)
            second = self.model(self.images)

        self.assertTrue(torch.equal(first, second))

    def test_evaluation_preserves_state(self):
        self.model.set_stage(FINE_TUNING)
        self.model.eval()

        before = self.snapshot()

        with torch.inference_mode():
            self.model(self.images)

        self.assert_state_equal(before)

    def test_training_mode_restoration(self):
        self.model.eval()
        self.model.train()

        self.assertTrue(self.model.training)
        self.assertFalse(self.model.features.training)
        self.assertTrue(self.model.classifier[2].training)

    def test_checkpoint_roundtrip(self):
        for stage in (FEATURE_EXTRACTION, FINE_TUNING):
            with self.subTest(stage=stage):
                self.model.set_stage(stage)
                self.model.train()
                self.training_step()
                self.model.eval()

                with torch.inference_mode():
                    expected = self.model(self.images)

                buffer = io.BytesIO()

                torch.save(
                    {
                        "stage": stage,
                        "model": self.model.state_dict(),
                    },
                    buffer,
                )

                buffer.seek(0)

                checkpoint = torch.load(
                    buffer,
                    map_location="cpu",
                    weights_only=True,
                )

                restored = build_model(
                    self.config,
                    pretrained=False,
                )

                restored.load_state_dict(
                    checkpoint["model"],
                    strict=True,
                )

                restored.set_stage(checkpoint["stage"])
                restored.eval()

                with torch.inference_mode():
                    actual = restored(self.images)

                self.assertEqual(restored.stage, stage)
                self.assertTrue(torch.equal(actual, expected))

                self.assertEqual(
                    restored.parameter_summary(),
                    self.model.parameter_summary(),
                )


if __name__ == "__main__":
    unittest.main()
