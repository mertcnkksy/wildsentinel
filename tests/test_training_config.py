"""Unit tests for WildSentinel training configuration."""

import copy
import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from wildsentinel.training.config import (
    load_training_config,
    validate_training_config,
)


class TrainingConfigTests(unittest.TestCase):

    def setUp(self):
        self.path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "training.json"
        )

        self.config = json.loads(
            self.path.read_text(encoding="utf-8")
        )

    def assert_invalid(self, path, value):
        config = copy.deepcopy(self.config)

        keys = path.split(".")
        current = config

        for key in keys[:-1]:
            current = current[key]

        current[keys[-1]] = value

        with self.assertRaises(ValueError):
            validate_training_config(config)

    def test_valid_configuration(self):
        result = load_training_config(self.path)

        self.assertEqual(result, self.config)
        self.assertEqual(len(result), 14)

    def test_configuration_not_mutated(self):
        original = copy.deepcopy(self.config)

        validate_training_config(self.config)

        self.assertEqual(self.config, original)

    def test_missing_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"

            with self.assertRaises(FileNotFoundError):
                load_training_config(path)

    def test_invalid_json(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text('{"model":', encoding="utf-8")

            with self.assertRaises(json.JSONDecodeError):
                load_training_config(path)

    def test_missing_sections(self):
        for section in self.config:
            with self.subTest(section=section):
                config = copy.deepcopy(self.config)
                del config[section]

                with self.assertRaises(ValueError):
                    validate_training_config(config)

    def test_invalid_root(self):
        for value in (None, [], 1, "invalid"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_training_config(value)

    def test_invalid_seed(self):
        for value in (-1, True, 1.5):
            with self.subTest(value=value):
                self.assert_invalid("experiment.seed", value)

    def test_invalid_task(self):
        self.assert_invalid("experiment.task", "regression")

    def test_invalid_class_order(self):
        self.assert_invalid(
            "dataset.class_names",
            ["animal", "empty"],
        )

    def test_invalid_positive_class(self):
        self.assert_invalid("dataset.positive_class", 0)

    def test_invalid_channels(self):
        self.assert_invalid("dataset.channels", 1)

    def test_invalid_resolution(self):
        self.assert_invalid("dataset.width", 0)
        self.assert_invalid("dataset.height", -1)

    def test_invalid_split(self):
        self.assert_invalid("dataset.train_split", "test")
        self.assert_invalid("dataset.validation_split", "train")
        self.assert_invalid("dataset.test_split", "val")

    def test_invalid_architecture(self):
        self.assert_invalid("model.architecture", "unknown")

    def test_invalid_weights(self):
        self.assert_invalid("model.weights", "unknown")

    def test_invalid_dropout(self):
        for value in (-0.1, 1.0, 1.5, True):
            with self.subTest(value=value):
                self.assert_invalid("model.dropout", value)

    def test_class_count_mismatch(self):
        self.assert_invalid("model.num_classes", 12)

    def test_invalid_normalization(self):
        self.assert_invalid("normalization.mean", [0.5])
        self.assert_invalid("normalization.std", [1, 0, 1])
        self.assert_invalid("normalization.std", [1, -1, 1])

    def test_nonfinite_values(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assert_invalid(
                    "training.feature_extraction.learning_rate",
                    value,
                )

    def test_invalid_augmentation_probability(self):
        for value in (-0.1, 1.1):
            with self.subTest(value=value):
                self.assert_invalid(
                    "augmentation.horizontal_flip_probability",
                    value,
                )

    def test_negative_augmentation(self):
        for key in ("brightness", "contrast", "saturation"):
            with self.subTest(key=key):
                self.assert_invalid(f"augmentation.{key}", -0.1)

    def test_invalid_batch_size(self):
        for value in (0, -1, True, 32.5):
            with self.subTest(value=value):
                self.assert_invalid("dataloader.batch_size", value)

    def test_invalid_workers(self):
        self.assert_invalid("dataloader.num_workers", -1)

    def test_persistent_workers_without_workers(self):
        self.assert_invalid("dataloader.num_workers", 0)

    def test_invalid_prefetch_factor(self):
        self.assert_invalid("dataloader.prefetch_factor", 0)

    def test_invalid_device(self):
        self.assert_invalid("training.device", "unknown")

    def test_cpu_fp16_rejected(self):
        self.assert_invalid("training.device", "cpu")

    def test_invalid_amp_dtype(self):
        self.assert_invalid("training.amp_dtype", "float64")

    def test_epoch_mismatch(self):
        self.assert_invalid("training.max_epochs", 31)

    def test_invalid_gradient_clip(self):
        self.assert_invalid("training.gradient_clip_norm", 0)

    def test_invalid_feature_extraction(self):
        self.assert_invalid(
            "training.feature_extraction.freeze_backbone",
            False,
        )

    def test_invalid_fine_tuning(self):
        self.assert_invalid(
            "training.fine_tuning.freeze_backbone",
            True,
        )

    def test_invalid_learning_rates(self):
        paths = (
            "training.feature_extraction.learning_rate",
            "training.fine_tuning.backbone_learning_rate",
            "training.fine_tuning.classifier_learning_rate",
        )

        for path in paths:
            for value in (0, -0.001):
                with self.subTest(path=path, value=value):
                    self.assert_invalid(path, value)

    def test_invalid_optimizer(self):
        self.assert_invalid("optimizer.name", "sgd")

    def test_invalid_weight_decay(self):
        self.assert_invalid("optimizer.weight_decay", -0.1)

    def test_invalid_betas(self):
        self.assert_invalid("optimizer.betas", [0.9])
        self.assert_invalid("optimizer.betas", [0.9, 1.0])

    def test_invalid_loss(self):
        self.assert_invalid("loss.name", "unknown")

    def test_invalid_class_weights(self):
        for value in ([1], [1, -1], [0, 1], [1, 2, 3]):
            with self.subTest(value=value):
                self.assert_invalid("loss.class_weights", value)

    def test_valid_class_weights(self):
        self.config["loss"]["class_weights"] = [
            0.770925,
            1.422764,
        ]

        validate_training_config(self.config)

    def test_invalid_threshold(self):
        self.assert_invalid("evaluation.decision_threshold", -0.1)
        self.assert_invalid("evaluation.decision_threshold", 1.1)

    def test_duplicate_metrics(self):
        self.assert_invalid(
            "evaluation.metrics",
            ["average_precision", "recall", "recall"],
        )

    def test_missing_average_precision(self):
        self.assert_invalid(
            "evaluation.metrics",
            ["accuracy", "recall"],
        )

    def test_unsupported_metric(self):
        self.assert_invalid(
            "evaluation.metrics",
            ["average_precision", "unknown"],
        )

    def test_invalid_scheduler_factor(self):
        self.assert_invalid("scheduler.factor", 0)
        self.assert_invalid("scheduler.factor", 1)

    def test_invalid_minimum_lr(self):
        self.assert_invalid("scheduler.min_lr", 0.1)

    def test_invalid_monitor(self):
        for section in ("scheduler", "checkpoint", "early_stopping"):
            with self.subTest(section=section):
                self.assert_invalid(
                    f"{section}.monitor",
                    "train_accuracy",
                )

    def test_invalid_monitor_mode(self):
        self.assert_invalid("checkpoint.mode", "min")

    def test_invalid_early_stopping_patience(self):
        self.assert_invalid("early_stopping.patience", 0)

    def test_resume_without_last_checkpoint(self):
        self.assert_invalid("checkpoint.save_last", False)

    def test_invalid_logging_interval(self):
        self.assert_invalid("logging.log_interval", 0)


if __name__ == "__main__":
    unittest.main()
