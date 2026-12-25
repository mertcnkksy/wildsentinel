"""Unit tests for the species classification task."""

import copy
import csv
import json
import tempfile
import unittest

from pathlib import Path

import numpy as np

from wildsentinel.data.image_cache import compute_file_sha256
from wildsentinel.training.class_weights import (
    inverse_sqrt_frequency_weights,
)
from wildsentinel.training.config import (
    load_training_config,
    validate_training_config,
)
from wildsentinel.training.dataset import CachedImageDataset
from wildsentinel.training.model import build_model


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "training_exp003.json"
WEIGHTED = ROOT / "configs" / "training_exp004.json"
LARGE = ROOT / "configs" / "training_exp005.json"


def flatten(value, prefix=""):
    """Return nested dictionary values with dotted keys."""

    if not isinstance(value, dict):
        return {prefix: value}

    result = {}

    for key, item in value.items():
        result.update(
            flatten(item, f"{prefix}.{key}" if prefix else key)
        )

    return result


class SpeciesConfigTests(unittest.TestCase):

    def setUp(self):
        self.config = load_training_config(CONFIG)

    def assert_invalid(self, path, value):
        config = copy.deepcopy(self.config)
        *parents, key = path.split(".")
        section = config

        for parent in parents:
            section = section[parent]

        section[key] = value

        with self.assertRaises(ValueError):
            validate_training_config(config)

    def test_weighted_experiment_changes_only_the_loss(self):
        first = flatten(self.config)
        second = flatten(load_training_config(WEIGHTED))

        self.assertEqual(first.keys(), second.keys())
        self.assertEqual(
            {key for key in first if first[key] != second[key]},
            {
                "experiment.id",
                "experiment.name",
                "loss.class_weights",
            },
        )

    def test_large_experiment_changes_only_the_network(self):
        first = flatten(self.config)
        second = flatten(load_training_config(LARGE))

        self.assertEqual(first.keys(), second.keys())
        self.assertEqual(
            {key for key in first if first[key] != second[key]},
            {
                "experiment.id",
                "experiment.name",
                "model.architecture",
            },
        )

    def test_shared_settings_match_the_empty_frame_filter(self):
        first = flatten(load_training_config(
            ROOT / "configs" / "training_exp002.json"
        ))
        second = flatten(self.config)

        for key in first:
            if key.startswith((
                "normalization.",
                "augmentation.",
                "dataloader.",
                "optimizer.",
            )):
                self.assertEqual(first[key], second[key], key)

        for key in ("cache_dir", "width", "height"):
            self.assertEqual(
                first[f"dataset.{key}"], second[f"dataset.{key}"]
            )

    def test_empty_must_be_the_first_class(self):
        names = self.config["dataset"]["class_names"]

        self.assert_invalid("dataset.class_names", names[::-1])

    def test_duplicate_class_name(self):
        names = self.config["dataset"]["class_names"]

        self.assert_invalid(
            "dataset.class_names", [*names[:-1], names[1]]
        )

    def test_class_count_must_match_names(self):
        self.assert_invalid("dataset.num_classes", 12)

    def test_unknown_class_weights(self):
        self.assert_invalid("loss.class_weights", "balanced")

    def test_binary_monitor_is_rejected(self):
        self.assert_invalid(
            "checkpoint.monitor", "val_average_precision"
        )

    def test_macro_f1_is_required(self):
        self.assert_invalid("evaluation.metrics", ["accuracy"])

    def test_binary_task_still_requires_two_classes(self):
        config = load_training_config(
            ROOT / "configs" / "training_exp002.json"
        )
        config["dataset"]["num_classes"] = 13
        config["model"]["num_classes"] = 13

        with self.assertRaises(ValueError):
            validate_training_config(config)

    def test_unknown_architecture(self):
        self.assert_invalid("model.architecture", "resnet18")

    def test_empty_frame_filter_uses_the_small_network(self):
        config = load_training_config(
            ROOT / "configs" / "training_exp002.json"
        )
        config["model"]["architecture"] = "mobilenet_v3_large"

        with self.assertRaises(ValueError):
            validate_training_config(config)

    def test_large_network(self):
        small = build_model(self.config, pretrained=False)
        large = build_model(
            load_training_config(LARGE), pretrained=False
        )

        self.assertEqual(large.classifier[3].out_features, 13)
        self.assertGreater(
            large.parameter_summary()["total"],
            2 * small.parameter_summary()["total"],
        )

    def test_large_network_trains_only_the_last_layer_first(self):
        model = build_model(load_training_config(LARGE), pretrained=False)
        summary = model.parameter_summary()

        self.assertEqual(summary["trainable"], summary["last_layer"])
        self.assertEqual(
            [group["name"] for group in model.optimizer_groups()],
            ["last_layer"],
        )

    def test_model_has_one_output_per_class(self):
        model = build_model(self.config, pretrained=False)

        self.assertEqual(model.classifier[3].out_features, 13)


class SpeciesDatasetTests(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        self.root = Path(temporary.name)
        directory = self.root / "train"
        directory.mkdir()

        labels = ["empty", "zebra", "lion", "empty"]
        images = np.zeros((4, 3, 8, 8), dtype=np.uint8)
        np.save(directory / "images.npy", images)

        with (directory / "records.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "index", "split", "sequence_id", "location",
                "file_name", "label", "binary_label",
            ])

            for index, label in enumerate(labels):
                writer.writerow([
                    index, "train", f"s{index}", "A01",
                    f"{index}.jpg", label, int(label != "empty"),
                ])

        images_path = directory / "images.npy"

        (directory / "metadata.json").write_text(json.dumps({
            "schema_version": 1,
            "split": "train",
            "total": 4,
            "empty": 2,
            "animal": 2,
            "shape": [4, 3, 8, 8],
            "dtype": "uint8",
            "layout": "CHW",
            "verified": True,
            "pixel_mismatches": 0,
            "cache_sha256": compute_file_sha256(images_path),
            "records_sha256": compute_file_sha256(
                directory / "records.csv"
            ),
            "size_bytes": images.nbytes,
            "file_size_bytes": images_path.stat().st_size,
        }), encoding="utf-8")

    def load(self, class_names):
        return CachedImageDataset(
            self.root, "train", (3, 8, 8), class_names=class_names
        )

    def test_labels_follow_class_order(self):
        dataset = self.load(["empty", "lion", "zebra"])

        self.assertEqual(dataset.labels.tolist(), [0, 2, 1, 0])
        self.assertEqual(dataset[1][1], 2)

    def test_class_counts_use_names(self):
        dataset = self.load(["empty", "lion", "zebra"])

        self.assertEqual(
            dataset.class_counts,
            {"empty": 2, "lion": 1, "zebra": 1},
        )

    def test_records_keep_image_order(self):
        records = self.load(["empty", "lion", "zebra"]).read_records()

        self.assertEqual(
            [record["label"] for record in records],
            ["empty", "zebra", "lion", "empty"],
        )

    def test_unknown_species(self):
        with self.assertRaisesRegex(ValueError, "Unknown label"):
            self.load(["empty", "lion"])


class ClassWeightTests(unittest.TestCase):

    def test_weights_follow_inverse_square_root(self):
        labels = np.repeat([0, 1], [400, 100])
        weights = inverse_sqrt_frequency_weights(labels, 2)

        self.assertAlmostEqual(weights[1] / weights[0], 2.0)

    def test_average_sample_weight_is_one(self):
        labels = np.repeat([0, 1, 2], [70, 20, 10])
        weights = inverse_sqrt_frequency_weights(labels, 3)

        self.assertAlmostEqual(weights[labels].mean(), 1.0)

    def test_missing_class(self):
        with self.assertRaisesRegex(ValueError, "without samples"):
            inverse_sqrt_frequency_weights(np.array([0, 0]), 2)


if __name__ == "__main__":
    unittest.main()
