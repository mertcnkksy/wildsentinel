"""Verify that experiments differ only in their planned settings."""

import json
import unittest

from pathlib import Path

from wildsentinel.training.config import load_training_config


ROOT = Path(__file__).resolve().parents[1]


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


class TestExperiment002Config(unittest.TestCase):

    def setUp(self):
        self.baseline = load_training_config(
            ROOT / "configs" / "training.json"
        )
        self.config = load_training_config(
            ROOT / "configs" / "training_exp002.json"
        )

    def test_only_planned_settings_differ(self):
        first = flatten(self.baseline)
        second = flatten(self.config)

        self.assertEqual(first.keys(), second.keys())

        self.assertEqual(
            {key for key in first if first[key] != second[key]},
            {
                "experiment.id",
                "experiment.name",
                "dataset.cache_dir",
                "dataset.width",
                "dataset.height",
            },
        )

    def test_aspect_ratio_is_unchanged(self):
        first = self.baseline["dataset"]
        second = self.config["dataset"]

        self.assertEqual(
            first["width"] * second["height"],
            second["width"] * first["height"],
        )

    def test_cache_configuration_matches(self):
        cache = json.loads(
            (ROOT / "configs" / "image_cache_480x336.json")
            .read_text(encoding="utf-8")
        )

        dataset = self.config["dataset"]

        self.assertEqual(cache["output_dir"], dataset["cache_dir"])
        self.assertEqual(cache["preprocessing"]["width"], dataset["width"])
        self.assertEqual(cache["preprocessing"]["height"], dataset["height"])
        self.assertNotIn("test", cache["splits"])


if __name__ == "__main__":
    unittest.main()
