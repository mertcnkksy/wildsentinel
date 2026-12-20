"""Unit tests for configuration loading."""

import unittest

from wildsentinel.config import load_config


class TestConfig(unittest.TestCase):

    def test_load_config(self):
        config = load_config("configs/dataset.json")

        self.assertIn("seed", config)
        self.assertIn("sample_size", config)
        self.assertIn("num_species", config)
        self.assertIn("split_ratios", config)

    def test_split_ratios(self):
        config = load_config("configs/dataset.json")

        total = sum(config["split_ratios"].values())

        self.assertAlmostEqual(total, 1.0)

    def test_missing_config(self):
        with self.assertRaises(FileNotFoundError):
            load_config("configs/nonexistent.json")


if __name__ == "__main__":
    unittest.main()
