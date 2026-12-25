"""Tests for the comparison of species experiments."""

import copy
import csv
import json
import tempfile
import unittest

from pathlib import Path

import numpy as np

from scripts.compare_species import compare, load_filter_scores, load_run


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "EXP-003": ROOT / "configs" / "training_exp003.json",
    "EXP-004": ROOT / "configs" / "training_exp004.json",
    "EXP-005": ROOT / "configs" / "training_exp005.json",
}


class CompareSpeciesTests(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

        self.names = json.loads(
            CONFIGS["EXP-003"].read_text()
        )["dataset"]["class_names"]
        generator = np.random.default_rng(5)
        self.labels = generator.integers(0, 13, 1300)
        self.cameras = generator.integers(0, 12, 1300)
        self.generator = generator

        with (self.root / "filter.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["file_name", "animal_probability"])

            for index in reversed(range(1300)):
                writer.writerow([f"{index}.jpg", 0.9 if index else 0.0])

    def write_run(self, experiment, seed, accuracy, finished=True):
        directory = self.root / f"seed-{seed}" / experiment
        directory.mkdir(parents=True)
        config = json.loads(CONFIGS[experiment].read_text())
        config["experiment"]["seed"] = seed
        (directory / "config.json").write_text(json.dumps(config))
        (directory / "summary.json").write_text(json.dumps({
            "finished": finished, "best_epoch": 7, "completed_epochs": 15,
        }))
        predicted = np.where(
            self.generator.random(1300) < accuracy,
            self.labels, self.generator.integers(0, 13, 1300),
        )

        with (directory / "val_predictions.csv").open(
            "w", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["file_name", "location", "label", "predicted"])

            for index in range(1300):
                writer.writerow([
                    f"{index}.jpg", f"C{self.cameras[index]}",
                    self.names[self.labels[index]],
                    self.names[predicted[index]],
                ])

        return directory

    def compare(self, first, second, candidate="EXP-004"):
        runs = {
            "EXP-003": [
                load_run(self.write_run("EXP-003", seed, first))
                for seed in (42, 43)
            ],
            candidate: [
                load_run(self.write_run(candidate, seed, second))
                for seed in (42, 43)
            ],
        }

        return compare(
            runs, load_filter_scores(self.root / "filter.csv"),
            threshold=0.5, resamples=300,
        )

    def test_clear_improvement_selects_the_weighted_loss(self):
        result = self.compare(0.4, 0.9)

        self.assertEqual(result["selected"], "EXP-004")

    def test_larger_network_can_be_compared(self):
        result = self.compare(0.4, 0.9, candidate="EXP-005")

        self.assertEqual(result["selected"], "EXP-005")
        self.assertIn("EXP-005", result["species"]["zebra"])

    def test_network_change_is_not_planned_for_the_weighted_loss(self):
        runs = {
            name: [load_run(self.write_run(name, 42, 0.5))]
            for name in ("EXP-003", "EXP-004")
        }
        runs["EXP-004"][0]["config"]["model"]["architecture"] = (
            "mobilenet_v3_large"
        )

        with self.assertRaisesRegex(ValueError, "differ"):
            compare(
                runs, load_filter_scores(self.root / "filter.csv"),
                threshold=0.5, resamples=10,
            )

    def test_worse_candidate_keeps_the_plain_loss(self):
        result = self.compare(0.9, 0.4)

        self.assertEqual(result["selected"], "EXP-003")

    def test_uncertain_improvement_keeps_the_plain_loss(self):
        result = self.compare(0.7, 0.7)
        low, high = result["bootstrap"]["interval_95"]

        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertEqual(result["selected"], "EXP-003")

    def test_filter_scores_are_matched_by_file_name(self):
        result = self.compare(1.0, 1.0)

        # Only frame 0, an animal, is rejected by the filter. The mistake
        # lowers the F1 of its species and of the empty class.
        species = self.names[self.labels[0]]
        self.assertNotEqual(species, "empty")

        self.assertEqual(
            {
                name for name, values in result["species"].items()
                if values["EXP-003"] < 1
            },
            {"empty", species},
        )

    def test_unfinished_run(self):
        directory = self.write_run("EXP-003", 42, 0.5, finished=False)

        with self.assertRaisesRegex(ValueError, "not finished"):
            load_run(directory)

    def test_unplanned_difference_between_runs(self):
        runs = {
            name: [load_run(self.write_run(name, 42, 0.5))]
            for name in ("EXP-003", "EXP-004")
        }
        changed = copy.deepcopy(runs)
        changed["EXP-004"][0]["config"]["dataloader"]["batch_size"] = 32

        with self.assertRaisesRegex(ValueError, "differ"):
            compare(
                changed, load_filter_scores(self.root / "filter.csv"),
                threshold=0.5, resamples=10,
            )


if __name__ == "__main__":
    unittest.main()
