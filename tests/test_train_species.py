"""End-to-end CPU tests for species training on a small cache."""

import contextlib
import copy
import csv
import io
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import train_species
from wildsentinel.data.image_cache import compute_file_sha256
from wildsentinel.evaluation.species import confusion_matrix, macro_f1
from wildsentinel.training.config import load_training_config
from wildsentinel.training.model import build_model


ROOT = Path(__file__).resolve().parents[1]
NAMES = ["empty", "lion", "zebra"]


def write_cache(root, split, count, seed, labels=None):
    """Publish a small cache whose colors identify the classes."""

    directory = root / split
    directory.mkdir(parents=True)

    generator = np.random.default_rng(seed)
    labels = np.arange(count) % 3 if labels is None else labels
    images = generator.integers(0, 60, (count, 3, 32, 32), dtype=np.uint8)

    for index, label in enumerate(labels):
        images[index, label] += 150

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
                index, split, f"{split}{index}", f"C{index % 4}",
                f"{split}/{index}.jpg", NAMES[label], int(label != 0),
            ])

    images_path = directory / "images.npy"

    (directory / "metadata.json").write_text(json.dumps({
        "schema_version": 1,
        "split": split,
        "total": count,
        "empty": int((labels == 0).sum()),
        "animal": int((labels != 0).sum()),
        "shape": list(images.shape),
        "dtype": "uint8",
        "layout": "CHW",
        "verified": True,
        "pixel_mismatches": 0,
        "cache_sha256": compute_file_sha256(images_path),
        "records_sha256": compute_file_sha256(directory / "records.csv"),
        "size_bytes": images.nbytes,
        "file_size_bytes": images_path.stat().st_size,
    }), encoding="utf-8")


class SpeciesTrainingTests(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

        write_cache(self.root / "cache", "train", 30, seed=1)
        write_cache(self.root / "cache", "val", 21, seed=2)

        config = load_training_config(
            ROOT / "configs" / "training_exp004.json"
        )
        config["dataset"].update(
            cache_dir=str(self.root / "cache"), width=32, height=32,
            num_classes=3, class_names=NAMES,
        )
        config["model"]["num_classes"] = 3
        config["training"].update(
            device="cpu", mixed_precision=False, max_epochs=3
        )
        config["training"]["feature_extraction"]["epochs"] = 1
        config["training"]["fine_tuning"]["epochs"] = 2
        config["dataloader"].update(
            batch_size=8, num_workers=0, persistent_workers=False
        )
        self.config = config

        # Pretrained weights would need a download.
        patcher = patch.object(
            train_species, "build_model",
            lambda config, pretrained: build_model(config, pretrained=False),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())

    def train(self, name, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            train_species.train(
                copy.deepcopy(self.config), self.root / name, **options
            )

        return self.root / name / "EXP-004"

    def rows(self, path):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        for row in rows:
            row.pop("seconds", None)

        return rows

    def test_complete_run_and_saved_predictions(self):
        result = self.train("run")
        summary = json.loads((result / "summary.json").read_text())
        rows = self.rows(result / "val_predictions.csv")

        self.assertTrue(summary["finished"])
        self.assertEqual(summary["completed_epochs"], 3)
        self.assertEqual(len(rows), 21)
        self.assertEqual(rows[4]["file_name"], "val/4.jpg")
        self.assertEqual(rows[4]["location"], "C0")

        matrix = confusion_matrix(
            [NAMES.index(row["label"]) for row in rows],
            [NAMES.index(row["predicted"]) for row in rows],
            3,
        )

        self.assertAlmostEqual(
            macro_f1(matrix), summary["best_val_macro_f1"]
        )

        for row in rows:
            scores = [float(row[f"p_{name}"]) for name in NAMES]

            self.assertAlmostEqual(sum(scores), 1.0, places=5)
            self.assertEqual(
                row["predicted"], NAMES[int(np.argmax(scores))]
            )

    def test_paused_run_matches_uninterrupted_run(self):
        complete = self.train("complete")

        self.train("paused", stop_after=1)
        paused = self.train("paused")

        self.assertEqual(
            self.rows(complete / "metrics.csv"),
            self.rows(paused / "metrics.csv"),
        )
        self.assertEqual(
            (complete / "val_predictions.csv").read_bytes(),
            (paused / "val_predictions.csv").read_bytes(),
        )

    def test_class_weights_change_the_loss_of_skewed_classes(self):
        write_cache(
            self.root / "skewed", "train", 30, seed=1,
            labels=np.repeat([0, 1, 2], [20, 7, 3]),
        )
        write_cache(self.root / "skewed", "val", 21, seed=2)
        self.config["dataset"]["cache_dir"] = str(self.root / "skewed")

        weighted = self.train("weighted")
        self.config["loss"]["class_weights"] = None
        plain = self.train("plain")

        self.assertNotEqual(
            self.rows(weighted / "metrics.csv")[0]["train_loss"],
            self.rows(plain / "metrics.csv")[0]["train_loss"],
        )

    def test_changed_configuration_cannot_resume(self):
        self.train("run", stop_after=1)
        self.config["optimizer"]["weight_decay"] = 0.5

        with self.assertRaisesRegex(ValueError, "changed"):
            self.train("run")

    def test_binary_configuration_is_rejected(self):
        self.config = load_training_config(
            ROOT / "configs" / "training_exp002.json"
        )

        with self.assertRaisesRegex(ValueError, "species"):
            self.train("run")


if __name__ == "__main__":
    unittest.main()
