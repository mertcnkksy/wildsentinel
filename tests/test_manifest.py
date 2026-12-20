"""Unit tests for dataset manifest generation."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from wildsentinel.data.manifest import write_manifest


class TestManifest(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.path = Path(self.temp.name) / "manifest.csv"

        self.splits = {
            "train": [
                self.make_record("B", "A01", "zebra"),
                self.make_record("A", "A01", "empty"),
            ],
            "val": [
                self.make_record("C", "B02", "lion"),
            ],
            "test": [
                self.make_record("D", "C03", "elephant"),
            ],
        }

    def make_record(self, seq, location, label):
        return {
            "sequence_id": seq,
            "location": location,
            "file_name": f"{seq}.jpg",
            "label": label,
        }

    def read_manifest(self):
        with self.path.open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_file_creation(self):
        write_manifest(self.splits, self.path)
        self.assertTrue(self.path.is_file())

    def test_record_count(self):
        count = write_manifest(self.splits, self.path)

        self.assertEqual(count, 4)
        self.assertEqual(len(self.read_manifest()), 4)

    def test_csv_columns(self):
        write_manifest(self.splits, self.path)
        rows = self.read_manifest()

        self.assertEqual(
            list(rows[0]),
            ["split", "sequence_id", "location", "file_name", "label"],
        )

    def test_correct_labels(self):
        write_manifest(self.splits, self.path)
        rows = self.read_manifest()

        labels = {r["sequence_id"]: r["label"] for r in rows}

        self.assertEqual(labels, {
            "A": "empty",
            "B": "zebra",
            "C": "lion",
            "D": "elephant",
        })

    def test_deterministic_order(self):
        write_manifest(self.splits, self.path)
        first = self.path.read_bytes()

        self.splits["train"].reverse()
        write_manifest(self.splits, self.path)
        second = self.path.read_bytes()

        self.assertEqual(first, second)

    def test_split_assignment(self):
        write_manifest(self.splits, self.path)
        rows = self.read_manifest()

        self.assertEqual(
            [r["split"] for r in rows],
            ["train", "train", "val", "test"],
        )

    def test_missing_split(self):
        del self.splits["test"]

        with self.assertRaises(ValueError):
            write_manifest(self.splits, self.path)

    def test_directory_creation(self):
        path = self.path.parent / "nested" / "manifest.csv"

        write_manifest(self.splits, path)

        self.assertTrue(path.is_file())
