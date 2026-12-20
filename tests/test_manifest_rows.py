"""Unit tests for atomic manifest writing."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from wildsentinel.data.manifest import write_manifest_rows


class TestManifestRows(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.path = Path(self.temp.name) / "manifest.csv"

        self.records = [
            {
                "split": "train",
                "sequence_id": "seq2",
                "location": "I03",
                "file_name": "empty.jpg",
                "label": "empty",
            },
            {
                "split": "val",
                "sequence_id": "seq1",
                "location": "B04",
                "file_name": "zebra.jpg",
                "label": "zebra",
            },
        ]

    def write(self):
        return write_manifest_rows(self.records, self.path)

    def read(self):
        with self.path.open(
            encoding="utf-8", newline=""
        ) as file:
            return list(csv.DictReader(file))

    def test_create_manifest(self):
        self.write()
        self.assertTrue(self.path.is_file())

    def test_record_count(self):
        self.assertEqual(self.write(), 2)

    def test_preserve_order(self):
        self.write()
        self.assertEqual(self.read(), self.records)

    def test_reproducible_bytes(self):
        self.write()
        first = self.path.read_bytes()
        self.write()
        self.assertEqual(first, self.path.read_bytes())

    def test_create_parent_directory(self):
        self.path = self.path.parent / "nested" / "manifest.csv"
        self.write()
        self.assertTrue(self.path.is_file())

    def test_empty_manifest(self):
        self.records = []
        with self.assertRaises(ValueError):
            self.write()

    def test_missing_field(self):
        del self.records[0]["label"]
        with self.assertRaises(ValueError):
            self.write()

    def test_extra_field(self):
        self.records[0]["extra"] = "invalid"
        with self.assertRaises(ValueError):
            self.write()

    def test_invalid_split(self):
        self.records[0]["split"] = "unknown"
        with self.assertRaises(ValueError):
            self.write()

    def test_empty_value(self):
        self.records[0]["location"] = ""
        with self.assertRaises(ValueError):
            self.write()

    def test_whitespace_value(self):
        self.records[0]["label"] = "   "
        with self.assertRaises(ValueError):
            self.write()

    def test_invalid_value_type(self):
        self.records[0]["location"] = None
        with self.assertRaises(ValueError):
            self.write()

    def test_duplicate_file(self):
        self.records[1]["file_name"] = "empty.jpg"
        with self.assertRaises(ValueError):
            self.write()

    def test_duplicate_sequence(self):
        self.records[1]["sequence_id"] = "seq2"
        with self.assertRaises(ValueError):
            self.write()

    def test_no_temporary_files(self):
        self.write()
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])

    def test_preserve_existing_on_invalid_input(self):
        self.write()
        original = self.path.read_bytes()

        self.records[0]["label"] = ""

        with self.assertRaises(ValueError):
            self.write()

        self.assertEqual(self.path.read_bytes(), original)

    def test_atomic_replace_failure(self):
        self.write()
        original = self.path.read_bytes()

        self.records[0]["file_name"] = "new.jpg"

        with patch.object(
            Path, "replace", side_effect=OSError("Disk error")
        ):
            with self.assertRaises(OSError):
                self.write()

        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])

    def test_write_failure_cleanup(self):
        self.write()
        original = self.path.read_bytes()

        with patch.object(
            csv.DictWriter,
            "writerows",
            side_effect=OSError("Write failed"),
        ):
            with self.assertRaises(OSError):
                self.write()

        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
