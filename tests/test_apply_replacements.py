"""Unit tests for deterministic manifest replacements."""

import unittest
from copy import deepcopy

from wildsentinel.data.replacement import apply_replacements


class TestApplyReplacements(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                "split": "train",
                "sequence_id": "seq1",
                "location": "I03",
                "file_name": "old.jpg",
                "label": "empty",
            },
            {
                "split": "val",
                "sequence_id": "seq2",
                "location": "B04",
                "file_name": "zebra.jpg",
                "label": "zebra",
            },
        ]

        self.replacements = [
            {
                "old_file": "old.jpg",
                "old_sequence": "seq1",
                "new_file": "new.jpg",
                "new_sequence": "seq3",
                "location": "I03",
                "label": "empty",
                "split": "train",
            }
        ]

    def apply(self):
        return apply_replacements(
            self.records,
            self.replacements,
        )

    def test_valid_replacement(self):
        result = self.apply()
        self.assertEqual(result[0]["file_name"], "new.jpg")
        self.assertEqual(result[0]["sequence_id"], "seq3")

    def test_preserve_original(self):
        original = deepcopy(self.records)
        self.apply()
        self.assertEqual(self.records, original)

    def test_preserve_size(self):
        self.assertEqual(len(self.apply()), len(self.records))

    def test_preserve_order(self):
        result = self.apply()
        self.assertEqual(result[1], self.records[1])

    def test_reproducibility(self):
        self.assertEqual(self.apply(), self.apply())

    def test_empty_replacements(self):
        self.replacements = []
        self.assertEqual(self.apply(), self.records)

    def test_unknown_source(self):
        self.replacements[0]["old_file"] = "unknown.jpg"
        with self.assertRaises(ValueError):
            self.apply()

    def test_duplicate_source(self):
        self.replacements.append(self.replacements[0].copy())
        with self.assertRaises(ValueError):
            self.apply()

    def test_duplicate_destination_file(self):
        self.replacements[0]["new_file"] = "zebra.jpg"
        with self.assertRaises(ValueError):
            self.apply()

    def test_duplicate_destination_sequence(self):
        self.replacements[0]["new_sequence"] = "seq2"
        with self.assertRaises(ValueError):
            self.apply()

    def test_camera_mismatch(self):
        self.replacements[0]["location"] = "O05"
        with self.assertRaises(ValueError):
            self.apply()

    def test_sequence_mismatch(self):
        self.replacements[0]["old_sequence"] = "wrong"
        with self.assertRaises(ValueError):
            self.apply()

    def test_reject_validation(self):
        self.records[0]["split"] = "val"
        with self.assertRaises(ValueError):
            self.apply()

    def test_reject_test(self):
        self.records[0]["split"] = "test"
        with self.assertRaises(ValueError):
            self.apply()

    def test_reject_animal(self):
        self.records[0]["label"] = "lion"
        with self.assertRaises(ValueError):
            self.apply()

    def test_replacement_split_mismatch(self):
        self.replacements[0]["split"] = "test"
        with self.assertRaises(ValueError):
            self.apply()

    def test_replacement_label_mismatch(self):
        self.replacements[0]["label"] = "elephant"
        with self.assertRaises(ValueError):
            self.apply()

    def test_empty_destination(self):
        self.replacements[0]["new_file"] = ""
        with self.assertRaises(ValueError):
            self.apply()


if __name__ == "__main__":
    unittest.main()
