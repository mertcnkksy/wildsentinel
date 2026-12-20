"""Unit tests for reproducible random undersampling."""

import unittest

from wildsentinel.data.sampling import undersample_empty


class TestSampling(unittest.TestCase):

    def setUp(self):
        self.records = [
            {"sequence_id": f"E{i}", "label": "empty"}
            for i in range(100)
        ]

        self.records += [
            {"sequence_id": f"A{i}", "label": "zebra"}
            for i in range(20)
        ]

    def test_target_size(self):
        result = undersample_empty(self.records, 60, 42)
        self.assertEqual(len(result), 60)

    def test_preserve_all_animals(self):
        result = undersample_empty(self.records, 60, 42)

        before = [
            r for r in self.records if r["label"] != "empty"
        ]

        after = [
            r for r in result if r["label"] != "empty"
        ]

        self.assertCountEqual(before, after)

    def test_empty_count(self):
        result = undersample_empty(self.records, 60, 42)

        empty = sum(r["label"] == "empty" for r in result)

        self.assertEqual(empty, 40)

    def test_reproducibility(self):
        first = undersample_empty(self.records, 60, 42)
        second = undersample_empty(self.records, 60, 42)

        self.assertEqual(first, second)

    def test_input_order_independence(self):
        first = undersample_empty(self.records, 60, 42)
        second = undersample_empty(self.records[::-1], 60, 42)

        self.assertEqual(first, second)

    def test_no_duplicate_sequences(self):
        result = undersample_empty(self.records, 60, 42)

        unique = {r["sequence_id"] for r in result}

        self.assertEqual(len(result), len(unique))

    def test_invalid_target_size(self):
        with self.assertRaises(ValueError):
            undersample_empty(self.records, 0, 42)

    def test_target_exceeds_dataset(self):
        with self.assertRaises(ValueError):
            undersample_empty(self.records, 200, 42)

    def test_target_below_animal_count(self):
        with self.assertRaises(ValueError):
            undersample_empty(self.records, 10, 42)

    def test_exact_animal_count(self):
        result = undersample_empty(self.records, 20, 42)

        self.assertEqual(len(result), 20)
        self.assertTrue(all(r["label"] != "empty" for r in result))
