"""Unit tests for camera-location-based splitting."""

import unittest

from wildsentinel.data.split import split_locations, split_records


class TestSplit(unittest.TestCase):

    def setUp(self):
        self.records = [
            {"location": f"CAM{i}", "label": "zebra"}
            for i in range(100)
        ]

        self.ratios = {
            "train": 0.70,
            "val": 0.15,
            "test": 0.15,
        }

    def test_split_sizes(self):
        result = split_locations(self.records, self.ratios, 42)

        self.assertEqual(len(result["train"]), 70)
        self.assertEqual(len(result["val"]), 15)
        self.assertEqual(len(result["test"]), 15)

    def test_no_location_leakage(self):
        result = split_locations(self.records, self.ratios, 42)

        train = set(result["train"])
        val = set(result["val"])
        test = set(result["test"])

        self.assertFalse(train & val)
        self.assertFalse(train & test)
        self.assertFalse(val & test)

    def test_reproducibility(self):
        first = split_locations(self.records, self.ratios, 42)
        second = split_locations(self.records, self.ratios, 42)

        self.assertEqual(first, second)

    def test_input_order_independence(self):
        first = split_locations(self.records, self.ratios, 42)
        second = split_locations(self.records[::-1], self.ratios, 42)

        self.assertEqual(first, second)

    def test_invalid_ratios(self):
        ratios = {"train": 0.8, "val": 0.2, "test": 0.2}

        with self.assertRaises(ValueError):
            split_locations(self.records, ratios, 42)

    def test_insufficient_locations(self):
        with self.assertRaises(ValueError):
            split_locations(self.records[:2], self.ratios, 42)

    def test_record_preservation(self):
        locations = split_locations(self.records, self.ratios, 42)
        result = split_records(self.records, locations)

        combined = [
            record
            for group in result.values()
            for record in group
        ]

        self.assertCountEqual(combined, self.records)

    def test_duplicate_location(self):
        locations = {
            "train": ["A"],
            "val": ["A"],
            "test": ["B"],
        }

        with self.assertRaises(ValueError):
            split_records([], locations)

    def test_unassigned_location(self):
        locations = {
            "train": ["A"],
            "val": ["B"],
            "test": ["C"],
        }

        with self.assertRaises(ValueError):
            split_records([{"location": "D"}], locations)
