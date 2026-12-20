"""Unit tests for dataset record construction."""

import unittest

from wildsentinel.data.records import build_records


class TestRecords(unittest.TestCase):

    def make_image(self, frame, location="A01"):
        return {
            "frame_num": frame,
            "location": location,
            "file_name": f"image_{frame}.jpg",
        }

    def test_build_record(self):
        sequences = {"A": [self.make_image(1)]}
        labels = {"A": "zebra"}

        result = build_records(sequences, labels)

        self.assertEqual(result, [{
            "sequence_id": "A",
            "location": "A01",
            "file_name": "image_1.jpg",
            "label": "zebra",
        }])

    def test_skip_missing_label(self):
        sequences = {"A": [self.make_image(1)]}

        self.assertEqual(build_records(sequences, {}), [])

    def test_middle_frame_selection(self):
        sequences = {
            "A": [self.make_image(i) for i in [3, 1, 2]]
        }

        result = build_records(sequences, {"A": "lion"})

        self.assertEqual(result[0]["file_name"], "image_2.jpg")

    def test_inconsistent_locations(self):
        sequences = {
            "A": [
                self.make_image(1, "A01"),
                self.make_image(2, "B02"),
            ]
        }

        with self.assertRaises(ValueError):
            build_records(sequences, {"A": "zebra"})

    def test_empty_input(self):
        self.assertEqual(build_records({}, {}), [])

    def test_preserve_empty_label(self):
        sequences = {"A": [self.make_image(1)]}

        result = build_records(sequences, {"A": "empty"})

        self.assertEqual(result[0]["label"], "empty")
