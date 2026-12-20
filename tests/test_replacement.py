"""Unit tests for deterministic replacement candidate selection."""

import unittest

from wildsentinel.data.replacement import build_replacement_pool


class TestReplacementPool(unittest.TestCase):

    def setUp(self):
        self.manifest = [
            {
                "sequence_id": "seq1",
                "file_name": "broken.jpg",
                "location": "I03",
                "label": "empty",
                "split": "train",
            }
        ]

        self.records = [
            {
                "sequence_id": f"seq{i}",
                "file_name": f"image{i}.jpg",
                "location": "I03",
                "label": "empty",
            }
            for i in range(2, 12)
        ]

        self.failed = {"broken.jpg"}

    def build_pool(self):
        return build_replacement_pool(
            self.records,
            self.manifest,
            self.failed,
            seed=42,
        )

    def test_candidate_count(self):
        pool = self.build_pool()
        self.assertEqual(len(pool["I03"]), 10)

    def test_reproducibility(self):
        self.assertEqual(self.build_pool(), self.build_pool())

    def test_input_order_independence(self):
        first = self.build_pool()
        self.records.reverse()
        self.assertEqual(first, self.build_pool())

    def test_exclude_used_sequence(self):
        self.records[0]["sequence_id"] = "seq1"
        pool = self.build_pool()
        self.assertEqual(len(pool["I03"]), 9)

    def test_exclude_used_file(self):
        self.records[0]["file_name"] = "broken.jpg"
        pool = self.build_pool()
        self.assertEqual(len(pool["I03"]), 9)

    def test_exclude_animals(self):
        self.records[0]["label"] = "zebra"
        pool = self.build_pool()
        self.assertEqual(len(pool["I03"]), 9)

    def test_same_camera_only(self):
        self.records[0]["location"] = "B06"
        pool = self.build_pool()
        self.assertNotIn("B06", pool)
        self.assertEqual(len(pool["I03"]), 9)

    def test_reject_validation(self):
        self.manifest[0]["split"] = "val"
        with self.assertRaises(ValueError):
            self.build_pool()

    def test_reject_test(self):
        self.manifest[0]["split"] = "test"
        with self.assertRaises(ValueError):
            self.build_pool()

    def test_reject_animal_replacement(self):
        self.manifest[0]["label"] = "lion"
        with self.assertRaises(ValueError):
            self.build_pool()

    def test_unknown_failed_file(self):
        self.failed = {"unknown.jpg"}
        with self.assertRaises(ValueError):
            self.build_pool()

    def test_empty_candidates(self):
        self.records = []
        self.assertEqual(self.build_pool()["I03"], [])

    def test_no_failed_files(self):
        self.failed = set()
        self.assertEqual(self.build_pool(), {})


if __name__ == "__main__":
    unittest.main()
