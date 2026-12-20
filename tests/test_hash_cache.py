"""Unit tests for parallel image hash computation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from wildsentinel.data.hash_cache import hash_record, hash_batch


class TestHashCache(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.record = {
            "sequence_id": "seq1",
            "file_name": "sample.jpg",
            "location": "I09",
            "label": "empty",
            "split": "train",
        }

        image = Image.new("RGB", (2048, 1536), "gray")
        image.save(self.root / "sample.jpg")

    def test_valid_record(self):
        result = hash_record(self.record, self.root)

        self.assertIsNone(result["error"])
        self.assertIsNotNone(result["dhash"])

    def test_hash_format(self):
        result = hash_record(self.record, self.root)

        self.assertRegex(result["dhash"], r"^[0-9a-f]{16}$")

    def test_metadata_preservation(self):
        result = hash_record(self.record, self.root)

        for key, value in self.record.items():
            self.assertEqual(result[key], value)

    def test_missing_file(self):
        self.record["file_name"] = "missing.jpg"

        result = hash_record(self.record, self.root)

        self.assertIsNone(result["dhash"])
        self.assertIsNotNone(result["error"])

    def test_corrupted_file(self):
        (self.root / "sample.jpg").write_bytes(b"invalid")

        result = hash_record(self.record, self.root)

        self.assertIsNone(result["dhash"])
        self.assertIsNotNone(result["error"])

    def test_unsupported_resolution(self):
        image = Image.new("RGB", (100, 100), "white")
        image.save(self.root / "sample.jpg")

        result = hash_record(self.record, self.root)

        self.assertIsNone(result["dhash"])
        self.assertIsNotNone(result["error"])

    def test_empty_batch(self):
        self.assertEqual(hash_batch([], self.root), [])

    def test_invalid_worker_count(self):
        for workers in (0, -1, 1.5, True, "4", None):
            with self.subTest(workers=workers):
                with self.assertRaises(ValueError):
                    hash_batch(
                        [self.record],
                        self.root,
                        max_workers=workers,
                    )

    def test_reproducibility(self):
        first = hash_record(self.record, self.root)
        second = hash_record(self.record, self.root)

        self.assertEqual(first, second)

    def test_parallel_consistency(self):
        records = [self.record.copy() for _ in range(5)]

        serial = hash_batch(records, self.root, max_workers=1)
        parallel = hash_batch(records, self.root, max_workers=4)

        self.assertEqual(serial, parallel)
        self.assertTrue(all(r["error"] is None for r in parallel))

    def test_order_preservation(self):
        records = [
            {**self.record, "sequence_id": f"seq{i}"}
            for i in range(5)
        ]

        results = hash_batch(records, self.root, max_workers=4)

        self.assertEqual(
            [r["sequence_id"] for r in results],
            [r["sequence_id"] for r in records],
        )

    def test_partial_failure(self):
        records = [
            self.record,
            {**self.record, "file_name": "missing.jpg"},
        ]

        results = hash_batch(records, self.root, max_workers=2)

        self.assertEqual(len(results), 2)
        self.assertIsNone(results[0]["error"])
        self.assertIsNotNone(results[1]["error"])
        self.assertIsNone(results[1]["dhash"])


if __name__ == "__main__":
    unittest.main()
