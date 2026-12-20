"""Unit tests for parallel image downloading."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from wildsentinel.data.parallel import (
    download_record,
    download_batch,
)


class TestParallelDownload(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.folder = Path(self.temp.name)
        self.source = self.folder / "source"
        self.output = self.folder / "images"

        self.source.mkdir()

        self.config = {
            "base_url": self.source.as_uri() + "/",
            "output_dir": str(self.output),
            "max_workers": 4,
            "timeout_seconds": 10,
            "max_retries": 0,
            "retry_delay_seconds": 0,
            "skip_existing": True,
            "min_free_disk_gb": 0,
        }

        self.records = []

        for i in range(10):
            filename = f"image_{i}.jpg"

            image = Image.new("RGB", (100, 100), "green")
            image.save(self.source / filename)

            self.records.append({"file_name": filename})

    def test_download_record(self):
        result = download_record(self.records[0], self.config)

        self.assertEqual(result["status"], "downloaded")
        self.assertGreater(result["size_bytes"], 0)

    def test_skip_existing(self):
        download_record(self.records[0], self.config)

        result = download_record(self.records[0], self.config)

        self.assertEqual(result["status"], "skipped")

    def test_parallel_batch(self):
        results = download_batch(self.records, self.config)

        self.assertEqual(len(results), 10)

        self.assertTrue(
            all(r["status"] == "downloaded" for r in results)
        )

    def test_empty_batch(self):
        results = download_batch([], self.config)

        self.assertEqual(results, [])

    def test_invalid_workers(self):
        self.config["max_workers"] = 0

        with self.assertRaises(ValueError):
            download_batch(self.records, self.config)

    def test_missing_image(self):
        records = [{"file_name": "missing.jpg"}]

        results = download_batch(records, self.config)

        self.assertEqual(results[0]["status"], "failed")
        self.assertIn("error", results[0])

    def test_mixed_results(self):
        records = self.records + [{"file_name": "missing.jpg"}]

        results = download_batch(records, self.config)

        successful = sum(
            r["status"] == "downloaded" for r in results
        )

        failed = sum(
            r["status"] == "failed" for r in results
        )

        self.assertEqual(successful, 10)
        self.assertEqual(failed, 1)

    def test_path_traversal_rejected(self):
        record = {"file_name": "../outside.jpg"}

        with self.assertRaises(ValueError):
            download_record(record, self.config)

    def test_disk_failure_propagates(self):
        with patch(
            "wildsentinel.data.parallel.check_disk_space",
            side_effect=RuntimeError("Insufficient disk space"),
        ):
            with self.assertRaises(RuntimeError):
                download_batch(self.records, self.config)

    def test_no_duplicate_results(self):
        results = download_batch(self.records, self.config)

        names = {r["file_name"] for r in results}

        self.assertEqual(len(names), len(self.records))
