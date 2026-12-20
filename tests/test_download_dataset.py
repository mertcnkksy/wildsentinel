"""Integration tests for the dataset download pipeline."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.download_dataset import load_manifest, run_download


class TestDownloadDataset(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.folder = Path(self.temp.name)
        self.source = self.folder / "source"
        self.output = self.folder / "images"
        self.manifest = self.folder / "manifest.csv"

        self.source.mkdir()

        self.config = {
            "base_url": self.source.as_uri() + "/",
            "output_dir": str(self.output),
            "max_workers": 2,
            "batch_size": 2,
            "progress_interval": 2,
            "timeout_seconds": 10,
            "max_retries": 0,
            "retry_delay_seconds": 0,
            "skip_existing": True,
            "min_free_disk_gb": 0,
            "error_log": str(self.folder / "errors.csv"),
            "report_path": str(self.folder / "report.json"),
        }

        self.records = []

        for i in range(5):
            filename = f"image_{i}.jpg"

            image = Image.new("RGB", (50, 50), "green")
            image.save(self.source / filename)

            self.records.append({
                "split": "train",
                "sequence_id": f"SEQ{i}",
                "location": "A01",
                "file_name": filename,
                "label": "zebra",
            })

    def write_manifest(self):
        with self.manifest.open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(self.records[0]),
            )
            writer.writeheader()
            writer.writerows(self.records)

    def test_manifest_loading(self):
        self.write_manifest()

        result = load_manifest(self.manifest)

        self.assertEqual(result, self.records)

    def test_missing_manifest(self):
        with self.assertRaises(FileNotFoundError):
            load_manifest(self.manifest)

    def test_duplicate_filename(self):
        self.records[1]["file_name"] = "image_0.jpg"
        self.write_manifest()

        with self.assertRaises(ValueError):
            load_manifest(self.manifest)

    def test_duplicate_sequence(self):
        self.records[1]["sequence_id"] = "SEQ0"
        self.write_manifest()

        with self.assertRaises(ValueError):
            load_manifest(self.manifest)

    def test_invalid_split(self):
        self.records[0]["split"] = "invalid"
        self.write_manifest()

        with self.assertRaises(ValueError):
            load_manifest(self.manifest)

    def test_complete_download(self):
        progress = run_download(self.records, self.config)

        self.assertEqual(progress.downloaded, 5)
        self.assertEqual(progress.failed, 0)
        self.assertEqual(progress.percentage, 100)

    def test_resume_download(self):
        run_download(self.records, self.config)

        progress = run_download(self.records, self.config)

        self.assertEqual(progress.skipped, 5)
        self.assertEqual(progress.downloaded, 0)

    def test_failed_download(self):
        (self.source / "image_0.jpg").unlink()

        progress = run_download(self.records, self.config)

        self.assertEqual(progress.failed, 1)
        self.assertEqual(progress.downloaded, 4)
        self.assertTrue(Path(self.config["error_log"]).exists())

    def test_final_report(self):
        run_download(self.records, self.config)

        report = json.loads(
            Path(self.config["report_path"]).read_text()
        )

        self.assertTrue(report["completed"])
        self.assertTrue(report["successful"])
        self.assertEqual(report["statistics"]["processed"], 5)

    def test_invalid_batch_size(self):
        self.config["batch_size"] = 0

        with self.assertRaises(ValueError):
            run_download(self.records, self.config)
