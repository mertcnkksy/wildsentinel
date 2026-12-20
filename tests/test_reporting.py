"""Unit tests for download reporting."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from wildsentinel.data.progress import DownloadProgress
from wildsentinel.data.reporting import (
    append_download_errors,
    save_download_report,
)


class TestReporting(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.folder = Path(self.temp.name)
        self.csv_path = self.folder / "errors.csv"
        self.json_path = self.folder / "report.json"

        self.config = {
            "max_workers": 12,
            "batch_size": 24,
            "max_retries": 3,
            "timeout_seconds": 30,
        }

    def test_no_errors(self):
        results = [{"status": "downloaded"}]

        count = append_download_errors(results, self.csv_path)

        self.assertEqual(count, 0)
        self.assertFalse(self.csv_path.exists())

    def test_error_logging(self):
        results = [{
            "status": "failed",
            "file_name": "image.jpg",
            "error": "Timeout",
        }]

        count = append_download_errors(results, self.csv_path)

        self.assertEqual(count, 1)

        with self.csv_path.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        self.assertEqual(rows[0]["file_name"], "image.jpg")
        self.assertEqual(rows[0]["error"], "Timeout")

    def test_append_errors(self):
        results = [{
            "status": "failed",
            "file_name": "test.jpg",
            "error": "HTTP 404",
        }]

        append_download_errors(results, self.csv_path)
        append_download_errors(results, self.csv_path)

        with self.csv_path.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 2)

    def test_successful_report(self):
        progress = DownloadProgress(total=1)

        progress.update({
            "status": "downloaded",
            "size_bytes": 1024,
        })

        save_download_report(progress, self.config, self.json_path)

        report = json.loads(self.json_path.read_text())

        self.assertTrue(report["completed"])
        self.assertTrue(report["successful"])
        self.assertEqual(report["statistics"]["downloaded_bytes"], 1024)

    def test_failed_report(self):
        progress = DownloadProgress(total=1)
        progress.update({"status": "failed"})

        save_download_report(progress, self.config, self.json_path)

        report = json.loads(self.json_path.read_text())

        self.assertTrue(report["completed"])
        self.assertFalse(report["successful"])

    def test_incomplete_report(self):
        progress = DownloadProgress(total=100)
        progress.update({"status": "skipped"})

        save_download_report(progress, self.config, self.json_path)

        report = json.loads(self.json_path.read_text())

        self.assertFalse(report["completed"])
        self.assertFalse(report["successful"])

    def test_report_configuration(self):
        progress = DownloadProgress(total=10)

        save_download_report(progress, self.config, self.json_path)

        report = json.loads(self.json_path.read_text())

        self.assertEqual(report["configuration"], self.config)

    def test_temporary_file_cleanup(self):
        progress = DownloadProgress(total=10)

        save_download_report(progress, self.config, self.json_path)

        self.assertEqual(list(self.folder.glob("*.tmp")), [])
