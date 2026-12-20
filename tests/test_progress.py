"""Unit tests for download progress tracking."""

import unittest
from unittest.mock import patch

from wildsentinel.data.progress import (
    DownloadProgress,
    format_duration,
    format_progress,
)


class TestDownloadProgress(unittest.TestCase):

    def setUp(self):
        self.progress = DownloadProgress(total=100)

    def test_initial_state(self):
        self.assertEqual(self.progress.processed, 0)
        self.assertEqual(self.progress.percentage, 0)
        self.assertIsNone(self.progress.remaining_seconds)

    def test_downloaded_counter(self):
        self.progress.update({
            "status": "downloaded",
            "size_bytes": 1024,
        })

        self.assertEqual(self.progress.downloaded, 1)
        self.assertEqual(self.progress.downloaded_bytes, 1024)

    def test_skipped_counter(self):
        self.progress.update({"status": "skipped"})

        self.assertEqual(self.progress.skipped, 1)
        self.assertEqual(self.progress.downloaded_bytes, 0)

    def test_failed_counter(self):
        self.progress.update({"status": "failed"})

        self.assertEqual(self.progress.failed, 1)

    def test_percentage(self):
        for _ in range(25):
            self.progress.update({"status": "skipped"})

        self.assertEqual(self.progress.percentage, 25.0)

    def test_invalid_status(self):
        with self.assertRaises(ValueError):
            self.progress.update({"status": "unknown"})

    def test_zero_total(self):
        progress = DownloadProgress(total=0)

        self.assertEqual(progress.percentage, 0.0)

    def test_download_speed(self):
        self.progress.start_time = 0

        self.progress.update({
            "status": "downloaded",
            "size_bytes": 10 * 1024 ** 2,
        })

        with patch(
            "wildsentinel.data.progress.perf_counter",
            return_value=5,
        ):
            self.assertEqual(self.progress.speed_mib, 2.0)

    def test_remaining_time(self):
        self.progress.start_time = 0

        for _ in range(50):
            self.progress.update({"status": "skipped"})

        with patch(
            "wildsentinel.data.progress.perf_counter",
            return_value=100,
        ):
            self.assertEqual(self.progress.remaining_seconds, 100)

    def test_duration_format(self):
        self.assertEqual(format_duration(3661), "01:01:01")
        self.assertEqual(format_duration(0), "00:00:00")
        self.assertEqual(format_duration(None), "--:--:--")

    def test_progress_format(self):
        output = format_progress(self.progress)

        self.assertIn("Downloaded:", output)
        self.assertIn("Skipped:", output)
        self.assertIn("Failed:", output)
        self.assertIn("ETA:", output)
