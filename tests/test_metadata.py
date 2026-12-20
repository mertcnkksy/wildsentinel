"""Unit tests for metadata loading."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from wildsentinel.data.metadata import load_metadata


class TestMetadata(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "metadata.json"

    def test_valid_metadata(self):
        data = {
            "images": [],
            "annotations": [],
            "categories": []
        }

        self.path.write_text(json.dumps(data), encoding="utf-8")

        self.assertEqual(load_metadata(self.path), data)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_metadata(self.path)

    def test_missing_keys(self):
        self.path.write_text("{}", encoding="utf-8")

        with self.assertRaises(ValueError):
            load_metadata(self.path)

    def test_invalid_type(self):
        data = {
            "images": "invalid",
            "annotations": [],
            "categories": []
        }

        self.path.write_text(json.dumps(data), encoding="utf-8")

        with self.assertRaises(ValueError):
            load_metadata(self.path)
