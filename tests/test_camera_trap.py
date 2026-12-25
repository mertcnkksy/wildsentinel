"""Tests for the camera-trap demonstration."""

import csv
import json
import subprocess
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np

from PIL import Image

from wildsentinel.data.image_cache import preprocess_image
from wildsentinel.inference import camera_trap


CONFIG = {"preprocessing": {"channels": 3, "width": 480, "height": 336}}


class StubSystem:
    """Forward bright images and call them a zebra or empty."""

    def __init__(self):
        self.images = []

    def predict(self, image):
        self.images.append(image)
        level = float(image.mean())
        forwarded = level > 40

        return {
            "forwarded": forwarded,
            "animal_probability": level / 255,
            "label": (
                ("zebra" if level > 120 else "empty") if forwarded else None
            ),
            "probability": 0.8 if forwarded else None,
        }


class PreprocessingTests(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_info_strip_is_removed_by_default(self):
        image = Image.new("RGB", (2048, 1536), "black")
        image.paste("white", (0, 1436, 2048, 1536))
        image.save(self.root / "a.png")

        self.assertEqual(
            preprocess_image(self.root / "a.png", CONFIG).max(), 0
        )

    def test_camera_image_keeps_its_lower_border(self):
        width, height = camera_trap.CAMERA_SIZE
        image = Image.new("RGB", (width, height), "black")
        image.paste("white", (0, height - 100, width, height))
        image.save(self.root / "a.png")
        result = preprocess_image(
            self.root / "a.png", CONFIG, info_strip=False
        )

        self.assertEqual(result.shape, (3, 336, 480))
        self.assertEqual(result[:, -5].min(), 255)

    def test_camera_size_needs_no_black_borders(self):
        Image.new("RGB", camera_trap.CAMERA_SIZE, "white").save(
            self.root / "a.png"
        )
        result = preprocess_image(
            self.root / "a.png", CONFIG, info_strip=False
        )

        self.assertEqual(result.min(), 255)


class CameraTrapTests(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.images = self.root / "images"
        self.images.mkdir()

        for name, level in (("a", 10), ("b", 80), ("c", 200)):
            Image.new("RGB", (2048, 1536), (level,) * 3).save(
                self.images / f"{name}.JPG"
            )

        self.system = StubSystem()

    def process(self):
        paths = camera_trap.find_images(self.images)

        return [
            camera_trap.process_frame(self.system, path, CONFIG)
            for path in paths
        ]

    def test_images_are_sorted_and_other_files_ignored(self):
        (self.images / "notes.txt").write_text("x")
        Image.new("RGB", (8, 8)).save(self.images / "0.jpeg")

        self.assertEqual(
            [path.name for path in camera_trap.find_images(self.images)],
            ["0.jpeg", "a.JPG", "b.JPG", "c.JPG"],
        )

    def test_folder_without_images(self):
        empty = self.root / "empty"
        empty.mkdir()

        with self.assertRaisesRegex(ValueError, "No JPEG"):
            camera_trap.find_images(empty)

    def test_records_describe_decisions_and_time(self):
        first, second, third = self.process()

        self.assertEqual(first["decision"], "removed")
        self.assertIsNone(first["label"])
        self.assertEqual(second["decision"], "kept")
        self.assertEqual(second["label"], "empty")
        self.assertEqual(third["label"], "zebra")

        for record in (first, second, third):
            self.assertGreater(record["preprocess_ms"], 0)
            self.assertAlmostEqual(
                record["total_ms"],
                record["preprocess_ms"] + record["inference_ms"],
            )

    def test_summary(self):
        result = camera_trap.summarize(self.process())

        self.assertEqual(result["frames"], 3)
        self.assertEqual(result["kept"], 2)
        self.assertAlmostEqual(result["frame_reduction"], 1 / 3)
        self.assertEqual(result["labels"], {"empty": 1, "zebra": 1})
        self.assertLessEqual(
            result["total_ms"]["median"], result["total_ms"]["p95"]
        )

    def test_saved_results_and_untouched_sources(self):
        before = {
            path.name: path.read_bytes() for path in self.images.iterdir()
        }
        output = self.root / "output"
        output.mkdir()
        camera_trap.save_results(output, self.process(), "test device")

        with (output / "results.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))

        self.assertEqual([row["file"] for row in rows],
                         ["a.JPG", "b.JPG", "c.JPG"])
        self.assertEqual(
            json.loads((output / "summary.json").read_text())["frames"], 3
        )

        page = (output / "report.html").read_text(encoding="utf-8")

        self.assertIn("Zebra", page)
        self.assertIn("No clear animal", page)
        self.assertEqual(len(list((output / "thumbnails").iterdir())), 3)
        self.assertEqual(before, {
            path.name: path.read_bytes() for path in self.images.iterdir()
        })

    def test_file_names_are_escaped_in_the_report(self):
        path = self.images / "<b>x.JPG"
        Image.new("RGB", (2048, 1536), "white").save(path, format="JPEG")
        record = camera_trap.process_frame(self.system, path, CONFIG)
        output = self.root / "output"
        output.mkdir()
        camera_trap.save_results(output, [record], "test")

        self.assertNotIn(
            "<b>x", (output / "report.html").read_text(encoding="utf-8")
        )

    def test_capture_uses_the_camera_size(self):
        path = self.root / "photo.jpg"

        def fake(command, **options):
            Image.new("RGB", camera_trap.CAMERA_SIZE).save(path)
            self.command = command

            return subprocess.CompletedProcess(command, 0)

        with patch.object(camera_trap.subprocess, "run", fake):
            camera_trap.capture_photo(path)

        width, height = map(str, camera_trap.CAMERA_SIZE)
        self.assertEqual(self.command[0], "rpicam-still")
        self.assertIn("--nopreview", self.command)
        self.assertEqual(
            self.command[self.command.index("--width") + 1], width
        )
        self.assertEqual(
            self.command[self.command.index("--height") + 1], height
        )

    def test_missing_camera_software(self):
        with patch.object(
            camera_trap.subprocess, "run", side_effect=FileNotFoundError
        ):
            with self.assertRaisesRegex(RuntimeError, "rpicam-still"):
                camera_trap.capture_photo(self.root / "photo.jpg")

    def test_camera_failure_reports_the_reason(self):
        error = subprocess.CalledProcessError(
            255, "rpicam-still", stderr="ERROR: *** no cameras available ***"
        )

        with patch.object(camera_trap.subprocess, "run", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "no cameras"):
                camera_trap.capture_photo(self.root / "photo.jpg")


if __name__ == "__main__":
    unittest.main()
