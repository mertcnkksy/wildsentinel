"""Integration tests for cache generation and publication."""

import csv
import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from wildsentinel.data.image_cache import (
    load_cache_config,
    generate_cache_split,
    verify_cache_split,
    open_cache_array,
    compute_file_sha256,
    sync_cache_array,
    preprocess_image,
    write_cache_checkpoint,
)

from wildsentinel.data.cache_publish import (
    publish_cache_split,
)


class CacheIntegrationTests(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.working = self.root / "working"
        self.output = self.root / "published"
        self.final = self.output / "train"

        self.images.mkdir()

        self.config = load_cache_config(
            Path(__file__).resolve().parents[1]
            / "configs"
            / "image_cache.json"
        )

        self.config["image_dir"] = str(self.images)
        self.config["storage"]["min_free_disk_gib"] = 0
        self.config["generation"]["max_workers"] = 2
        self.config["generation"]["batch_size"] = 2

        self.records = []

        for index in range(5):
            filename = f"image_{index}.jpg"

            Image.new(
                "RGB",
                (2048, 1536),
                (index * 40, 100, 150),
            ).save(self.images / filename)

            self.records.append({
                "split": "train",
                "sequence_id": f"seq_{index}",
                "location": f"A{index:02}",
                "file_name": filename,
                "label": "empty" if index % 2 == 0 else "zebra",
            })

        manifest = self.root / "manifest.csv"

        with manifest.open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(self.records[0]),
            )

            writer.writeheader()
            writer.writerows(self.records)

        self.config["manifest_path"] = str(manifest)
        self.digest = compute_file_sha256(manifest)
        self.partial = self.working / "images.partial.npy"

    def generate(self):
        return generate_cache_split(
            self.records,
            "train",
            self.config,
            self.digest,
            self.working,
        )

    def verify(self):
        return verify_cache_split(
            self.records,
            "train",
            self.config,
            self.digest,
            self.working,
            sample_size=5,
        )

    def publish(self):
        return publish_cache_split(
            self.records,
            "train",
            self.config,
            self.digest,
            self.working,
            self.output,
            sample_size=5,
        )

    def test_parallel_generation(self):
        report = self.generate()

        self.assertEqual(report["generated"], 5)
        self.assertEqual(report["remaining"], 0)
        self.assertTrue(report["generation_complete"])

    def test_pixel_order(self):
        self.generate()

        cache = open_cache_array(
            self.partial, 5, self.config
        )

        for index, record in enumerate(self.records):
            expected = preprocess_image(
                self.images / record["file_name"],
                self.config,
            )

            np.testing.assert_array_equal(
                cache[index], expected
            )

        del cache

    def test_resume_after_interruption(self):
        def interrupted(
            path, split, total, completed, fingerprint
        ):
            write_cache_checkpoint(
                path, split, total, completed, fingerprint
            )

            if completed == 2:
                raise RuntimeError("Simulated interruption")

        with patch(
            "wildsentinel.data.image_cache.write_cache_checkpoint",
            side_effect=interrupted,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Simulated interruption"
            ):
                self.generate()

        report = self.generate()

        self.assertEqual(report["cached"], 2)
        self.assertEqual(report["generated"], 3)
        self.assertTrue(self.verify()["verified"])

    def test_full_cache_reuse(self):
        self.generate()

        with patch(
            "wildsentinel.data.image_cache.preprocess_image",
            side_effect=AssertionError("Unexpected processing"),
        ):
            report = self.generate()

        self.assertEqual(report["cached"], 5)
        self.assertEqual(report["generated"], 0)

    def test_empty_records(self):
        self.records = []

        with self.assertRaises(ValueError):
            self.generate()

    def test_split_mismatch(self):
        self.records[0]["split"] = "test"

        with self.assertRaises(ValueError):
            self.generate()

    def test_missing_source_image(self):
        (self.images / "image_0.jpg").unlink()

        with self.assertRaises(RuntimeError):
            self.generate()

    def test_successful_verification(self):
        self.generate()
        report = self.verify()

        self.assertTrue(report["verified"])
        self.assertEqual(report["verified_samples"], 5)
        self.assertEqual(report["pixel_mismatches"], 0)

    def test_pixel_corruption(self):
        self.generate()

        cache = open_cache_array(
            self.partial,
            5,
            self.config,
            writable=True,
        )

        cache[2, 0, 100, 100] ^= 1

        sync_cache_array(cache)
        del cache

        with self.assertRaisesRegex(
            ValueError, "Pixel mismatch at index 2"
        ):
            self.verify()

    def test_manifest_change(self):
        self.generate()

        Path(self.config["manifest_path"]).write_text(
            "changed",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            ValueError, "Manifest changed"
        ):
            self.verify()

    def test_atomic_publication(self):
        self.generate()

        original_hash = compute_file_sha256(self.partial)

        metadata = self.publish()

        self.assertTrue(self.final.is_dir())
        self.assertFalse(self.partial.exists())
        self.assertTrue(metadata["verified"])

        self.assertEqual(
            compute_file_sha256(self.final / "images.npy"),
            original_hash,
        )

    def test_publication_failure_recovery(self):
        self.generate()

        with patch(
            "wildsentinel.data.cache_publish.os.rename",
            side_effect=OSError("Simulated failure"),
        ):
            with self.assertRaises(OSError):
                self.publish()

        self.assertFalse(self.final.exists())
        self.assertTrue(self.partial.exists())

        self.assertEqual(
            list(self.output.glob(".train.publish-*")),
            [],
        )

        self.assertTrue(self.publish()["verified"])

    def test_overwrite_protection(self):
        self.generate()
        self.publish()

        with self.assertRaises(FileExistsError):
            self.publish()

    def test_metadata_integrity(self):
        self.generate()
        metadata = self.publish()

        stored = json.loads(
            (self.final / "metadata.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(stored, metadata)
        self.assertEqual(stored["total"], 5)
        self.assertEqual(stored["empty"], 3)
        self.assertEqual(stored["animal"], 2)
        self.assertEqual(stored["manifest_sha256"], self.digest)

        self.assertEqual(
            stored["records_sha256"],
            compute_file_sha256(self.final / "records.csv"),
        )

    def test_records_integrity(self):
        self.generate()
        self.publish()

        with (self.final / "records.csv").open(
            encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 5)

        for index, row in enumerate(rows):
            original = self.records[index]

            self.assertEqual(int(row["index"]), index)
            self.assertEqual(
                row["file_name"], original["file_name"]
            )
            self.assertEqual(
                row["sequence_id"], original["sequence_id"]
            )
            self.assertEqual(
                int(row["binary_label"]),
                int(original["label"] != "empty"),
            )


if __name__ == "__main__":
    unittest.main()
