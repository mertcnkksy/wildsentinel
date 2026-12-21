"""Unit tests for the memory-mapped image cache."""

import copy
import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from PIL import Image

from wildsentinel.data.image_cache import (
    load_cache_config,
    get_image_shape,
    preprocess_image,
    estimate_cache_bytes,
    create_cache_array,
    open_cache_array,
    build_cache_fingerprint,
    write_cache_checkpoint,
    read_cache_checkpoint,
    sync_cache_array,
    compute_file_sha256,
)


class ImageCacheTests(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.config = load_cache_config(
            Path(__file__).resolve().parents[1]
            / "configs"
            / "image_cache.json"
        )

        self.config["storage"]["min_free_disk_gib"] = 0

        self.path = self.root / "images.npy"
        self.progress = self.root / "progress.json"

        self.records = [
            {
                "file_name": "first.jpg",
                "sequence_id": "seq1",
                "location": "A01",
                "label": "empty",
                "split": "train",
            },
            {
                "file_name": "second.jpg",
                "sequence_id": "seq2",
                "location": "B01",
                "label": "zebra",
                "split": "train",
            },
        ]

        self.manifest_hash = "a" * 64

        self.fingerprint = build_cache_fingerprint(
            self.records,
            self.config,
            self.manifest_hash,
        )

    def test_image_shape(self):
        self.assertEqual(
            get_image_shape(self.config),
            (3, 224, 320),
        )

    def test_storage_estimation(self):
        self.assertEqual(
            estimate_cache_bytes(100, self.config),
            100 * 3 * 224 * 320,
        )

    def test_zero_storage_estimation(self):
        self.assertEqual(
            estimate_cache_bytes(0, self.config),
            0,
        )

    def test_negative_storage_estimation(self):
        with self.assertRaises(ValueError):
            estimate_cache_bytes(-1, self.config)

    def test_preprocessing(self):
        source = self.root / "image.jpg"

        Image.new(
            "RGB",
            (2048, 1536),
            (100, 150, 200),
        ).save(source)

        array = preprocess_image(source, self.config)

        self.assertEqual(array.shape, (3, 224, 320))
        self.assertEqual(array.dtype, np.uint8)
        self.assertTrue(array.flags.c_contiguous)

    def test_create_memmap(self):
        array = create_cache_array(
            self.path, 2, self.config
        )

        self.assertIsInstance(array, np.memmap)
        self.assertEqual(array.shape, (2, 3, 224, 320))
        self.assertEqual(array.dtype, np.uint8)
        self.assertTrue(array.flags.writeable)

        del array

    def test_cache_persistence(self):
        array = create_cache_array(
            self.path, 2, self.config
        )

        array[0] = 42
        array[1] = 123

        sync_cache_array(array)
        del array

        array = open_cache_array(
            self.path, 2, self.config
        )

        self.assertTrue(np.all(array[0] == 42))
        self.assertTrue(np.all(array[1] == 123))

        del array

    def test_read_only_cache(self):
        array = create_cache_array(
            self.path, 2, self.config
        )
        del array

        array = open_cache_array(
            self.path, 2, self.config
        )

        self.assertFalse(array.flags.writeable)

        with self.assertRaises(ValueError):
            array[0] = 0

        del array

    def test_overwrite_protection(self):
        array = create_cache_array(
            self.path, 2, self.config
        )
        del array

        with self.assertRaises(FileExistsError):
            create_cache_array(
                self.path, 2, self.config
            )

    def test_invalid_record_count(self):
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    create_cache_array(
                        self.path, count, self.config
                    )

    def test_missing_cache(self):
        with self.assertRaises(FileNotFoundError):
            open_cache_array(
                self.path, 2, self.config
            )

    def test_invalid_shape(self):
        array = create_cache_array(
            self.path, 2, self.config
        )
        del array

        with self.assertRaises(ValueError):
            open_cache_array(
                self.path, 3, self.config
            )

    def test_invalid_dtype(self):
        np.save(
            self.path,
            np.zeros(
                (2, 3, 224, 320),
                dtype=np.float32,
            ),
        )

        with self.assertRaises(ValueError):
            open_cache_array(
                self.path, 2, self.config
            )

    def test_truncated_cache(self):
        array = create_cache_array(
            self.path, 2, self.config
        )
        del array

        with self.path.open("r+b") as file:
            file.truncate(self.path.stat().st_size - 128)

        previous_size = self.path.stat().st_size

        with self.assertRaises(ValueError):
            open_cache_array(
                self.path,
                2,
                self.config,
                writable=True,
            )

        self.assertEqual(
            self.path.stat().st_size,
            previous_size,
        )

    def test_disk_protection(self):
        with patch(
            "shutil.disk_usage",
            return_value=SimpleNamespace(free=0),
        ):
            with self.assertRaises(OSError):
                create_cache_array(
                    self.path, 2, self.config
                )

        self.assertFalse(self.path.exists())

    def test_fingerprint_determinism(self):
        result = build_cache_fingerprint(
            self.records,
            self.config,
            self.manifest_hash,
        )

        self.assertEqual(result, self.fingerprint)
        self.assertEqual(len(result), 64)

    def test_record_order_changes_fingerprint(self):
        result = build_cache_fingerprint(
            list(reversed(self.records)),
            self.config,
            self.manifest_hash,
        )

        self.assertNotEqual(result, self.fingerprint)

    def test_manifest_changes_fingerprint(self):
        result = build_cache_fingerprint(
            self.records,
            self.config,
            "b" * 64,
        )

        self.assertNotEqual(result, self.fingerprint)

    def test_resolution_changes_fingerprint(self):
        config = copy.deepcopy(self.config)
        config["preprocessing"]["width"] = 384

        result = build_cache_fingerprint(
            self.records,
            config,
            self.manifest_hash,
        )

        self.assertNotEqual(result, self.fingerprint)

    def test_checkpoint_roundtrip(self):
        write_cache_checkpoint(
            self.progress,
            "train",
            100,
            70,
            self.fingerprint,
        )

        completed = read_cache_checkpoint(
            self.progress,
            "train",
            100,
            self.fingerprint,
        )

        self.assertEqual(completed, 70)

    def test_invalid_checkpoint_progress(self):
        for completed in (-1, 101, True, 1.5):
            with self.subTest(completed=completed):
                with self.assertRaises(ValueError):
                    write_cache_checkpoint(
                        self.progress,
                        "train",
                        100,
                        completed,
                        self.fingerprint,
                    )

    def test_checkpoint_fingerprint_mismatch(self):
        write_cache_checkpoint(
            self.progress,
            "train",
            100,
            70,
            self.fingerprint,
        )

        with self.assertRaises(ValueError):
            read_cache_checkpoint(
                self.progress,
                "train",
                100,
                "b" * 64,
            )

    def test_checkpoint_split_mismatch(self):
        write_cache_checkpoint(
            self.progress,
            "train",
            100,
            70,
            self.fingerprint,
        )

        with self.assertRaises(ValueError):
            read_cache_checkpoint(
                self.progress,
                "val",
                100,
                self.fingerprint,
            )

    def test_corrupted_checkpoint(self):
        self.progress.write_text(
            '{"completed":',
            encoding="utf-8",
        )

        with self.assertRaises(json.JSONDecodeError):
            read_cache_checkpoint(
                self.progress,
                "train",
                100,
                self.fingerprint,
            )

    def test_atomic_checkpoint_failure(self):
        write_cache_checkpoint(
            self.progress,
            "train",
            100,
            50,
            self.fingerprint,
        )

        original = self.progress.read_bytes()

        with patch(
            "os.replace",
            side_effect=OSError("Simulated failure"),
        ):
            with self.assertRaises(OSError):
                write_cache_checkpoint(
                    self.progress,
                    "train",
                    100,
                    70,
                    self.fingerprint,
                )

        self.assertEqual(
            self.progress.read_bytes(),
            original,
        )

        self.assertEqual(
            list(self.root.glob("*.tmp")),
            [],
        )

    def test_file_sha256(self):
        path = self.root / "sample.txt"
        path.write_bytes(b"abc")

        self.assertEqual(
            compute_file_sha256(path),
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad",
        )


if __name__ == "__main__":
    unittest.main()
