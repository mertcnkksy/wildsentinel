"""Unit tests for the memory-mapped training dataset."""

import csv
import json
import pickle
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from wildsentinel.data.image_cache import compute_file_sha256
from wildsentinel.training.dataset import CachedImageDataset


class CachedImageDatasetTests(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.directory = self.root / "train"
        self.directory.mkdir()

        self.images_path = self.directory / "images.npy"
        self.records_path = self.directory / "records.csv"
        self.metadata_path = self.directory / "metadata.json"

        self.shape = (3, 16, 24)

        generator = np.random.default_rng(42)

        self.images = generator.integers(
            0,
            256,
            size=(6, *self.shape),
            dtype=np.uint8,
        )

        np.save(self.images_path, self.images)

        self.records = []

        for index in range(6):
            self.records.append({
                "index": index,
                "split": "train",
                "sequence_id": f"seq_{index}",
                "location": f"A{index:02}",
                "file_name": f"image_{index}.jpg",
                "label": "empty" if index % 2 == 0 else "zebra",
                "binary_label": index % 2,
            })

        self.write_records()

        self.metadata = {
            "schema_version": 1,
            "split": "train",
            "total": 6,
            "empty": 3,
            "animal": 3,
            "shape": [6, *self.shape],
            "dtype": "uint8",
            "layout": "CHW",
            "verified": True,
            "pixel_mismatches": 0,
            "cache_sha256": compute_file_sha256(
                self.images_path
            ),
            "records_sha256": compute_file_sha256(
                self.records_path
            ),
            "size_bytes": self.images.nbytes,
            "file_size_bytes": self.images_path.stat().st_size,
        }

        self.write_metadata()

    def write_records(self):
        with self.records_path.open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(self.records[0]),
            )

            writer.writeheader()
            writer.writerows(self.records)

    def write_metadata(self):
        self.metadata_path.write_text(
            json.dumps(self.metadata),
            encoding="utf-8",
        )

    def refresh_records(self):
        self.write_records()

        self.metadata["records_sha256"] = compute_file_sha256(
            self.records_path
        )

        self.write_metadata()

    def dataset(self, verify=False):
        return CachedImageDataset(
            self.root,
            "train",
            image_shape=self.shape,
            verify_image_checksum=verify,
        )

    def test_dataset_size(self):
        self.assertEqual(len(self.dataset()), 6)

    def test_class_counts(self):
        self.assertEqual(
            self.dataset().class_counts,
            {"empty": 3, "animal": 3},
        )

    def test_tensor_shape(self):
        image, _ = self.dataset()[0]
        self.assertEqual(tuple(image.shape), self.shape)

    def test_tensor_dtype(self):
        image, _ = self.dataset()[0]
        self.assertEqual(image.dtype, torch.uint8)

    def test_tensor_contiguous(self):
        image, _ = self.dataset()[0]
        self.assertTrue(image.is_contiguous())

    def test_cpu_tensor(self):
        image, _ = self.dataset()[0]
        self.assertEqual(image.device.type, "cpu")

    def test_pixel_equality(self):
        dataset = self.dataset()

        for index in range(len(dataset)):
            image, _ = dataset[index]

            np.testing.assert_array_equal(
                image.numpy(),
                self.images[index],
            )

    def test_label_alignment(self):
        dataset = self.dataset()

        for index in range(len(dataset)):
            _, label = dataset[index]
            self.assertEqual(label, index % 2)
            self.assertIsInstance(label, int)

    def test_lazy_loading(self):
        dataset = self.dataset()

        self.assertIsNone(dataset._images)

        dataset[0]

        self.assertIsInstance(dataset._images, np.memmap)

    def test_read_only_mapping(self):
        dataset = self.dataset()
        dataset[0]

        self.assertFalse(dataset._images.flags.writeable)

    def test_read_only_labels(self):
        dataset = self.dataset()

        with self.assertRaises(ValueError):
            dataset.labels[0] = 1

    def test_mutation_protection(self):
        dataset = self.dataset()

        original, _ = dataset[0]
        modified, _ = dataset[0]

        modified.bitwise_xor_(255)

        reloaded, _ = dataset[0]

        self.assertFalse(torch.equal(original, modified))
        self.assertTrue(torch.equal(original, reloaded))

    def test_serialization(self):
        dataset = self.dataset()

        image, label = dataset[0]

        restored = pickle.loads(pickle.dumps(dataset))

        self.assertIsNone(restored._images)
        self.assertIsNone(restored._pid)

        restored_image, restored_label = restored[0]

        self.assertTrue(torch.equal(image, restored_image))
        self.assertEqual(label, restored_label)

    def test_numpy_integer_index(self):
        dataset = self.dataset()

        _, label = dataset[np.int64(1)]

        self.assertEqual(label, 1)

    def test_negative_index(self):
        with self.assertRaises(IndexError):
            self.dataset()[-1]

    def test_out_of_range_index(self):
        with self.assertRaises(IndexError):
            self.dataset()[6]

    def test_invalid_index_types(self):
        dataset = self.dataset()

        for value in (True, False, 1.5, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    dataset[value]

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            CachedImageDataset(self.root, "invalid")

    def test_invalid_image_shape(self):
        for shape in (
            (1, 16, 24),
            (3, 0, 24),
            (3, 16),
            (3, 16, -1),
        ):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    CachedImageDataset(
                        self.root,
                        "train",
                        image_shape=shape,
                    )

    def test_missing_images(self):
        self.images_path.unlink()

        with self.assertRaises(FileNotFoundError):
            self.dataset()

    def test_missing_records(self):
        self.records_path.unlink()

        with self.assertRaises(FileNotFoundError):
            self.dataset()

    def test_missing_metadata(self):
        self.metadata_path.unlink()

        with self.assertRaises(FileNotFoundError):
            self.dataset()

    def test_invalid_metadata_version(self):
        self.metadata["schema_version"] = 99
        self.write_metadata()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_unverified_cache(self):
        self.metadata["verified"] = False
        self.write_metadata()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_pixel_mismatch_metadata(self):
        self.metadata["pixel_mismatches"] = 1
        self.write_metadata()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_metadata_split_mismatch(self):
        self.metadata["split"] = "test"
        self.write_metadata()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_metadata_shape_mismatch(self):
        self.metadata["shape"] = [6, 3, 32, 32]
        self.write_metadata()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_invalid_layout(self):
        self.metadata["layout"] = "HWC"
        self.write_metadata()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_records_checksum_mismatch(self):
        self.records[0]["location"] = "Z99"
        self.write_records()

        with self.assertRaisesRegex(ValueError, "checksum"):
            self.dataset()

    def test_valid_image_checksum(self):
        dataset = self.dataset(verify=True)
        self.assertEqual(len(dataset), 6)

    def test_image_checksum_mismatch(self):
        array = np.load(self.images_path, mmap_mode="r+")

        array[0, 0, 0, 0] ^= 1
        array.flush()
        del array

        with self.assertRaisesRegex(ValueError, "checksum"):
            self.dataset(verify=True)

    def test_invalid_record_index(self):
        self.records[0]["index"] = 5
        self.refresh_records()

        with self.assertRaisesRegex(ValueError, "index"):
            self.dataset()

    def test_invalid_binary_label(self):
        self.records[0]["binary_label"] = 2
        self.refresh_records()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_inconsistent_binary_label(self):
        self.records[0]["binary_label"] = 1
        self.refresh_records()

        with self.assertRaisesRegex(ValueError, "label mismatch"):
            self.dataset()

    def test_record_split_mismatch(self):
        self.records[0]["split"] = "val"
        self.refresh_records()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_class_count_mismatch(self):
        self.metadata["animal"] = 5
        self.write_metadata()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_truncated_image_array(self):
        size = self.images_path.stat().st_size

        with self.images_path.open("r+b") as file:
            file.truncate(size - 32)

        with self.assertRaises(ValueError):
            self.dataset()

    def test_extra_image_bytes(self):
        with self.images_path.open("ab") as file:
            file.write(b"unexpected")

        with self.assertRaises(ValueError):
            self.dataset()

    def test_missing_metadata_field(self):
        del self.metadata["records_sha256"]
        self.write_metadata()

        with self.assertRaises(ValueError):
            self.dataset()

    def test_invalid_array_dtype(self):
        np.save(
            self.images_path,
            self.images.astype(np.float32),
        )

        with self.assertRaisesRegex(ValueError, "dtype"):
            self.dataset()


if __name__ == "__main__":
    unittest.main()
