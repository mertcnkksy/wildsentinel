"""Memory-mapped datasets for image classification."""

import csv
import json
import os

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset

from wildsentinel.data.image_cache import compute_file_sha256


class CachedImageDataset(Dataset):
    """Read verified image caches with process-local memory mapping."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        image_shape: tuple[int, int, int] = (3, 224, 320),
        verify_image_checksum: bool = False,
        class_names: list[str] | None = None,
    ) -> None:
        """Load binary labels, or class indices if names are given."""

        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid dataset split: {split}")

        if (
            not isinstance(image_shape, tuple)
            or len(image_shape) != 3
            or any(
                type(value) is not int or value <= 0
                for value in image_shape
            )
            or image_shape[0] != 3
        ):
            raise ValueError("Invalid RGB image shape")

        self.split = split
        self.image_shape = image_shape
        self.class_names = class_names

        self.directory = Path(cache_dir).resolve() / split

        self.images_path = self.directory / "images.npy"
        self.records_path = self.directory / "records.csv"
        self.metadata_path = self.directory / "metadata.json"

        self._images = None
        self._pid = None

        for path in (
            self.images_path,
            self.records_path,
            self.metadata_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

        self.metadata = json.loads(
            self.metadata_path.read_text(encoding="utf-8")
        )

        self._validate_metadata()

        if compute_file_sha256(
            self.records_path
        ) != self.metadata["records_sha256"]:
            raise ValueError("Records checksum mismatch")

        if verify_image_checksum:
            if compute_file_sha256(
                self.images_path
            ) != self.metadata["cache_sha256"]:
                raise ValueError("Image checksum mismatch")

        self.labels = self._load_labels()

        self._validate_array()

    def _validate_metadata(self) -> None:
        """Validate published cache metadata."""

        metadata = self.metadata

        if not isinstance(metadata, dict):
            raise ValueError("Invalid cache metadata")

        required = {
            "schema_version",
            "split",
            "total",
            "empty",
            "animal",
            "shape",
            "dtype",
            "layout",
            "verified",
            "pixel_mismatches",
            "cache_sha256",
            "records_sha256",
            "size_bytes",
            "file_size_bytes",
        }

        if not required.issubset(metadata):
            raise ValueError("Incomplete cache metadata")

        if metadata["schema_version"] != 1:
            raise ValueError("Unsupported metadata version")

        if metadata["split"] != self.split:
            raise ValueError("Cache split mismatch")

        if metadata["verified"] is not True:
            raise ValueError("Cache has not been verified")

        if metadata["pixel_mismatches"] != 0:
            raise ValueError("Cache contains pixel mismatches")

        total = metadata["total"]

        if type(total) is not int or total <= 0:
            raise ValueError("Invalid dataset size")

        if metadata["dtype"] != "uint8":
            raise ValueError("Expected uint8 cache")

        if metadata["layout"] != "CHW":
            raise ValueError("Expected CHW cache")

        expected_shape = [total, *self.image_shape]

        if metadata["shape"] != expected_shape:
            raise ValueError("Metadata shape mismatch")

    def _load_labels(self) -> np.ndarray:
        """Load labels and validate record alignment."""

        labels = []
        classes = []

        with self.records_path.open(
            encoding="utf-8",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            required = {
                "index",
                "split",
                "sequence_id",
                "location",
                "file_name",
                "label",
                "binary_label",
            }

            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Invalid records columns")

            for index, row in enumerate(reader):
                if row["index"] != str(index):
                    raise ValueError(
                        f"Record index mismatch at {index}"
                    )

                if row["split"] != self.split:
                    raise ValueError(
                        f"Record split mismatch at {index}"
                    )

                if any(
                    not row.get(key, "").strip()
                    for key in (
                        "sequence_id",
                        "location",
                        "file_name",
                        "label",
                    )
                ):
                    raise ValueError(
                        f"Missing record field at {index}"
                    )

                if row["binary_label"] not in ("0", "1"):
                    raise ValueError(
                        f"Invalid binary label at {index}"
                    )

                label = int(row["binary_label"])
                expected = int(row["label"] != "empty")

                if label != expected:
                    raise ValueError(
                        f"Binary label mismatch at {index}"
                    )

                labels.append(label)
                classes.append(row["label"])

        if len(labels) != self.metadata["total"]:
            raise ValueError("Record count mismatch")

        result = np.asarray(labels, dtype=np.int64)

        animal_count = int(result.sum())
        empty_count = len(result) - animal_count

        if animal_count != self.metadata["animal"]:
            raise ValueError("Animal count mismatch")

        if empty_count != self.metadata["empty"]:
            raise ValueError("Empty count mismatch")

        if self.class_names is not None:
            result = self._class_indices(classes)

        result.flags.writeable = False

        return result

    def _class_indices(self, classes: list[str]) -> np.ndarray:
        """Convert label names into configured class indices."""

        unknown = set(classes) - set(self.class_names)

        if unknown:
            raise ValueError(f"Unknown label: {sorted(unknown)[0]}")

        positions = {
            name: index for index, name in enumerate(self.class_names)
        }

        return np.asarray(
            [positions[name] for name in classes],
            dtype=np.int64,
        )

    def _open_array(self) -> np.memmap:
        """Open an independent read-only memory mapping."""

        array = np.load(
            self.images_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        if not isinstance(array, np.memmap):
            raise ValueError("Expected memory-mapped array")

        if array.shape != (len(self.labels), *self.image_shape):
            raise ValueError("Image array shape mismatch")

        if array.dtype != np.uint8:
            raise ValueError("Image array dtype mismatch")

        if not array.flags.c_contiguous:
            raise ValueError("Expected contiguous image array")

        if array.flags.writeable:
            raise ValueError("Expected read-only image cache")

        if array.nbytes != self.metadata["size_bytes"]:
            raise ValueError("Image payload size mismatch")

        actual_size = self.images_path.stat().st_size

        if actual_size != array.offset + array.nbytes:
            raise ValueError("Invalid image file size")

        if actual_size != self.metadata["file_size_bytes"]:
            raise ValueError("Metadata file size mismatch")

        return array

    def _validate_array(self) -> None:
        """Validate the array without retaining an open mapping."""

        array = self._open_array()
        del array

    def _get_images(self) -> np.memmap:
        """Create a separate memory mapping for each worker."""

        pid = os.getpid()

        if self._images is None or self._pid != pid:
            self._images = self._open_array()
            self._pid = pid

        return self._images

    def __getstate__(self) -> dict:
        """Exclude memory mappings when serializing the dataset."""

        state = self.__dict__.copy()

        state["_images"] = None
        state["_pid"] = None

        return state

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, int]:

        if isinstance(index, bool) or not isinstance(
            index, (int, np.integer)
        ):
            raise TypeError("Dataset index must be an integer")

        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range")

        images = self._get_images()

        image = torch.from_numpy(images[index].copy())
        label = int(self.labels[index])

        return image, label

    def read_records(self) -> list[dict[str, str]]:
        """Return the cache records in image order."""

        with self.records_path.open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    @property
    def class_counts(self) -> dict[str, int]:
        """Return class frequencies."""

        if self.class_names is not None:
            counts = np.bincount(
                self.labels, minlength=len(self.class_names)
            )

            return dict(zip(self.class_names, counts.tolist()))

        animal = int(self.labels.sum())

        return {
            "empty": len(self.labels) - animal,
            "animal": animal,
        }
