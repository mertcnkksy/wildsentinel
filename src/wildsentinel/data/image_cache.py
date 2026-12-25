"""Deterministic image preprocessing for memory-mapped caches."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from wildsentinel.data.preprocessing import remove_info_strip


def load_cache_config(path: str | Path) -> dict:
    """Load and validate image cache configuration."""

    config = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    settings = config["preprocessing"]

    for key in ("width", "height"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"Invalid image dimension: {key}")

    required = {
        "channels": 3,
        "color_mode": "RGB",
        "remove_info_strip": True,
        "preserve_aspect_ratio": True,
        "resize_method": "lanczos",
        "padding_color": "black",
        "layout": "CHW",
        "dtype": "uint8",
    }

    for key, expected in required.items():
        if (
            type(settings[key]) is not type(expected)
            or settings[key] != expected
        ):
            raise ValueError(f"Unsupported preprocessing: {key}")

    if config["storage"]["format"] != "npy":
        raise ValueError("Unsupported cache format")

    if config["storage"]["memory_mapped"] is not True:
        raise ValueError("Memory mapping must be enabled")

    for key in ("max_workers", "batch_size", "progress_interval"):
        value = config["generation"][key]

        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid generation setting: {key}")

    splits = config["splits"]

    if not isinstance(splits, list) or not splits:
        raise ValueError("Invalid dataset splits")

    if len(splits) != len(set(splits)):
        raise ValueError("Duplicate dataset splits")

    if not set(splits).issubset({"train", "val", "test"}):
        raise ValueError("Unknown dataset split")

    return config


def get_image_shape(config: dict) -> tuple[int, int, int]:
    """Return the expected CHW cache shape."""

    settings = config["preprocessing"]

    return (
        settings["channels"],
        settings["height"],
        settings["width"],
    )


def preprocess_image(
    path: str | Path,
    config: dict,
    info_strip: bool = True,
) -> np.ndarray:
    """Convert a camera-trap image into a CHW uint8 array.

    Dataset images carry an information strip that must be removed.
    Images of other cameras are used completely.
    """

    settings = config["preprocessing"]

    with Image.open(path) as source:
        image = remove_info_strip(source) if info_strip else source
        image = image.convert("RGB")

        resized = ImageOps.pad(
            image,
            (settings["width"], settings["height"]),
            method=Image.Resampling.LANCZOS,
            color="black",
        )

        array = np.asarray(
            resized,
            dtype=np.uint8,
        ).transpose(2, 0, 1)

        array = np.ascontiguousarray(array)

    if array.shape != get_image_shape(config):
        raise ValueError("Unexpected image shape")

    if array.dtype != np.uint8:
        raise ValueError("Unexpected image dtype")

    return array


def estimate_cache_bytes(
    record_count: int,
    config: dict,
) -> int:
    """Estimate the raw memory-mapped image storage size."""

    if type(record_count) is not int or record_count < 0:
        raise ValueError("Invalid record count")

    channels, height, width = get_image_shape(config)

    return record_count * channels * height * width


def create_cache_array(
    path: str | Path,
    record_count: int,
    config: dict,
) -> np.memmap:
    """Create a new memory-mapped image array without overwriting."""

    import os
    import shutil
    from tempfile import NamedTemporaryFile

    destination = Path(path)

    if type(record_count) is not int or record_count <= 0:
        raise ValueError("Record count must be a positive integer")

    if destination.exists():
        raise FileExistsError(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)

    required = estimate_cache_bytes(record_count, config)

    reserve_gib = config["storage"]["min_free_disk_gib"]

    if type(reserve_gib) not in (int, float) or reserve_gib < 0:
        raise ValueError("Invalid disk space reserve")

    reserve = reserve_gib * 1024**3
    free = shutil.disk_usage(destination.parent).free

    if free < required + reserve + 4096:
        raise OSError("Insufficient disk space for image cache")

    shape = (record_count, *get_image_shape(config))

    temp_path = None

    try:
        with NamedTemporaryFile(
            dir=destination.parent,
            suffix=".tmp",
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)

        array = np.lib.format.open_memmap(
            temp_path,
            mode="w+",
            dtype=np.uint8,
            shape=shape,
        )

        array.flush()
        del array

        os.link(temp_path, destination)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return open_cache_array(
        destination,
        record_count,
        config,
        writable=True,
    )


def open_cache_array(
    path: str | Path,
    record_count: int,
    config: dict,
    writable: bool = False,
) -> np.memmap:
    """Open and validate a memory-mapped image array."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    if type(record_count) is not int or record_count <= 0:
        raise ValueError("Record count must be a positive integer")

    mode = "r+" if writable else "r"

    expected_shape = (record_count, *get_image_shape(config))

    # Validate in read-only mode before allowing modifications.
    array = np.load(
        path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if not isinstance(array, np.memmap):
        raise ValueError("Expected a memory-mapped array")

    if array.shape != expected_shape:
        raise ValueError("Unexpected cache shape")

    if array.dtype != np.uint8:
        raise ValueError("Unexpected cache dtype")

    if not array.flags.c_contiguous:
        raise ValueError("Cache must use C-contiguous layout")

    if path.stat().st_size != array.offset + array.nbytes:
        raise ValueError("Unexpected cache file size")

    if writable:
        del array

        return np.load(
            path,
            mmap_mode=mode,
            allow_pickle=False,
        )

    return array


def build_cache_fingerprint(
    records: list[dict],
    config: dict,
    manifest_sha256: str,
) -> str:
    """Identify the ordered records and preprocessing configuration."""
    import hashlib

    payload = {
        "cache_version": config["cache_version"],
        "preprocessing": config["preprocessing"],
        "manifest_sha256": manifest_sha256,
        "records": records,
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def write_cache_checkpoint(
    path: str | Path,
    split: str,
    total: int,
    completed: int,
    fingerprint: str,
) -> None:
    """Atomically persist progress after cache data is synchronized."""
    import os
    import re
    from datetime import datetime, timezone
    from tempfile import NamedTemporaryFile

    path = Path(path)

    if split not in ("train", "val", "test"):
        raise ValueError("Invalid dataset split")

    if type(total) is not int or total <= 0:
        raise ValueError("Invalid total record count")

    if type(completed) is not int or not 0 <= completed <= total:
        raise ValueError("Invalid completed record count")

    if not isinstance(fingerprint, str) or not re.fullmatch(
        r"[0-9a-f]{64}", fingerprint
    ):
        raise ValueError("Invalid cache fingerprint")

    payload = {
        "schema_version": 1,
        "split": split,
        "total": total,
        "completed": completed,
        "fingerprint": fingerprint,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)

            json.dump(
                payload,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_path, path)

        directory_fd = os.open(
            path.parent,
            os.O_RDONLY | os.O_DIRECTORY,
        )

        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def read_cache_checkpoint(
    path: str | Path,
    split: str,
    total: int,
    fingerprint: str,
) -> int:
    """Validate a checkpoint and return the next record index."""
    import re

    path = Path(path)

    if split not in ("train", "val", "test"):
        raise ValueError("Invalid dataset split")

    if type(total) is not int or total <= 0:
        raise ValueError("Invalid total record count")

    if not isinstance(fingerprint, str) or not re.fullmatch(
        r"[0-9a-f]{64}", fingerprint
    ):
        raise ValueError("Invalid cache fingerprint")

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, dict):
        raise ValueError("Invalid checkpoint structure")

    version = payload.get("schema_version")

    if type(version) is not int or version != 1:
        raise ValueError("Unsupported checkpoint version")

    if payload.get("split") != split:
        raise ValueError("Checkpoint split mismatch")

    stored_total = payload.get("total")

    if type(stored_total) is not int or stored_total != total:
        raise ValueError("Checkpoint record count mismatch")

    if payload.get("fingerprint") != fingerprint:
        raise ValueError("Cache fingerprint mismatch")

    completed = payload.get("completed")

    if type(completed) is not int or not 0 <= completed <= total:
        raise ValueError("Invalid checkpoint progress")

    return completed


def sync_cache_array(
    array: np.memmap,
) -> None:
    """Synchronize cache data before advancing the checkpoint."""
    import os

    if not isinstance(array, np.memmap):
        raise TypeError("Expected a memory-mapped array")

    if not array.flags.writeable or array.mode not in ("r+", "w+"):
        raise ValueError("Expected a writable persistent cache")

    array.flush()

    with open(array.filename, "r+b") as file:
        os.fsync(file.fileno())


def generate_cache_split(
    records: list[dict],
    split: str,
    config: dict,
    manifest_sha256: str,
    output_dir: str | Path,
) -> dict:
    """Generate a resumable, ordered image cache for one split."""
    import fcntl
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor

    if split not in ("train", "val", "test"):
        raise ValueError("Invalid dataset split")

    if not records:
        raise ValueError("Empty record list")

    if any(row["split"] != split for row in records):
        raise ValueError("Record split mismatch")

    total = len(records)

    workers = config["generation"]["max_workers"]
    batch_size = config["generation"]["batch_size"]
    interval = config["generation"]["progress_interval"]

    image_dir = Path(config["image_dir"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    partial = output / "images.partial.npy"
    checkpoint = output / "progress.json"
    final = output / "images.npy"
    lock_path = output / ".generation.lock"

    fingerprint = build_cache_fingerprint(
        records,
        config,
        manifest_sha256,
    )

    def process(record):
        path = image_dir / record["file_name"]

        try:
            return preprocess_image(path, config)
        except Exception as error:
            raise RuntimeError(
                f"Image processing failed: {path}"
            ) from error

    def format_duration(seconds):
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        return f"{hours:02}:{minutes:02}:{seconds:02}"

    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError as error:
            raise RuntimeError(
                "Cache generation already running"
            ) from error

        if final.exists():
            raise FileExistsError(
                f"Final cache already exists: {final}"
            )

        if checkpoint.exists():
            if not config["storage"]["resume"]:
                raise RuntimeError("Resume is disabled")

            completed = read_cache_checkpoint(
                checkpoint,
                split,
                total,
                fingerprint,
            )

            if not partial.exists() and completed > 0:
                raise FileNotFoundError(
                    "Checkpoint exists but cache is missing"
                )

        else:
            if partial.exists():
                raise RuntimeError(
                    "Partial cache exists without checkpoint"
                )

            completed = 0

            write_cache_checkpoint(
                checkpoint,
                split,
                total,
                completed,
                fingerprint,
            )

        if partial.exists():
            array = open_cache_array(
                partial,
                total,
                config,
                writable=True,
            )
        else:
            array = create_cache_array(
                partial,
                total,
                config,
            )

        initial = completed
        start = time.perf_counter()

        reserve = (
            config["storage"]["min_free_disk_gib"]
            * 1024**3
        )

        print(f"\n=== IMAGE CACHE | {split.upper()} ===")
        print(f"Total: {total:,}")
        print(f"Cached: {initial:,}")
        print(f"Pending: {total - initial:,}")
        print(f"Workers: {workers}")
        print(f"Batch size: {batch_size}")
        print(f"Resolution: {array.shape[3]}x{array.shape[2]}")
        print(f"Resume: {initial > 0}")
        print()

        last_report = initial

        try:
            with ThreadPoolExecutor(
                max_workers=workers
            ) as executor:

                while completed < total:
                    end = min(completed + batch_size, total)

                    batch_records = records[completed:end]

                    required = estimate_cache_bytes(
                        len(batch_records),
                        config,
                    )

                    free = shutil.disk_usage(output).free

                    if free < reserve + required:
                        raise OSError(
                            "Insufficient free disk space"
                        )

                    results = list(
                        executor.map(process, batch_records)
                    )

                    for index, image in enumerate(
                        results,
                        start=completed,
                    ):
                        if image.shape != array.shape[1:]:
                            raise ValueError(
                                f"Unexpected shape at index {index}"
                            )

                        if image.dtype != np.uint8:
                            raise ValueError(
                                f"Unexpected dtype at index {index}"
                            )

                        array[index] = image

                    sync_cache_array(array)

                    write_cache_checkpoint(
                        checkpoint,
                        split,
                        total,
                        end,
                        fingerprint,
                    )

                    completed = end

                    del results

                    if (
                        completed - last_report >= interval
                        or completed == total
                    ):
                        elapsed = time.perf_counter() - start

                        speed = (
                            (completed - initial) / elapsed
                            if elapsed > 0 else 0
                        )

                        eta = (
                            (total - completed) / speed
                            if speed > 0 else 0
                        )

                        percent = 100 * completed / total

                        print(
                            f"[{percent:6.2f}%] "
                            f"{completed:,}/{total:,} | "
                            f"Speed: {speed:.2f} img/s | "
                            f"Elapsed: {format_duration(elapsed)} | "
                            f"ETA: {format_duration(eta)}",
                            flush=True,
                        )

                        last_report = completed

        except KeyboardInterrupt:
            print("\nGeneration interrupted.")
            print(f"Last checkpoint: {completed:,}/{total:,}")
            print("Run again to resume.")
            raise

        finally:
            del array

        elapsed = time.perf_counter() - start
        generated = completed - initial

        verified = open_cache_array(
            partial,
            total,
            config,
        )

        size_bytes = verified.nbytes
        del verified

        return {
            "split": split,
            "total": total,
            "cached": initial,
            "generated": generated,
            "completed": completed,
            "remaining": total - completed,
            "workers": workers,
            "batch_size": batch_size,
            "elapsed_seconds": round(elapsed, 4),
            "images_per_second": round(
                generated / elapsed if elapsed > 0 else 0,
                3,
            ),
            "size_bytes": size_bytes,
            "fingerprint": fingerprint,
            "generation_complete": completed == total,
        }


def compute_file_sha256(
    path: str | Path,
) -> str:
    """Compute a file checksum using bounded memory."""
    import hashlib

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        while chunk := file.read(8 * 1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def verify_cache_split(
    records: list[dict],
    split: str,
    config: dict,
    manifest_sha256: str,
    output_dir: str | Path,
    sample_size: int = 100,
) -> dict:
    """Verify cache structure, metadata and sampled pixels."""
    import random
    import time

    if split not in ("train", "val", "test"):
        raise ValueError("Invalid dataset split")

    if not records:
        raise ValueError("Empty record list")

    if type(sample_size) is not int or sample_size <= 0:
        raise ValueError("Invalid sample size")

    if any(row["split"] != split for row in records):
        raise ValueError("Record split mismatch")

    start = time.perf_counter()

    output = Path(output_dir)
    partial = output / "images.partial.npy"
    checkpoint = output / "progress.json"

    total = len(records)

    actual_hash = compute_file_sha256(
        config["manifest_path"]
    )

    if actual_hash != manifest_sha256:
        raise ValueError("Manifest changed")

    fingerprint = build_cache_fingerprint(
        records,
        config,
        manifest_sha256,
    )

    completed = read_cache_checkpoint(
        checkpoint,
        split,
        total,
        fingerprint,
    )

    if completed != total:
        raise ValueError(
            f"Incomplete cache: {completed}/{total}"
        )

    array = open_cache_array(
        partial,
        total,
        config,
    )

    expected_bytes = estimate_cache_bytes(
        total,
        config,
    )

    if array.nbytes != expected_bytes:
        raise ValueError("Cache byte size mismatch")

    print(f"\n=== VERIFY CACHE | {split.upper()} ===")
    print(f"Records: {total:,}")
    print(f"Shape: {array.shape}")
    print(f"Dtype: {array.dtype}")
    print(f"Size: {array.nbytes / 1024**3:.3f} GiB")
    print("Checkpoint: COMPLETE")
    print("Manifest: OK")
    print("Fingerprint: OK")

    count = min(sample_size, total)

    generator = random.Random(config["seed"])

    indices = sorted(
        generator.sample(range(total), count)
    )

    image_dir = Path(config["image_dir"])

    print(f"\nPixel verification: {count} images")

    for position, index in enumerate(indices, 1):
        record = records[index]

        source = preprocess_image(
            image_dir / record["file_name"],
            config,
        )

        if not np.array_equal(array[index], source):
            raise ValueError(
                f"Pixel mismatch at index {index}: "
                f"{record['file_name']}"
            )

        if position % 25 == 0 or position == count:
            print(
                f"Verified: {position}/{count}",
                flush=True,
            )

    shape = list(array.shape)
    dtype = str(array.dtype)
    size_bytes = array.nbytes

    del array

    print("\nComputing SHA-256...", flush=True)

    checksum = compute_file_sha256(partial)

    elapsed = time.perf_counter() - start

    return {
        "split": split,
        "total": total,
        "shape": shape,
        "dtype": dtype,
        "layout": "CHW",
        "size_bytes": size_bytes,
        "file_size_bytes": partial.stat().st_size,
        "verified_samples": count,
        "pixel_mismatches": 0,
        "manifest_sha256": manifest_sha256,
        "cache_sha256": checksum,
        "fingerprint": fingerprint,
        "elapsed_seconds": round(elapsed, 4),
        "verified": True,
    }
