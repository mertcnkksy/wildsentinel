"""Atomic publication of verified image caches."""

import csv
import fcntl
import json
import os
import shutil

from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

from wildsentinel.data.image_cache import (
    compute_file_sha256,
    verify_cache_split,
)


def sync_directory(path: Path) -> None:
    """Synchronize directory metadata."""
    descriptor = os.open(
        path,
        os.O_RDONLY | os.O_DIRECTORY,
    )

    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_cache_records(
    path: Path,
    records: list[dict],
) -> None:
    """Store records in their exact cache index order."""
    fields = [
        "index",
        "split",
        "sequence_id",
        "location",
        "file_name",
        "label",
        "binary_label",
    ]

    with path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for index, record in enumerate(records):
            writer.writerow({
                "index": index,
                "split": record["split"],
                "sequence_id": record["sequence_id"],
                "location": record["location"],
                "file_name": record["file_name"],
                "label": record["label"],
                "binary_label": int(
                    record["label"] != "empty"
                ),
            })

        file.flush()
        os.fsync(file.fileno())


def write_cache_metadata(
    path: Path,
    metadata: dict,
) -> None:
    """Persist cache metadata."""
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def publish_cache_split(
    records: list[dict],
    split: str,
    config: dict,
    manifest_sha256: str,
    working_dir: str | Path,
    output_root: str | Path,
    sample_size: int = 100,
) -> dict:
    """Verify and atomically publish a completed split."""

    if split not in ("train", "val", "test"):
        raise ValueError("Invalid dataset split")

    if not records:
        raise ValueError("Empty record list")

    working = Path(working_dir)
    root = Path(output_root)

    destination = root / split
    partial = working / "images.partial.npy"

    if not working.is_dir():
        raise FileNotFoundError(working)

    root.mkdir(parents=True, exist_ok=True)

    if working.stat().st_dev != root.stat().st_dev:
        raise ValueError(
            "Working and output directories must share a filesystem"
        )

    generation_lock = working / ".generation.lock"
    publish_lock = root / f".{split}.publish.lock"

    with (
        generation_lock.open("a+") as generation,
        publish_lock.open("a+") as publication,
    ):
        for lock in (generation, publication):
            try:
                fcntl.flock(
                    lock.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )
            except BlockingIOError as error:
                raise RuntimeError(
                    "Cache generation or publication is active"
                ) from error

        if os.path.lexists(destination):
            raise FileExistsError(destination)

        report = verify_cache_split(
            records,
            split,
            config,
            manifest_sha256,
            working,
            sample_size=sample_size,
        )

        staging = Path(
            mkdtemp(
                prefix=f".{split}.publish-",
                dir=root,
            )
        )

        try:
            images_path = staging / "images.npy"
            records_path = staging / "records.csv"
            metadata_path = staging / "metadata.json"

            os.link(partial, images_path)

            write_cache_records(
                records_path,
                records,
            )

            animal_count = sum(
                record["label"] != "empty"
                for record in records
            )

            metadata = {
                "schema_version": 1,
                "cache_version": config["cache_version"],
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "split": split,
                "total": len(records),
                "empty": len(records) - animal_count,
                "animal": animal_count,
                "preprocessing": config["preprocessing"],
                "shape": report["shape"],
                "dtype": report["dtype"],
                "layout": report["layout"],
                "size_bytes": report["size_bytes"],
                "file_size_bytes": report["file_size_bytes"],
                "manifest_sha256": manifest_sha256,
                "cache_sha256": report["cache_sha256"],
                "records_sha256": compute_file_sha256(
                    records_path
                ),
                "fingerprint": report["fingerprint"],
                "verified_samples": report["verified_samples"],
                "pixel_mismatches": report["pixel_mismatches"],
                "verified": True,
            }

            write_cache_metadata(
                metadata_path,
                metadata,
            )

            sync_directory(staging)

            if os.path.lexists(destination):
                raise FileExistsError(destination)

            os.rename(staging, destination)

            sync_directory(root)

        finally:
            if staging.exists():
                shutil.rmtree(staging)

        partial.unlink()
        sync_directory(working)

        return metadata
