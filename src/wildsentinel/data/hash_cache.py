"""Parallel perceptual hash computation utilities."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wildsentinel.data.similarity import (
    compute_file_dhash,
    hash_to_hex,
)


def hash_record(
    record: dict[str, str],
    image_dir: str | Path,
) -> dict:
    """Compute a perceptual hash for one dataset record."""

    path = Path(image_dir) / record["file_name"]

    result = {
        "sequence_id": record["sequence_id"],
        "file_name": record["file_name"],
        "location": record["location"],
        "label": record["label"],
        "split": record["split"],
        "dhash": None,
        "error": None,
    }

    try:
        value = compute_file_dhash(path)
        result["dhash"] = hash_to_hex(value)

    except (OSError, ValueError) as error:
        result["error"] = str(error)

    return result


def hash_batch(
    records: list[dict[str, str]],
    image_dir: str | Path,
    max_workers: int = 4,
) -> list[dict]:
    """Compute hashes concurrently while preserving input order."""

    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")

    if not records:
        return []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(
            executor.map(
                lambda record: hash_record(record, image_dir),
                records,
            )
        )

    return results
