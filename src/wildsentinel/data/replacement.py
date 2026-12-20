"""Deterministic replacement of corrupted training samples."""

import random
from collections import defaultdict


def build_replacement_pool(
    records: list[dict[str, str]],
    manifest: list[dict[str, str]],
    failed_files: set[str],
    seed: int,
) -> dict[str, list[dict[str, str]]]:
    """Build unused same-camera replacement candidates."""

    used_sequences = {
        record["sequence_id"] for record in manifest
    }

    used_files = {
        record["file_name"] for record in manifest
    }

    failed_records = [
        record for record in manifest
        if record["file_name"] in failed_files
    ]

    if len(failed_records) != len(failed_files):
        raise ValueError("Failed files do not match the manifest")

    locations = set()

    for record in failed_records:
        if record["split"] != "train":
            raise ValueError("Replacement restricted to training data")

        if record["label"] != "empty":
            raise ValueError("Only empty samples can be replaced")

        locations.add(record["location"])

    candidates = defaultdict(list)

    for record in records:
        if record["location"] not in locations:
            continue

        if record["label"] != "empty":
            continue

        if record["sequence_id"] in used_sequences:
            continue

        if record["file_name"] in used_files:
            continue

        candidates[record["location"]].append(record)

    rng = random.Random(seed)

    for location in sorted(locations):
        candidates[location].sort(
            key=lambda record: record["sequence_id"]
        )

        rng.shuffle(candidates[location])

    return dict(candidates)
