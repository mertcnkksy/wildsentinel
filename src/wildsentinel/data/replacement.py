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


def apply_replacements(
    manifest: list[dict[str, str]],
    replacements: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Apply deterministic replacements while preserving row order."""

    mapping = {
        item["old_file"]: item
        for item in replacements
    }

    if len(mapping) != len(replacements):
        raise ValueError("Duplicate replacement source")

    used_files = {
        row["file_name"] for row in manifest
    }

    used_sequences = {
        row["sequence_id"] for row in manifest
    }

    if len(used_files) != len(manifest):
        raise ValueError("Duplicate original file")

    if len(used_sequences) != len(manifest):
        raise ValueError("Duplicate original sequence")

    updated = []
    replaced = 0

    for record in manifest:
        row = record.copy()
        replacement = mapping.get(row["file_name"])

        if replacement is not None:
            if row["split"] != "train":
                raise ValueError("Only training samples can be replaced")

            if row["label"] != "empty":
                raise ValueError("Only empty samples can be replaced")

            if replacement["split"] != row["split"]:
                raise ValueError("Split mismatch")

            if replacement["label"] != row["label"]:
                raise ValueError("Label mismatch")

            if replacement["location"] != row["location"]:
                raise ValueError("Camera mismatch")

            if replacement["old_sequence"] != row["sequence_id"]:
                raise ValueError("Original sequence mismatch")

            new_file = replacement["new_file"]
            new_sequence = replacement["new_sequence"]

            if not new_file or not new_sequence:
                raise ValueError("Empty replacement identifier")

            if new_file in used_files:
                raise ValueError("Replacement file already used")

            if new_sequence in used_sequences:
                raise ValueError("Replacement sequence already used")

            used_files.add(new_file)
            used_sequences.add(new_sequence)

            row["file_name"] = new_file
            row["sequence_id"] = new_sequence

            replaced += 1

        updated.append(row)

    if replaced != len(replacements):
        raise ValueError("Unmatched replacement records")

    return updated
