"""Apply verified replacement records to the dataset manifest."""

import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.download_dataset import load_manifest
from wildsentinel.data.downloader import verify_image


def main() -> None:
    folder = Path("data/processed")

    original_path = folder / "manifest_original.csv"
    manifest_path = folder / "manifest.csv"
    replacement_path = Path("configs/replacements.json")

    original = load_manifest(original_path)

    replacements = json.loads(
        replacement_path.read_text(encoding="utf-8")
    )

    mapping = {
        r["old_file"]: r for r in replacements
    }

    if len(mapping) != 16 or len(replacements) != 16:
        raise ValueError("Expected 16 unique replacements")

    if len(original) != 78901:
        raise ValueError("Unexpected original manifest size")

    updated = []
    replaced = 0

    for record in original:
        row = record.copy()

        if row["file_name"] in mapping:
            replacement = mapping[row["file_name"]]

            if row["split"] != "train" or row["label"] != "empty":
                raise ValueError("Invalid replacement target")

            if replacement["split"] != "train":
                raise ValueError("Invalid replacement split")

            if replacement["label"] != "empty":
                raise ValueError("Invalid replacement label")

            if row["location"] != replacement["location"]:
                raise ValueError("Camera mismatch")

            if row["sequence_id"] != replacement["old_sequence"]:
                raise ValueError("Original sequence mismatch")

            image = Path("data/images") / replacement["new_file"]

            if not verify_image(image):
                raise ValueError(f"Invalid image: {image}")

            row["file_name"] = replacement["new_file"]
            row["sequence_id"] = replacement["new_sequence"]

            replaced += 1

        updated.append(row)

    if replaced != 16:
        raise ValueError("Replacement count mismatch")

    for key in ("file_name", "sequence_id"):
        if len({r[key] for r in updated}) != len(original):
            raise ValueError(f"Duplicate {key}")

    for key in ("split", "location", "label"):
        before = Counter(r[key] for r in original)
        after = Counter(r[key] for r in updated)

        if before != after:
            raise ValueError(f"Distribution changed: {key}")

    current = load_manifest(manifest_path)

    if current != original and current != updated:
        raise ValueError("Unexpected existing manifest changes")

    temp_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=folder,
            suffix=".tmp",
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)

            writer = csv.DictWriter(
                temp,
                fieldnames=list(original[0]),
            )

            writer.writeheader()
            writer.writerows(updated)

        if load_manifest(temp_path) != updated:
            raise ValueError("Manifest verification failed")

        temp_path.replace(manifest_path)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    print("=== REPLACEMENT COMPLETE ===")
    print("Original records:", len(original))
    print("Updated records:", len(updated))
    print("Replaced records:", replaced)
    print("Distribution preserved: True")
    print("Original backup preserved: True")


if __name__ == "__main__":
    main()
