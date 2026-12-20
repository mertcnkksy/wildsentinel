"""Dataset manifest generation utilities."""

import csv
from pathlib import Path


FIELDS = [
    "split",
    "sequence_id",
    "location",
    "file_name",
    "label",
]


def write_manifest(
    splits: dict[str, list[dict[str, str]]],
    output_path: str | Path,
) -> int:
    """Write dataset records to a reproducible CSV manifest."""

    path = Path(output_path)

    required = {"train", "val", "test"}

    if set(splits) != required:
        raise ValueError("Expected train, val and test splits")

    path.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()

        for split_name in ("train", "val", "test"):
            records = sorted(
                splits[split_name],
                key=lambda record: record["sequence_id"],
            )

            for record in records:
                writer.writerow({
                    "split": split_name,
                    "sequence_id": record["sequence_id"],
                    "location": record["location"],
                    "file_name": record["file_name"],
                    "label": record["label"],
                })

                count += 1

    return count
