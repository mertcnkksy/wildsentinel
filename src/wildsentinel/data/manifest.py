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


def write_manifest_rows(
    records: list[dict[str, str]],
    output_path: str | Path,
) -> int:
    """Write ordered manifest records using atomic replacement."""

    from tempfile import NamedTemporaryFile

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not records:
        raise ValueError("Manifest cannot be empty")

    for record in records:
        if set(record) != set(FIELDS):
            raise ValueError("Invalid manifest fields")

        if record["split"] not in {"train", "val", "test"}:
            raise ValueError("Invalid dataset split")

        if any(
            not isinstance(record[key], str)
            or not record[key].strip()
            for key in FIELDS
        ):
            raise ValueError("Invalid manifest value")

    for key in ("file_name", "sequence_id"):
        if len({row[key] for row in records}) != len(records):
            raise ValueError(f"Duplicate {key}")

    temp_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)

            writer = csv.DictWriter(temp, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records)

        with temp_path.open(
            "r", encoding="utf-8", newline=""
        ) as file:
            written = list(csv.DictReader(file))

        if written != records:
            raise ValueError("Manifest verification failed")

        temp_path.replace(path)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return len(records)
