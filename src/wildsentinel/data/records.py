"""Build dataset records from images and labels."""

from typing import Any

from wildsentinel.data.sequences import (
    select_representative_frame,
)


def build_records(
    sequences: dict[str, list[dict[str, Any]]],
    labels: dict[str, str],
) -> list[dict[str, str]]:
    """Create one labeled record per eligible sequence."""

    records = []

    for sequence_id, images in sequences.items():
        if sequence_id not in labels:
            continue

        locations = {image["location"] for image in images}

        if len(locations) != 1:
            raise ValueError(
                f"Inconsistent locations: {sequence_id}"
            )

        frame = select_representative_frame(images)

        records.append({
            "sequence_id": sequence_id,
            "location": frame["location"],
            "file_name": frame["file_name"],
            "label": labels[sequence_id],
        })

    return records
