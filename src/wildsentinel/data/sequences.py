"""Camera trap sequence processing utilities."""

from collections import defaultdict
from typing import Any


def group_images_by_sequence(
    images: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group valid images by their sequence ID."""

    sequences = defaultdict(list)

    for image in images:
        if image.get("corrupt", False):
            continue

        sequence_id = image["seq_id"]
        sequences[sequence_id].append(image)

    return dict(sequences)


def select_representative_frame(
    images: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select the middle frame from a sorted sequence."""

    if not images:
        raise ValueError("Cannot select from an empty sequence")

    ordered = sorted(
        images,
        key=lambda image: (
            image["frame_num"],
            image["file_name"],
        ),
    )

    middle_index = len(ordered) // 2

    return ordered[middle_index]
