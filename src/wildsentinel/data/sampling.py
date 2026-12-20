"""Reproducible dataset sampling utilities."""

import random


def undersample_empty(
    records: list[dict[str, str]],
    target_size: int,
    seed: int,
) -> list[dict[str, str]]:
    """Reduce empty records while preserving all animal records."""

    if target_size <= 0:
        raise ValueError("Target size must be positive")

    if target_size > len(records):
        raise ValueError("Target size exceeds available records")

    animals = [
        record for record in records
        if record["label"] != "empty"
    ]

    empty = [
        record for record in records
        if record["label"] == "empty"
    ]

    if target_size < len(animals):
        raise ValueError(
            "Target size cannot preserve all animal records"
        )

    animals.sort(key=lambda r: r["sequence_id"])
    empty.sort(key=lambda r: r["sequence_id"])

    required_empty = target_size - len(animals)

    rng = random.Random(seed)

    selected_empty = rng.sample(empty, required_empty)

    sampled = animals + selected_empty

    rng.shuffle(sampled)

    return sampled
