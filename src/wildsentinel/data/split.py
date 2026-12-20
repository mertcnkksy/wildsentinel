"""Reproducible camera-location-based dataset splitting."""

import random
from math import isclose


def split_locations(
    records: list[dict[str, str]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[str]]:
    """Split unique camera locations into disjoint groups."""

    required = {"train", "val", "test"}

    if set(ratios) != required:
        raise ValueError("Expected train, val and test ratios")

    if any(value <= 0 for value in ratios.values()):
        raise ValueError("Split ratios must be positive")

    if not isclose(sum(ratios.values()), 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    locations = sorted({
        record["location"] for record in records
    })

    rng = random.Random(seed)
    rng.shuffle(locations)

    total = len(locations)

    train_size = round(total * ratios["train"])
    val_size = round(total * ratios["val"])
    test_size = total - train_size - val_size

    if min(train_size, val_size, test_size) < 1:
        raise ValueError("Each split needs at least one location")

    val_end = train_size + val_size

    return {
        "train": locations[:train_size],
        "val": locations[train_size:val_end],
        "test": locations[val_end:],
    }


def split_records(
    records: list[dict[str, str]],
    locations: dict[str, list[str]],
) -> dict[str, list[dict[str, str]]]:
    """Assign records to splits using camera locations."""

    required = {"train", "val", "test"}

    if set(locations) != required:
        raise ValueError("Expected train, val and test locations")

    location_map = {}

    for split_name, sites in locations.items():
        for site in sites:
            if site in location_map:
                raise ValueError(
                    f"Duplicate camera location: {site}"
                )

            location_map[site] = split_name

    result = {
        "train": [],
        "val": [],
        "test": [],
    }

    for record in records:
        site = record["location"]

        if site not in location_map:
            raise ValueError(
                f"Unassigned camera location: {site}"
            )

        split_name = location_map[site]
        result[split_name].append(record)

    return result
