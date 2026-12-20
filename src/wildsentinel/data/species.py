"""Training-based species selection utilities."""

from collections import Counter


def select_top_species(
    train_records: list[dict[str, str]],
    num_species: int,
) -> list[str]:
    """Select the most frequent animal labels from training data."""

    if num_species < 1:
        raise ValueError("num_species must be positive")

    counts = Counter(
        record["label"]
        for record in train_records
        if record["label"] != "empty"
    )

    if len(counts) < num_species:
        raise ValueError(
            f"Requested {num_species} species, "
            f"but only {len(counts)} are available"
        )

    ranked_species = sorted(
        counts,
        key=lambda label: (-counts[label], label),
    )

    return ranked_species[:num_species]


def filter_selected_species(
    records: list[dict[str, str]],
    species: list[str],
) -> list[dict[str, str]]:
    """Keep selected species and empty camera-trap records."""

    if not species:
        raise ValueError("Species list cannot be empty")

    if "empty" in species:
        raise ValueError("Empty is not an animal species")

    if len(species) != len(set(species)):
        raise ValueError("Duplicate species detected")

    allowed_labels = set(species)
    allowed_labels.add("empty")

    return [
        record
        for record in records
        if record["label"] in allowed_labels
    ]
