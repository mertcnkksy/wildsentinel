"""Label normalization utilities for Snapshot Serengeti."""

LABEL_MAPPING = {
    "lionmale": "lion",
    "lionfemale": "lion",
    "lioncub": "lion",
}

EXCLUDED_LABELS = {
    "human",
    "fire",
    "otherbird",
    "rodents",
    "reptiles",
    "insectspider",
}


def normalize_label(label: str) -> str:
    """Map related categories to a common species label."""

    return LABEL_MAPPING.get(label, label)


def is_excluded(label: str) -> bool:
    """Check whether a category is outside the project scope."""

    return label in EXCLUDED_LABELS


def build_sequence_labels(
    annotations: list[dict],
    categories: list[dict],
) -> dict[str, set[str]]:
    """Group normalized category labels by sequence ID."""

    category_names = {
        category["id"]: category["name"]
        for category in categories
    }

    sequence_labels: dict[str, set[str]] = {}

    for annotation in annotations:
        sequence_id = annotation["seq_id"]
        category_id = annotation["category_id"]

        label = normalize_label(category_names[category_id])

        sequence_labels.setdefault(sequence_id, set()).add(label)

    return sequence_labels


def filter_sequence_labels(
    sequence_labels: dict[str, set[str]],
) -> dict[str, str]:
    """Keep single-label sequences within the project scope."""

    filtered = {}

    for sequence_id, labels in sequence_labels.items():
        if len(labels) != 1:
            continue

        label = next(iter(labels))

        if is_excluded(label):
            continue

        filtered[sequence_id] = label

    return filtered
