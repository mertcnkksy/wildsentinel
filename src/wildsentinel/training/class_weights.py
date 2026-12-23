"""Class weights for imbalanced training labels."""

import numpy as np


def inverse_sqrt_frequency_weights(labels, num_classes: int) -> np.ndarray:
    """Weight classes by 1/sqrt(count) with an average sample weight of 1."""

    counts = np.bincount(np.asarray(labels), minlength=num_classes)

    if len(counts) != num_classes:
        raise ValueError("Label exceeds the number of classes")

    if not counts.all():
        raise ValueError("Class without samples")

    weights = 1.0 / np.sqrt(counts)

    return weights * counts.sum() / (weights * counts).sum()
