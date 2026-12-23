"""Species metrics and camera-level uncertainty.

Class 0 is the empty class. Macro F1 averages over the species only,
but empty frames that are mistaken for a species still lower it.
"""

import numpy as np


def confusion_matrix(labels, predictions, num_classes: int) -> np.ndarray:
    """Count frames by true class (rows) and predicted class (columns)."""

    labels = np.asarray(labels)
    predictions = np.asarray(predictions)

    if labels.ndim != 1 or labels.shape != predictions.shape or not len(labels):
        raise ValueError("Expected two equal, nonempty vectors")

    for values in (labels, predictions):
        if values.min() < 0 or values.max() >= num_classes:
            raise ValueError("Class index out of range")

    return np.bincount(
        labels * num_classes + predictions,
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)


def class_f1(confusion) -> np.ndarray:
    """Return F1 per class. Classes without true samples are NaN."""

    confusion = np.asarray(confusion, dtype=np.float64)
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)
    support = confusion.sum(axis=-1)
    total = support + confusion.sum(axis=-2)

    return np.divide(
        2 * correct,
        total,
        out=np.full(correct.shape, np.nan),
        where=support > 0,
    )


def macro_f1(confusion):
    """Average F1 over the species that have true samples."""

    return np.nanmean(class_f1(confusion)[..., 1:], axis=-1)


def two_stage_predictions(predictions, animal_scores, threshold) -> np.ndarray:
    """Treat frames rejected by the empty-frame filter as empty."""

    predictions = np.asarray(predictions)
    animal_scores = np.asarray(animal_scores)

    if predictions.shape != animal_scores.shape:
        raise ValueError("Prediction and score counts differ")

    return np.where(animal_scores >= threshold, predictions, 0)


def paired_macro_f1_bootstrap(
    labels,
    baseline: list,
    candidate: list,
    groups,
    num_classes: int,
    resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """Compare mean macro F1 over seeds by resampling whole cameras."""

    if not baseline or len(baseline) != len(candidate):
        raise ValueError("Expected the same number of seeds")

    labels = np.asarray(labels)
    names, group_index = np.unique(np.asarray(groups), return_inverse=True)

    def by_group(predictions):
        predictions = np.asarray(predictions)

        return np.stack([
            confusion_matrix(
                labels[group_index == index],
                predictions[group_index == index],
                num_classes,
            )
            for index in range(len(names))
        ])

    # Axes: experiment, seed, camera, true class, predicted class
    counts = np.stack([
        np.stack([by_group(item) for item in experiment])
        for experiment in (baseline, candidate)
    ]).astype(np.float64)

    def score(multiplicity):
        total = np.einsum("g,esgtp->estp", multiplicity, counts)

        return macro_f1(total).mean(axis=1)

    first, second = score(np.ones(len(names)))
    generator = np.random.default_rng(seed)
    differences = np.empty(resamples)

    for index in range(resamples):
        chosen = generator.integers(0, len(names), len(names))
        low, high = score(
            np.bincount(chosen, minlength=len(names)).astype(np.float64)
        )
        differences[index] = high - low

    return {
        "baseline": float(first),
        "candidate": float(second),
        "difference": float(second - first),
        "interval_95": [
            float(value) for value in np.percentile(differences, [2.5, 97.5])
        ],
        "groups": len(names),
        "resamples": resamples,
        "seed": seed,
    }
