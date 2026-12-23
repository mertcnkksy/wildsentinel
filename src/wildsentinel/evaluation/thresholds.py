"""Threshold analysis and paired comparison of binary classifiers."""

import numpy as np


def validate_scores(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    """Return validated label and score arrays."""

    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)

    if labels.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Labels and scores must be aligned vectors")

    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be binary")

    labels = labels.astype(np.int64)

    if labels.min(initial=1) == labels.max(initial=0):
        raise ValueError("Both classes are required")

    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")

    if scores.min() < 0 or scores.max() > 1:
        raise ValueError("Scores must be between 0 and 1")

    return labels, scores


def sweep_thresholds(labels, scores) -> dict[str, np.ndarray]:
    """Count decisions at every distinct score, highest first."""

    labels, scores = validate_scores(labels, scores)

    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]

    ends = np.append(np.flatnonzero(np.diff(ordered)), len(ordered) - 1)

    tp = np.cumsum(labels[order])[ends]
    fp = ends + 1 - tp

    positives = int(labels.sum())
    negatives = len(labels) - positives

    return {
        "threshold": ordered[ends],
        "tp": tp,
        "fp": fp,
        "fn": positives - tp,
        "tn": negatives - fp,
    }


def decision_metrics(
    threshold: float,
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict:
    """Return classification and workload metrics."""

    total = tp + fp + fn + tn
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)

    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / total,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": recall,
        "specificity": specificity,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (recall + specificity) / 2,
        "frame_reduction": (fn + tn) / total,
        "forwarded": int(tp + fp),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def metrics_at_threshold(labels, scores, threshold: float) -> dict:
    """Return metrics when scores at or above a threshold pass."""

    labels, scores = validate_scores(labels, scores)
    passed = scores >= threshold

    tp = int((passed & (labels == 1)).sum())
    fp = int((passed & (labels == 0)).sum())

    return decision_metrics(
        threshold,
        tp=tp,
        fp=fp,
        fn=int(labels.sum()) - tp,
        tn=int((labels == 0).sum()) - fp,
    )


def threshold_for_recall(labels, scores, target: float) -> float:
    """Return the highest threshold that reaches a recall target."""

    if not 0 < target <= 1:
        raise ValueError("Recall target must be in (0, 1]")

    sweep = sweep_thresholds(labels, scores)
    recall = sweep["tp"] / (sweep["tp"] + sweep["fn"])

    return float(sweep["threshold"][np.flatnonzero(recall >= target)[0]])


class GroupedRanking:
    """Evaluate weighted groups without sorting scores again."""

    def __init__(self, labels, scores, groups) -> None:
        labels, scores = validate_scores(labels, scores)
        names, codes = np.unique(np.asarray(groups), return_inverse=True)

        if len(codes) != len(labels):
            raise ValueError("Groups must match the labels")

        order = np.argsort(-scores, kind="stable")
        ordered = scores[order]

        self.group_count = len(names)
        self._labels = labels[order]
        self._codes = codes[order]
        self._ends = np.append(
            np.flatnonzero(np.diff(ordered)), len(ordered) - 1
        )

    def _counts(self, weights) -> tuple[np.ndarray, np.ndarray]:
        sample = np.asarray(weights)[self._codes]

        tp = np.cumsum(sample * self._labels)[self._ends]
        fp = np.cumsum(sample * (1 - self._labels))[self._ends]

        if tp[-1] == 0 or fp[-1] == 0:
            raise ValueError("Weighted sample lacks a class")

        return tp, fp

    def average_precision(self, weights) -> float:
        """Return average precision for group weights."""

        tp, fp = self._counts(weights)
        passed = tp + fp

        precision = np.divide(
            tp, passed, out=np.zeros(len(tp)), where=passed > 0
        )
        recall = tp / tp[-1]

        return float(np.sum(np.diff(recall, prepend=0.0) * precision))

    def frame_reduction(self, weights, target: float) -> float:
        """Return frame reduction at a recall target."""

        tp, fp = self._counts(weights)
        index = np.flatnonzero(tp / tp[-1] >= target)[0]

        return float(1 - (tp[index] + fp[index]) / (tp[-1] + fp[-1]))


def paired_group_bootstrap(
    labels,
    baseline_scores,
    candidate_scores,
    groups,
    *,
    recall_target: float = 0.95,
    resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """Compare two models on identical resampled groups."""

    if resamples <= 0:
        raise ValueError("Resamples must be positive")

    baseline = GroupedRanking(labels, baseline_scores, groups)
    candidate = GroupedRanking(labels, candidate_scores, groups)

    count = baseline.group_count
    generator = np.random.default_rng(seed)

    def measure(weights) -> tuple[list[float], list[float]]:
        return (
            [
                model.average_precision(weights)
                for model in (baseline, candidate)
            ],
            [
                model.frame_reduction(weights, recall_target)
                for model in (baseline, candidate)
            ],
        )

    observed = measure(np.ones(count, dtype=np.int64))
    differences = np.empty((resamples, 2))

    for index in range(resamples):
        weights = np.bincount(
            generator.integers(0, count, count),
            minlength=count,
        )
        precision, reduction = measure(weights)

        differences[index] = (
            precision[1] - precision[0],
            reduction[1] - reduction[0],
        )

    result = {
        "groups": count,
        "resamples": resamples,
        "seed": seed,
        "recall_target": recall_target,
    }

    for column, (name, values) in enumerate(
        zip(("average_precision", "frame_reduction"), observed)
    ):
        low, high = np.percentile(differences[:, column], (2.5, 97.5))

        result[name] = {
            "baseline": values[0],
            "candidate": values[1],
            "difference": values[1] - values[0],
            "interval_95": [float(low), float(high)],
            "positive_share": float((differences[:, column] > 0).mean()),
        }

    return result


def replicate_group_bootstrap(
    labels,
    baseline_scores: list,
    candidate_scores: list,
    groups,
    *,
    recall_target: float = 0.95,
    resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """Compare paired training replicates on resampled groups.

    Every resample applies the same groups to all models. The
    reported difference is averaged over the replicates.
    """

    if not baseline_scores or len(baseline_scores) != len(candidate_scores):
        raise ValueError("Replicates must form complete pairs")

    if resamples <= 0:
        raise ValueError("Resamples must be positive")

    pairs = [
        (
            GroupedRanking(labels, first, groups),
            GroupedRanking(labels, second, groups),
        )
        for first, second in zip(baseline_scores, candidate_scores)
    ]

    count = pairs[0][0].group_count
    generator = np.random.default_rng(seed)

    def measure(weights) -> np.ndarray:
        """Return replicate, model and metric values."""

        return np.array([
            [
                (
                    model.average_precision(weights),
                    model.frame_reduction(weights, recall_target),
                )
                for model in pair
            ]
            for pair in pairs
        ])

    observed = measure(np.ones(count, dtype=np.int64))
    differences = np.empty((resamples, 2))

    for index in range(resamples):
        values = measure(
            np.bincount(
                generator.integers(0, count, count),
                minlength=count,
            )
        )
        differences[index] = (values[:, 1] - values[:, 0]).mean(axis=0)

    result = {
        "replicates": len(pairs),
        "groups": count,
        "resamples": resamples,
        "seed": seed,
        "recall_target": recall_target,
    }

    for column, name in enumerate(("average_precision", "frame_reduction")):
        values = observed[:, :, column]
        low, high = np.percentile(differences[:, column], (2.5, 97.5))

        result[name] = {
            "baseline": values[:, 0].tolist(),
            "candidate": values[:, 1].tolist(),
            "differences": (values[:, 1] - values[:, 0]).tolist(),
            "baseline_mean": float(values[:, 0].mean()),
            "candidate_mean": float(values[:, 1].mean()),
            "mean_difference": float(
                (values[:, 1] - values[:, 0]).mean()
            ),
            "interval_95": [float(low), float(high)],
            "positive_share": float((differences[:, column] > 0).mean()),
        }

    return result


def operating_point_bootstrap(
    labels,
    scores,
    groups,
    threshold: float,
    *,
    resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """Estimate group-level intervals at a fixed threshold."""

    if resamples <= 0:
        raise ValueError("Resamples must be positive")

    labels, scores = validate_scores(labels, scores)
    names, codes = np.unique(np.asarray(groups), return_inverse=True)

    if len(codes) != len(labels):
        raise ValueError("Groups must match the labels")

    passed = scores >= threshold
    count = len(names)

    totals = np.stack(
        [
            np.bincount(codes, weights=values, minlength=count)
            for values in (
                passed & (labels == 1),
                labels == 1,
                passed,
                np.ones(len(labels)),
            )
        ],
        axis=1,
    )

    ranking = GroupedRanking(labels, scores, groups)
    generator = np.random.default_rng(seed)
    values = np.empty((resamples, 4))

    def measure(weights) -> tuple[float, ...]:
        found, animals, forwarded, images = weights @ totals

        return (
            found / animals,
            1 - forwarded / images,
            found / forwarded,
            ranking.average_precision(weights),
        )

    observed = measure(np.ones(count, dtype=np.int64))

    for index in range(resamples):
        values[index] = measure(
            np.bincount(
                generator.integers(0, count, count), minlength=count
            )
        )

    intervals = np.percentile(values, (2.5, 97.5), axis=0)

    return {
        "groups": count,
        "resamples": resamples,
        "seed": seed,
        **{
            name: {
                "value": float(observed[column]),
                "interval_95": intervals[:, column].tolist(),
            }
            for column, name in enumerate((
                "recall", "frame_reduction", "precision",
                "average_precision",
            ))
        },
    }
