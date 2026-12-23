"""Unit tests for threshold analysis and model comparison."""

import unittest

import numpy as np

from sklearn.metrics import average_precision_score

from wildsentinel.evaluation.thresholds import (
    GroupedRanking,
    metrics_at_threshold,
    operating_point_bootstrap,
    paired_group_bootstrap,
    replicate_group_bootstrap,
    sweep_thresholds,
    threshold_for_recall,
    validate_scores,
)


class ThresholdTestCase(unittest.TestCase):

    def setUp(self):
        generator = np.random.default_rng(7)

        self.labels = (generator.random(600) < 0.2).astype(int)
        self.scores = np.round(
            np.clip(
                0.3 * self.labels + 0.7 * generator.random(600), 0, 1
            ),
            2,
        )
        self.groups = generator.integers(0, 12, 600)


class TestThresholds(ThresholdTestCase):

    def test_known_example(self):
        sweep = sweep_thresholds([1, 0, 1, 0], [0.9, 0.9, 0.4, 0.1])

        self.assertEqual(sweep["threshold"].tolist(), [0.9, 0.4, 0.1])
        self.assertEqual(sweep["tp"].tolist(), [1, 2, 2])
        self.assertEqual(sweep["fp"].tolist(), [1, 1, 2])
        self.assertEqual(sweep["fn"].tolist(), [1, 0, 0])
        self.assertEqual(sweep["tn"].tolist(), [1, 1, 0])

    def test_sweep_matches_direct_counts(self):
        sweep = sweep_thresholds(self.labels, self.scores)

        for index, threshold in enumerate(sweep["threshold"]):
            direct = metrics_at_threshold(
                self.labels, self.scores, threshold
            )

            for key in ("tp", "fp", "fn", "tn"):
                self.assertEqual(direct[key], sweep[key][index])

    def test_recall_threshold_is_highest(self):
        threshold = threshold_for_recall(self.labels, self.scores, 0.95)

        self.assertGreaterEqual(
            metrics_at_threshold(
                self.labels, self.scores, threshold
            )["recall"],
            0.95,
        )
        self.assertLess(
            metrics_at_threshold(
                self.labels, self.scores, np.nextafter(threshold, 1)
            )["recall"],
            0.95,
        )

    def test_invalid_inputs(self):
        for labels, scores in (
            ([1, 0], [0.5]),
            ([1, 1], [0.5, 0.6]),
            ([0, 0], [0.5, 0.6]),
            ([0, 2], [0.5, 0.6]),
            ([0, 1], [0.5, float("nan")]),
            ([0, 1], [0.5, 1.5]),
        ):
            with self.subTest(labels=labels, scores=scores):
                with self.assertRaises(ValueError):
                    validate_scores(labels, scores)

        for target in (0, 1.1):
            with self.assertRaises(ValueError):
                threshold_for_recall(self.labels, self.scores, target)


class TestGroupedComparison(ThresholdTestCase):

    def test_average_precision_matches_reference(self):
        ranking = GroupedRanking(self.labels, self.scores, self.groups)

        for seed in range(5):
            weights = np.bincount(
                np.random.default_rng(seed).integers(0, 12, 12),
                minlength=12,
            )
            index = np.repeat(np.arange(600), weights[self.groups])

            self.assertAlmostEqual(
                ranking.average_precision(weights),
                average_precision_score(
                    self.labels[index], self.scores[index]
                ),
                places=12,
            )

    def test_frame_reduction_matches_threshold(self):
        ranking = GroupedRanking(self.labels, self.scores, self.groups)
        threshold = threshold_for_recall(self.labels, self.scores, 0.95)

        self.assertAlmostEqual(
            ranking.frame_reduction(np.ones(12, dtype=int), 0.95),
            metrics_at_threshold(
                self.labels, self.scores, threshold
            )["frame_reduction"],
        )

    def test_identical_models_have_no_difference(self):
        result = paired_group_bootstrap(
            self.labels, self.scores, self.scores, self.groups,
            resamples=50,
        )

        for name in ("average_precision", "frame_reduction"):
            self.assertEqual(result[name]["difference"], 0)
            self.assertEqual(result[name]["interval_95"], [0, 0])
            self.assertEqual(result[name]["positive_share"], 0)

    def test_better_model_and_repeatability(self):
        better = np.clip(self.scores + 0.3 * self.labels, 0, 1)

        first, second = (
            paired_group_bootstrap(
                self.labels, self.scores, better, self.groups,
                resamples=100,
            )
            for _ in range(2)
        )

        self.assertEqual(first, second)
        self.assertGreater(
            first["average_precision"]["interval_95"][0], 0
        )

    def test_single_replicate_matches_paired_bootstrap(self):
        better = np.clip(self.scores + 0.3 * self.labels, 0, 1)

        paired = paired_group_bootstrap(
            self.labels, self.scores, better, self.groups, resamples=50
        )
        replicate = replicate_group_bootstrap(
            self.labels, [self.scores], [better], self.groups, resamples=50
        )

        for name in ("average_precision", "frame_reduction"):
            self.assertAlmostEqual(
                paired[name]["difference"],
                replicate[name]["mean_difference"],
            )
            np.testing.assert_allclose(
                paired[name]["interval_95"],
                replicate[name]["interval_95"],
            )

    def test_opposite_replicates_cancel(self):
        better = np.clip(self.scores + 0.3 * self.labels, 0, 1)

        result = replicate_group_bootstrap(
            self.labels,
            [self.scores, better],
            [better, self.scores],
            self.groups,
            resamples=20,
        )["average_precision"]

        self.assertAlmostEqual(result["mean_difference"], 0)
        self.assertGreater(result["differences"][0], 0)
        self.assertLess(result["differences"][1], 0)

    def test_incomplete_pairs_are_rejected(self):
        for first, second in (([], []), ([self.scores], [])):
            with self.assertRaises(ValueError):
                replicate_group_bootstrap(
                    self.labels, first, second, self.groups
                )

    def test_operating_point_values_and_intervals(self):
        threshold = threshold_for_recall(self.labels, self.scores, 0.9)
        metrics = metrics_at_threshold(self.labels, self.scores, threshold)

        first, second = (
            operating_point_bootstrap(
                self.labels, self.scores, self.groups, threshold,
                resamples=200,
            )
            for _ in range(2)
        )

        self.assertEqual(first, second)

        for name in ("recall", "frame_reduction", "precision"):
            low, high = first[name]["interval_95"]

            self.assertAlmostEqual(first[name]["value"], metrics[name])
            self.assertLess(low, metrics[name])
            self.assertGreater(high, metrics[name])

        self.assertAlmostEqual(
            first["average_precision"]["value"],
            average_precision_score(self.labels, self.scores),
        )


if __name__ == "__main__":
    unittest.main()
