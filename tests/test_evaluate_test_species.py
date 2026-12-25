"""Tests for the summary of the species test evaluation."""

import unittest

import numpy as np

from sklearn.metrics import f1_score, precision_score, recall_score

from scripts.evaluate_test_species import summarize


NAMES = ["empty", "gazellegrants", "gazellethomsons", "zebra"]


class SummarizeTests(unittest.TestCase):

    def setUp(self):
        generator = np.random.default_rng(11)
        self.labels = generator.integers(0, 4, 900)
        self.cameras = np.array(
            [f"C{index}" for index in generator.integers(0, 9, 900)]
        )
        self.predicted = np.where(
            generator.random(900) < 0.8,
            self.labels, generator.integers(0, 4, 900),
        )
        self.scores = np.where(
            generator.random(900) < 0.9, 0.9, 0.1
        )

    def summarize(self, predicted=None, scores=None):
        return summarize(
            self.labels,
            self.predicted if predicted is None else predicted,
            self.scores if scores is None else scores,
            self.cameras, NAMES, threshold=0.5, resamples=200,
        )

    def test_metrics_match_scikit_learn(self):
        result = self.summarize()
        system = np.where(self.scores >= 0.5, self.predicted, 0)

        self.assertAlmostEqual(
            result["two_stage"]["macro_f1"]["value"],
            f1_score(
                self.labels, system, labels=[1, 2, 3], average="macro"
            ),
        )

        for index, name in enumerate(NAMES):
            item = result["by_class"][name]

            self.assertAlmostEqual(item["precision"], precision_score(
                self.labels, system, labels=[index], average="macro"
            ))
            self.assertAlmostEqual(item["recall"], recall_score(
                self.labels, system, labels=[index], average="macro"
            ))

    def test_goal_uses_the_point_estimate(self):
        perfect = self.summarize(self.labels, np.ones(900))
        useless = self.summarize(np.zeros(900, dtype=int))

        self.assertTrue(perfect["goal"]["met"])
        self.assertTrue(perfect["goal"]["interval_above_goal"])
        self.assertFalse(useless["goal"]["met"])
        self.assertEqual(perfect["goal"]["minimum"], 0.60)

    def test_animal_shares(self):
        predicted = self.labels.copy()
        animals = np.flatnonzero(self.labels != 0)
        predicted[animals[:10]] = 0
        scores = np.ones(900)
        scores[animals[10:15]] = 0.0

        result = self.summarize(predicted, scores)["two_stage"]

        self.assertAlmostEqual(
            result["animals_with_correct_species"],
            1 - 15 / len(animals),
        )
        self.assertAlmostEqual(
            result["animals_removed_by_filter"], 5 / len(animals)
        )
        self.assertAlmostEqual(
            result["forwarded_animals_labelled_empty"],
            10 / (len(animals) - 5),
        )

    def test_merged_gazelles_ignore_their_confusion(self):
        predicted = self.labels.copy()
        predicted[self.labels == 1] = 2
        result = self.summarize(predicted, np.ones(900))["two_stage"]

        self.assertLess(result["macro_f1"]["value"], 1)
        self.assertEqual(result["macro_f1_merged_gazelles"], 1.0)


if __name__ == "__main__":
    unittest.main()
