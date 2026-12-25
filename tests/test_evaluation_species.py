"""Unit tests for species classification metrics."""

import unittest

import numpy as np

from sklearn.metrics import f1_score

from wildsentinel.evaluation.species import (
    class_f1,
    confusion_matrix,
    macro_f1,
    macro_f1_bootstrap,
    paired_macro_f1_bootstrap,
    two_stage_predictions,
)


class SpeciesMetricTests(unittest.TestCase):

    def setUp(self):
        generator = np.random.default_rng(7)
        self.labels = generator.integers(0, 5, 600)
        noise = generator.integers(0, 5, 600)
        self.predictions = np.where(
            generator.random(600) < 0.7, self.labels, noise
        )

    def test_rows_are_true_classes(self):
        matrix = confusion_matrix([0, 1, 1], [0, 0, 1], 2)

        self.assertEqual(matrix.tolist(), [[1, 0], [1, 1]])

    def test_class_f1_matches_scikit_learn(self):
        matrix = confusion_matrix(self.labels, self.predictions, 5)

        np.testing.assert_allclose(
            class_f1(matrix),
            f1_score(self.labels, self.predictions, average=None),
        )

    def test_macro_f1_excludes_the_empty_class(self):
        matrix = confusion_matrix(self.labels, self.predictions, 5)

        self.assertAlmostEqual(
            macro_f1(matrix),
            f1_score(
                self.labels, self.predictions,
                labels=[1, 2, 3, 4], average="macro",
            ),
        )

    def test_empty_frame_mistakes_lower_macro_f1(self):
        clean = confusion_matrix([0, 1, 2], [0, 1, 2], 3)
        mistaken = confusion_matrix([0, 1, 2], [1, 1, 2], 3)

        self.assertLess(macro_f1(mistaken), macro_f1(clean))

    def test_absent_species_is_ignored(self):
        matrix = confusion_matrix([0, 1, 1], [0, 1, 1], 3)

        self.assertTrue(np.isnan(class_f1(matrix)[2]))
        self.assertEqual(macro_f1(matrix), 1.0)

    def test_label_out_of_range(self):
        with self.assertRaises(ValueError):
            confusion_matrix([0, 3], [0, 1], 3)

    def test_rejected_frames_are_empty(self):
        result = two_stage_predictions(
            [3, 2, 1], [0.1, 0.02, 0.01], 0.02
        )

        self.assertEqual(result.tolist(), [3, 2, 0])


class PairedBootstrapTests(unittest.TestCase):

    def setUp(self):
        generator = np.random.default_rng(3)
        self.labels = generator.integers(0, 4, 800)
        self.groups = generator.integers(0, 10, 800).astype(str)

        def noisy(accuracy):
            return np.where(
                generator.random(800) < accuracy,
                self.labels,
                generator.integers(0, 4, 800),
            )

        self.baseline = [noisy(0.5) for _ in range(3)]
        self.candidate = [noisy(0.9) for _ in range(3)]

    def run_bootstrap(self, first, second):
        return paired_macro_f1_bootstrap(
            self.labels, first, second, self.groups, 4,
            resamples=500, seed=42,
        )

    def test_identical_predictions_have_no_difference(self):
        result = self.run_bootstrap(self.baseline, self.baseline)

        self.assertEqual(result["difference"], 0.0)
        self.assertEqual(result["interval_95"], [0.0, 0.0])

    def test_clear_improvement_excludes_zero(self):
        result = self.run_bootstrap(self.baseline, self.candidate)

        self.assertGreater(result["interval_95"][0], 0)
        self.assertEqual(result["groups"], 10)

    def test_values_are_means_over_seeds(self):
        result = self.run_bootstrap(self.baseline, self.candidate)
        expected = np.mean([
            macro_f1(confusion_matrix(self.labels, item, 4))
            for item in self.baseline
        ])

        self.assertAlmostEqual(result["baseline"], expected)
        self.assertAlmostEqual(
            result["difference"],
            result["candidate"] - result["baseline"],
        )

    def test_single_result_interval_contains_the_value(self):
        result = macro_f1_bootstrap(
            self.labels, self.candidate[0], self.groups, 4,
            resamples=500, seed=42,
        )
        low, high = result["interval_95"]

        self.assertAlmostEqual(result["value"], macro_f1(
            confusion_matrix(self.labels, self.candidate[0], 4)
        ))
        self.assertLess(low, result["value"])
        self.assertGreater(high, result["value"])

    def test_result_is_reproducible(self):
        self.assertEqual(
            self.run_bootstrap(self.baseline, self.candidate),
            self.run_bootstrap(self.baseline, self.candidate),
        )


if __name__ == "__main__":
    unittest.main()
