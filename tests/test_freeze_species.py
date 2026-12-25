"""Tests for the selection of the species classifier."""

import copy
import unittest

from scripts.freeze_species_classifier import select_run


COMPARISON = {
    "selected": "EXP-005",
    "seeds": [42, 43, 44],
    "system_macro_f1": {
        "EXP-003": [0.60, 0.61, 0.63],
        "EXP-005": [0.64, 0.66, 0.65],
    },
}


def latency(filter_p95, small_p95, large_p95):
    """Return the relevant part of a benchmark summary."""

    def item(model, pipeline, inference):
        return {
            "model": model,
            "threads": 4,
            "pipeline": {"p95_ms": pipeline},
            "inference": {"p95_ms": inference},
        }

    return {
        "device": "Raspberry Pi 5 Model B Rev 1.1",
        "results": [
            item("empty_filter", filter_p95, 16.0),
            item("species_small_480x336", 90.0, small_p95),
            item("species_large_480x336", 130.0, large_p95),
        ],
    }


class SelectRunTests(unittest.TestCase):

    def test_both_conditions_select_the_large_network(self):
        result = select_run(COMPARISON, latency(83.0, 16.0, 50.0))

        self.assertEqual(result["experiment"], "EXP-005")
        self.assertEqual(result["seed"], 43)
        self.assertAlmostEqual(result["latency_p95_ms"], 133.0)

    def test_budget_is_inclusive(self):
        result = select_run(COMPARISON, latency(100.0, 16.0, 100.0))

        self.assertEqual(result["experiment"], "EXP-005")

    def test_slow_network_keeps_the_baseline(self):
        result = select_run(COMPARISON, latency(83.0, 16.0, 118.0))

        self.assertEqual(result["experiment"], "EXP-003")
        self.assertEqual(result["seed"], 44)
        self.assertAlmostEqual(result["latency_p95_ms"], 99.0)

    def test_missing_gain_keeps_the_baseline(self):
        comparison = copy.deepcopy(COMPARISON)
        comparison["selected"] = "EXP-003"

        result = select_run(comparison, latency(83.0, 16.0, 50.0))

        self.assertEqual(result["experiment"], "EXP-003")

    def test_other_device_is_rejected(self):
        summary = latency(83.0, 16.0, 50.0)
        summary["device"] = "Raspberry Pi 4 Model B"

        with self.assertRaisesRegex(ValueError, "Raspberry Pi 5"):
            select_run(COMPARISON, summary)

    def test_other_thread_count_is_rejected(self):
        summary = latency(83.0, 16.0, 50.0)

        for item in summary["results"]:
            item["threads"] = 1

        with self.assertRaisesRegex(ValueError, "four threads"):
            select_run(COMPARISON, summary)


if __name__ == "__main__":
    unittest.main()
