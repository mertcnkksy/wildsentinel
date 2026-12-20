"""Unit tests for label normalization and filtering."""

import unittest

from wildsentinel.data.labels import (
    normalize_label,
    is_excluded,
    build_sequence_labels,
    filter_sequence_labels,
)


class TestLabels(unittest.TestCase):

    def test_lion_normalization(self):
        for label in ["lionmale", "lionfemale", "lioncub"]:
            self.assertEqual(normalize_label(label), "lion")

    def test_preserve_species(self):
        self.assertEqual(normalize_label("zebra"), "zebra")

    def test_excluded_labels(self):
        for label in [
            "human", "fire", "otherbird",
            "rodents", "reptiles", "insectspider"
        ]:
            self.assertTrue(is_excluded(label))

    def test_keep_empty(self):
        self.assertFalse(is_excluded("empty"))

    def test_merge_sequence_labels(self):
        categories = [
            {"id": 1, "name": "lionmale"},
            {"id": 2, "name": "lionfemale"},
        ]

        annotations = [
            {"seq_id": "A", "category_id": 1},
            {"seq_id": "A", "category_id": 2},
        ]

        result = build_sequence_labels(annotations, categories)

        self.assertEqual(result, {"A": {"lion"}})

    def test_filter_sequences(self):
        labels = {
            "A": {"zebra"},
            "B": {"human"},
            "C": {"zebra", "elephant"},
            "D": {"empty"},
            "E": set(),
            "F": {"human", "zebra"},
        }

        result = filter_sequence_labels(labels)

        self.assertEqual(result, {"A": "zebra", "D": "empty"})
