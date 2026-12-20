"""Unit tests for species selection and filtering."""

import unittest

from wildsentinel.data.species import (
    select_top_species,
    filter_selected_species,
)


class TestSpecies(unittest.TestCase):

    def setUp(self):
        self.records = [
            {"label": "empty"},
            {"label": "empty"},
            {"label": "empty"},
            {"label": "empty"},
            {"label": "zebra"},
            {"label": "zebra"},
            {"label": "zebra"},
            {"label": "lion"},
            {"label": "lion"},
            {"label": "elephant"},
        ]

    def test_top_species(self):
        result = select_top_species(self.records, 2)
        self.assertEqual(result, ["zebra", "lion"])

    def test_exclude_empty_from_ranking(self):
        result = select_top_species(self.records, 3)
        self.assertNotIn("empty", result)

    def test_alphabetical_tie_break(self):
        records = [
            {"label": "zebra"},
            {"label": "lion"},
        ]

        self.assertEqual(select_top_species(records, 1), ["lion"])

    def test_invalid_species_count(self):
        with self.assertRaises(ValueError):
            select_top_species(self.records, 0)

    def test_insufficient_species(self):
        with self.assertRaises(ValueError):
            select_top_species(self.records, 10)

    def test_filter_selected_species(self):
        result = filter_selected_species(self.records, ["zebra"])

        self.assertEqual(len(result), 7)
        self.assertEqual(
            {r["label"] for r in result},
            {"zebra", "empty"},
        )

    def test_empty_species_list(self):
        with self.assertRaises(ValueError):
            filter_selected_species(self.records, [])

    def test_duplicate_species(self):
        with self.assertRaises(ValueError):
            filter_selected_species(self.records, ["lion", "lion"])

    def test_reject_empty_as_species(self):
        with self.assertRaises(ValueError):
            filter_selected_species(self.records, ["empty"])
