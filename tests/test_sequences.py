"""Unit tests for camera trap sequence processing."""

import unittest

from wildsentinel.data.sequences import (
    group_images_by_sequence,
    select_representative_frame,
)


class TestSequences(unittest.TestCase):

    def make_image(self, frame, seq="A", corrupt=False):
        return {
            "seq_id": seq,
            "frame_num": frame,
            "file_name": f"{seq}_{frame}.jpg",
            "corrupt": corrupt,
        }

    def test_group_sequences(self):
        images = [
            self.make_image(1, "A"),
            self.make_image(2, "A"),
            self.make_image(1, "B"),
        ]

        result = group_images_by_sequence(images)

        self.assertEqual(len(result), 2)
        self.assertEqual(len(result["A"]), 2)
        self.assertEqual(len(result["B"]), 1)

    def test_skip_corrupt_images(self):
        images = [
            self.make_image(1),
            self.make_image(2, corrupt=True),
        ]

        result = group_images_by_sequence(images)

        self.assertEqual(len(result["A"]), 1)
        self.assertEqual(result["A"][0]["frame_num"], 1)

    def test_middle_frame(self):
        images = [self.make_image(i) for i in [3, 1, 2]]

        result = select_representative_frame(images)

        self.assertEqual(result["frame_num"], 2)

    def test_even_sequence(self):
        images = [self.make_image(i) for i in [4, 2, 1, 3]]

        result = select_representative_frame(images)

        self.assertEqual(result["frame_num"], 3)

    def test_single_frame(self):
        images = [self.make_image(1)]

        self.assertEqual(select_representative_frame(images), images[0])

    def test_empty_sequence(self):
        with self.assertRaises(ValueError):
            select_representative_frame([])
