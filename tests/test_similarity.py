"""Unit tests for perceptual image similarity."""

import unittest

from PIL import Image

from wildsentinel.data.similarity import (
    compute_dhash,
    hamming_distance,
    hash_to_hex,
)


class TestSimilarity(unittest.TestCase):

    def test_uniform_black_image(self):
        image = Image.new("RGB", (100, 100), "black")
        self.assertEqual(compute_dhash(image), 0)

    def test_uniform_white_image(self):
        image = Image.new("RGB", (100, 100), "white")
        self.assertEqual(compute_dhash(image), 0)

    def test_reproducibility(self):
        image = Image.new("RGB", (128, 128), "gray")
        self.assertEqual(
            compute_dhash(image),
            compute_dhash(image),
        )

    def test_descending_gradient(self):
        image = Image.new("L", (9, 8))

        for y in range(8):
            for x in range(9):
                image.putpixel((x, y), 255 - x * 25)

        self.assertEqual(compute_dhash(image), (1 << 64) - 1)

    def test_ascending_gradient(self):
        image = Image.new("L", (9, 8))

        for y in range(8):
            for x in range(9):
                image.putpixel((x, y), x * 25)

        self.assertEqual(compute_dhash(image), 0)

    def test_identical_hashes(self):
        self.assertEqual(hamming_distance(12345, 12345), 0)

    def test_single_bit_difference(self):
        self.assertEqual(hamming_distance(0, 1), 1)

    def test_maximum_distance(self):
        self.assertEqual(
            hamming_distance(0, (1 << 64) - 1),
            64,
        )

    def test_distance_symmetry(self):
        self.assertEqual(
            hamming_distance(123, 456),
            hamming_distance(456, 123),
        )

    def test_invalid_hash_range(self):
        for value in (-1, 1 << 64):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    hamming_distance(value, 0)

    def test_invalid_hash_type(self):
        for value in ("123", 1.5, None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    hamming_distance(value, 0)

    def test_hexadecimal_format(self):
        self.assertEqual(hash_to_hex(0), "0000000000000000")
        self.assertEqual(hash_to_hex(255), "00000000000000ff")
        self.assertEqual(
            hash_to_hex((1 << 64) - 1),
            "ffffffffffffffff",
        )


if __name__ == "__main__":
    unittest.main()
