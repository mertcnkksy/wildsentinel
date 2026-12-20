"""Unit tests for image preprocessing."""

import unittest
from PIL import Image

from wildsentinel.data.preprocessing import remove_info_strip


class TestPreprocessing(unittest.TestCase):

    def test_standard_resolution(self):
        image = Image.new("RGB", (2048, 1536))

        result = remove_info_strip(image)

        self.assertEqual(result.size, (2048, 1436))

    def test_alternative_resolution(self):
        image = Image.new("RGB", (2592, 1944))

        result = remove_info_strip(image)

        self.assertEqual(result.size, (2592, 1844))

    def test_unsupported_resolution(self):
        image = Image.new("RGB", (1920, 1080))

        with self.assertRaises(ValueError):
            remove_info_strip(image)

    def test_original_unchanged(self):
        image = Image.new("RGB", (2048, 1536), "red")
        original = image.copy()

        remove_info_strip(image)

        self.assertEqual(image.size, original.size)
        self.assertEqual(image.tobytes(), original.tobytes())

    def test_strip_removed(self):
        image = Image.new("RGB", (2048, 1536), "black")

        image.paste("white", (0, 1436, 2048, 1536))

        result = remove_info_strip(image)

        self.assertIsNone(result.getbbox())

    def test_last_content_row_preserved(self):
        image = Image.new("RGB", (2048, 1536), "black")

        image.putpixel((500, 1435), (255, 0, 0))

        result = remove_info_strip(image)

        self.assertEqual(
            result.getpixel((500, 1435)),
            (255, 0, 0),
        )

    def test_grayscale_image(self):
        image = Image.new("L", (2048, 1536))

        result = remove_info_strip(image)

        self.assertEqual(result.mode, "L")
        self.assertEqual(result.size, (2048, 1436))
