"""Perceptual image hashing and similarity analysis."""

from pathlib import Path

from PIL import Image

from wildsentinel.data.preprocessing import remove_info_strip


HASH_SIZE = 8
HASH_BITS = HASH_SIZE * HASH_SIZE


def compute_dhash(image: Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash."""

    grayscale = image.convert("L")

    resized = grayscale.resize(
        (HASH_SIZE + 1, HASH_SIZE),
        Image.Resampling.LANCZOS,
    )

    result = 0

    for y in range(HASH_SIZE):
        for x in range(HASH_SIZE):
            left = resized.getpixel((x, y))
            right = resized.getpixel((x + 1, y))

            result = (result << 1) | int(left > right)

    return result


def compute_file_dhash(path: str | Path) -> int:
    """Compute a perceptual hash after camera strip removal."""

    with Image.open(path) as image:
        cropped = remove_info_strip(image)
        return compute_dhash(cropped)


def hamming_distance(first: int, second: int) -> int:
    """Return the number of differing bits between two hashes."""

    for value in (first, second):
        if type(value) is not int:
            raise TypeError("Hash must be an integer")

        if not 0 <= value < (1 << HASH_BITS):
            raise ValueError("Hash must be a 64-bit unsigned integer")

    return (first ^ second).bit_count()


def hash_to_hex(value: int) -> str:
    """Convert a 64-bit hash to a fixed-width hexadecimal string."""

    if type(value) is not int:
        raise TypeError("Hash must be an integer")

    if not 0 <= value < (1 << HASH_BITS):
        raise ValueError("Hash must be a 64-bit unsigned integer")

    return f"{value:016x}"
