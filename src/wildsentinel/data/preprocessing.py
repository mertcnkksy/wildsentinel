"""Image preprocessing utilities for Snapshot Serengeti."""

from PIL import Image


INFO_STRIP_HEIGHT = 100

SUPPORTED_RESOLUTIONS = {
    (2048, 1536),
    (2592, 1944),
}


def remove_info_strip(image: Image.Image) -> Image.Image:
    """Remove the bottom information strip from dataset images."""

    width, height = image.size

    if image.size not in SUPPORTED_RESOLUTIONS:
        raise ValueError(
            f"Unsupported image resolution: {image.size}"
        )

    return image.crop((
        0,
        0,
        width,
        height - INFO_STRIP_HEIGHT,
    ))
