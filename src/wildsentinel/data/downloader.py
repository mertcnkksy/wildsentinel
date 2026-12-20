"""Reliable image downloading utilities for WildSentinel."""

from pathlib import Path

from PIL import Image


def verify_image(path: str | Path) -> bool:
    """Check whether a file is a valid, decodable JPEG image."""

    image_path = Path(path)

    if not image_path.is_file():
        return False

    try:
        with Image.open(image_path) as image:
            if image.format != "JPEG":
                return False

            image.load()

        return True

    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def download_once(
    url: str,
    destination: str | Path,
    timeout: int = 30,
) -> Path:
    """Download and validate one JPEG using an atomic replacement."""

    import shutil
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen

    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None

    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=output.parent,
            suffix=".part",
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)

            with urlopen(url, timeout=timeout) as response:
                shutil.copyfileobj(response, temp)

        if not verify_image(temp_path):
            raise ValueError(
                f"Invalid downloaded image: {output.name}"
            )

        temp_path.replace(output)

        return output

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def download_with_retry(
    url: str,
    destination: str | Path,
    timeout: int = 30,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Path:
    """Retry transient download failures with exponential backoff."""

    import time
    from http.client import IncompleteRead
    from urllib.error import HTTPError, URLError

    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")

    if retry_delay < 0:
        raise ValueError("retry_delay cannot be negative")

    if timeout <= 0:
        raise ValueError("timeout must be positive")

    for attempt in range(max_retries + 1):
        try:
            return download_once(url, destination, timeout)

        except HTTPError as error:
            if error.code not in {408, 429, 500, 502, 503, 504}:
                raise

            if attempt == max_retries:
                raise

        except (URLError, TimeoutError, ConnectionError, IncompleteRead):
            if attempt == max_retries:
                raise

        delay = retry_delay * (2 ** attempt)
        time.sleep(delay)

    raise RuntimeError("Unexpected retry state")


def download_or_skip(
    url: str,
    destination: str | Path,
    timeout: int = 30,
    max_retries: int = 3,
    retry_delay: float = 2.0,
    skip_existing: bool = True,
) -> str:
    """Skip valid existing images and download missing or invalid ones."""

    output = Path(destination)

    if skip_existing and verify_image(output):
        return "skipped"

    download_with_retry(
        url=url,
        destination=output,
        timeout=timeout,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )

    return "downloaded"


def check_disk_space(
    directory: str | Path,
    min_free_gb: float = 10.0,
) -> float:
    """Check available disk space before downloading images."""

    import shutil
    import math

    if not math.isfinite(min_free_gb) or min_free_gb < 0:
        raise ValueError("Invalid minimum disk space")

    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(path)

    free_gb = usage.free / (1024 ** 3)

    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient disk space: {free_gb:.2f} GiB available, "
            f"minimum required: {min_free_gb:.2f} GiB"
        )

    return free_gb
