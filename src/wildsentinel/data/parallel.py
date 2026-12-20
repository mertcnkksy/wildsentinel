"""Parallel image downloading utilities."""

from pathlib import Path
from urllib.parse import quote

from wildsentinel.data.downloader import (
    check_disk_space,
    download_or_skip,
)


def download_record(record: dict, config: dict) -> dict:
    """Download a single image from a manifest record."""

    filename = record["file_name"]

    root = Path(config["output_dir"]).resolve()
    destination = (root / filename).resolve()

    if not destination.is_relative_to(root):
        raise ValueError(f"Invalid image path: {filename}")

    url = config["base_url"].rstrip("/") + "/" + quote(filename)

    check_disk_space(
        root,
        config["min_free_disk_gb"],
    )

    status = download_or_skip(
        url=url,
        destination=destination,
        timeout=config["timeout_seconds"],
        max_retries=config["max_retries"],
        retry_delay=config["retry_delay_seconds"],
        skip_existing=config["skip_existing"],
    )

    return {
        "file_name": filename,
        "status": status,
        "size_bytes": destination.stat().st_size,
    }


def download_batch(
    records: list[dict],
    config: dict,
) -> list[dict]:
    """Download a bounded batch of images concurrently."""

    from concurrent.futures import ThreadPoolExecutor, as_completed
    from http.client import HTTPException
    from urllib.error import URLError

    max_workers = config["max_workers"]

    if max_workers < 1:
        raise ValueError("max_workers must be positive")

    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = {
            executor.submit(download_record, record, config): record
            for record in records
        }

        for future in as_completed(futures):
            record = futures[future]

            try:
                result = future.result()

            except (
                URLError,
                HTTPException,
                TimeoutError,
                ConnectionError,
                ValueError,
            ) as error:

                result = {
                    "file_name": record["file_name"],
                    "status": "failed",
                    "size_bytes": 0,
                    "error": str(error),
                }

            results.append(result)

    return results
