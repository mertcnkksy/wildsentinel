"""Download error logging and reporting utilities."""

import csv
from datetime import datetime, timezone
from pathlib import Path


def append_download_errors(
    results: list[dict],
    output_path: str | Path,
) -> int:
    """Append failed download records to a CSV error log."""

    errors = [
        result for result in results
        if result["status"] == "failed"
    ]

    if not errors:
        return 0

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["timestamp", "file_name", "error"],
        )

        if write_header:
            writer.writeheader()

        for error in errors:
            writer.writerow({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "file_name": error["file_name"],
                "error": error.get("error", "Unknown error"),
            })

    return len(errors)


def save_download_report(
    progress,
    config: dict,
    output_path: str | Path,
) -> None:
    """Save download statistics as an atomic JSON report."""

    import json
    from tempfile import NamedTemporaryFile

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    elapsed = progress.elapsed

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "max_workers": config["max_workers"],
            "batch_size": config["batch_size"],
            "max_retries": config["max_retries"],
            "timeout_seconds": config["timeout_seconds"],
        },
        "statistics": {
            "total": progress.total,
            "processed": progress.processed,
            "downloaded": progress.downloaded,
            "skipped": progress.skipped,
            "failed": progress.failed,
            "downloaded_bytes": progress.downloaded_bytes,
            "downloaded_gib": round(
                progress.downloaded_bytes / (1024 ** 3), 4
            ),
            "elapsed_seconds": round(elapsed, 3),
            "average_speed_mib_s": round(
                progress.downloaded_bytes / (1024 ** 2) / elapsed, 3
            ) if elapsed > 0 else 0.0,
            "images_per_second": round(
                progress.downloaded / elapsed, 3
            ) if elapsed > 0 else 0.0,
            "progress_percent": round(progress.percentage, 2),
        },
        "completed": progress.processed == progress.total,
        "successful": (
            progress.processed == progress.total
            and progress.failed == 0
        ),
    }

    temp_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            json.dump(report, temp, indent=4)
            temp.write("\n")

        temp_path.replace(path)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
