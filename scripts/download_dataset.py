"""Download the WildSentinel dataset from a CSV manifest."""

import argparse
import csv
from pathlib import Path

from wildsentinel.config import load_config
from wildsentinel.data.downloader import check_disk_space
from wildsentinel.data.parallel import download_batch
from wildsentinel.data.progress import DownloadProgress, format_progress
from wildsentinel.data.reporting import (
    append_download_errors,
    save_download_report,
)


def load_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read and validate dataset manifest records."""

    manifest_path = Path(path)

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    required = {
        "split",
        "sequence_id",
        "location",
        "file_name",
        "label",
    }

    with manifest_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Manifest has no header")

        missing = required - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        records = list(reader)

    if not records:
        raise ValueError("Manifest contains no records")

    filenames = set()
    sequences = set()

    for record in records:
        if any(not (record[key] or "").strip() for key in required):
            raise ValueError("Manifest contains an empty field")

        if record["split"] not in {"train", "val", "test"}:
            raise ValueError("Invalid dataset split")

        filename = record["file_name"]
        sequence_id = record["sequence_id"]

        if filename in filenames:
            raise ValueError(f"Duplicate filename: {filename}")

        if sequence_id in sequences:
            raise ValueError(f"Duplicate sequence: {sequence_id}")

        filenames.add(filename)
        sequences.add(sequence_id)

    return records


def run_download(
    records: list[dict[str, str]],
    config: dict,
) -> DownloadProgress:
    """Execute parallel downloads in bounded batches."""

    batch_size = config["batch_size"]
    interval = config["progress_interval"]

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if interval <= 0:
        raise ValueError("Progress interval must be positive")

    progress = DownloadProgress(total=len(records))

    next_update = interval

    print("\n=== WildSentinel Dataset Downloader ===")
    print(f"Total images: {len(records):,}")
    print(f"Workers: {config['max_workers']}")
    print(f"Batch size: {batch_size}")
    print()

    try:
        for start in range(0, len(records), batch_size):

            check_disk_space(
                config["output_dir"],
                config["min_free_disk_gb"],
            )

            batch = records[start:start + batch_size]

            results = download_batch(batch, config)

            for result in results:
                progress.update(result)

            append_download_errors(
                results,
                config["error_log"],
            )

            if (
                progress.processed >= next_update
                or progress.processed == progress.total
            ):
                print(format_progress(progress), flush=True)

                while next_update <= progress.processed:
                    next_update += interval

                save_download_report(
                    progress,
                    config,
                    config["report_path"],
                )

    except KeyboardInterrupt:
        print("\nDownload interrupted by user.")
        print("Run again to resume.")
        raise

    finally:
        save_download_report(
            progress,
            config,
            config["report_path"],
        )

    return progress


def main() -> int:
    """Run the WildSentinel dataset downloader."""

    parser = argparse.ArgumentParser(
        description="WildSentinel dataset downloader"
    )

    parser.add_argument(
        "--config",
        default="configs/download.json",
        help="Download configuration path",
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--limit",
        type=int,
        help="Download only the first N records",
    )

    mode.add_argument(
        "--all",
        action="store_true",
        help="Download the entire dataset",
    )

    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without downloading",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    records = load_manifest(config["manifest_path"])

    free_space = check_disk_space(
        config["output_dir"],
        config["min_free_disk_gb"],
    )

    print("=== WildSentinel Preflight Check ===")
    print(f"Manifest records: {len(records):,}")
    print(f"Free disk space: {free_space:.2f} GiB")
    print(f"Workers: {config['max_workers']}")
    print(f"Batch size: {config['batch_size']}")

    if args.limit is not None:
        if not 1 <= args.limit <= len(records):
            parser.error("Invalid download limit")

        records = records[:args.limit]

        config["report_path"] = (
            "data/processed/pilot_report.json"
        )

        config["error_log"] = (
            "data/processed/pilot_errors.csv"
        )

    elif not args.all:
        print("Dry run complete. No images downloaded.")
        return 0

    progress = run_download(records, config)

    print("\n=== FINAL REPORT ===")
    print(format_progress(progress))
    print(f"Report: {config['report_path']}")

    if progress.failed:
        print(f"Errors: {config['error_log']}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
