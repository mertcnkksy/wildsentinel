"""Compute and cache perceptual hashes for training images."""

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile
from contextlib import closing
from pathlib import Path

from wildsentinel.data.hash_cache import hash_batch
from wildsentinel.data.hash_database import (
    upsert_hashes,
    open_database,
    count_hashes,
    get_pending_records,
)


def parse_args():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="WildSentinel perceptual hash generator"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/similarity.json"),
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--dry-run",
        action="store_true",
    )

    mode.add_argument(
        "--limit",
        type=int,
    )

    mode.add_argument(
        "--all",
        action="store_true",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    return args


def load_settings(path):
    """Load and validate similarity settings."""

    config = json.loads(path.read_text(encoding="utf-8"))

    if config["split"] != "train":
        raise ValueError("Only training data is supported")

    if config["hash_algorithm"] != "dhash":
        raise ValueError("Unsupported hash algorithm")

    if config["hash_size"] != 8 or config["hash_bits"] != 64:
        raise ValueError("Unsupported hash dimensions")

    if config["remove_info_strip"] is not True:
        raise ValueError("Camera strip removal is required")

    for key in (
        "max_workers",
        "batch_size",
        "progress_interval",
    ):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"Invalid setting: {key}")

    return config


def load_training_records(config):
    """Load training records and verify uniqueness."""

    path = Path(config["manifest_path"])

    with path.open(encoding="utf-8", newline="") as file:
        records = [
            row for row in csv.DictReader(file)
            if row["split"] == config["split"]
        ]

    if not records:
        raise ValueError("No training records found")

    for key in ("file_name", "sequence_id"):
        if len({r[key] for r in records}) != len(records):
            raise ValueError(f"Duplicate {key}")

    return records


def main():
    """Run preflight checks and hash computation."""

    args = parse_args()
    config = load_settings(args.config)

    records = load_training_records(config)

    if args.limit is not None:
        records = records[:args.limit]

    image_dir = Path(config["image_dir"])

    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)

    cache_path = Path(config["cache_path"])

    with closing(open_database(cache_path)) as connection:
        pending = get_pending_records(
            connection,
            records,
            image_dir,
        )

        cached = len(records) - len(pending)

        print("=== WildSentinel Hash Preflight ===")
        print(f"Selected records: {len(records):,}")
        print(f"Database records: {count_hashes(connection):,}")
        print(f"Valid cached records: {cached:,}")
        print(f"Pending records: {len(pending):,}")
        print(f"Workers: {config['max_workers']}")
        print(f"Batch size: {config['batch_size']}")
        print(f"Algorithm: {config['hash_algorithm']}")
        print(f"Database: {cache_path}")

        if args.dry_run:
            print("Dry run complete. No hashes computed.")
            return

        run_computation(
            connection,
            pending,
            records,
            config,
            image_dir,
            pilot=args.limit is not None,
        )




def format_duration(seconds):
    """Format elapsed time as HH:MM:SS."""

    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def file_signature(path):
    """Return the current file size and modification time."""

    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def write_report(path, report):
    """Write a JSON report atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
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


def run_computation(
    connection,
    pending,
    records,
    config,
    image_dir,
    pilot=False,
):
    """Compute missing hashes and persist completed batches."""

    total = len(records)
    skipped = total - len(pending)

    batch_size = config["batch_size"]
    workers = config["max_workers"]
    interval = config["progress_interval"]

    report_path = Path(config["report_path"])
    error_path = Path(config["error_log"])

    if pilot:
        report_path = report_path.with_name("pilot_hash_report.json")
        error_path = error_path.with_name("pilot_hash_errors.csv")

    error_path.parent.mkdir(parents=True, exist_ok=True)

    computed = 0
    failed = 0
    processed = 0
    written = 0
    next_progress = interval

    start = time.perf_counter()

    print("\n=== WildSentinel Hash Generator ===")
    print(f"Total: {total:,}")
    print(f"Cached: {skipped:,}")
    print(f"Pending: {len(pending):,}")
    print(f"Workers: {workers}\n", flush=True)

    with error_path.open(
        "w", encoding="utf-8", newline=""
    ) as error_file:

        writer = csv.writer(error_file)
        writer.writerow(["timestamp", "file_name", "error"])

        for index in range(0, len(pending), batch_size):
            batch = pending[index:index + batch_size]

            signatures = {}

            for record in batch:
                name = record["file_name"]

                try:
                    signatures[name] = file_signature(image_dir / name)
                except OSError:
                    signatures[name] = None

            results = hash_batch(
                batch,
                image_dir,
                max_workers=workers,
            )

            valid = []

            for result in results:
                name = result["file_name"]

                if result["error"] is None:
                    try:
                        current = file_signature(image_dir / name)

                        if current != signatures[name]:
                            result["error"] = "File changed during hashing"

                    except OSError as error:
                        result["error"] = str(error)

                if result["error"] is not None:
                    failed += 1

                    writer.writerow([
                        datetime.now(timezone.utc).isoformat(),
                        name,
                        result["error"],
                    ])
                else:
                    valid.append(result)

            error_file.flush()

            written += upsert_hashes(
                connection,
                valid,
                image_dir,
            )

            computed += len(valid)
            processed += len(batch)

            elapsed = time.perf_counter() - start
            speed = processed / max(elapsed, 1e-9)
            remaining = (len(pending) - processed) / speed
            completed = skipped + processed

            if (
                processed >= next_progress
                or processed == len(pending)
            ):
                print(
                    f"[{completed / total * 100:6.2f}%] "
                    f"{completed:,}/{total:,} | "
                    f"Computed: {computed:,} | "
                    f"Cached: {skipped:,} | "
                    f"Failed: {failed:,} | "
                    f"Speed: {speed:.2f} img/s | "
                    f"Elapsed: {format_duration(elapsed)} | "
                    f"ETA: {format_duration(remaining)}",
                    flush=True,
                )

                while next_progress <= processed:
                    next_progress += interval

    elapsed = time.perf_counter() - start

    remaining_records = get_pending_records(
        connection, records, image_dir
    )

    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "pilot" if pilot else "full",
        "total": total,
        "computed": computed,
        "cached": skipped,
        "failed": failed,
        "written": written,
        "remaining": len(remaining_records),
        "database_records": count_hashes(connection),
        "workers": workers,
        "batch_size": batch_size,
        "elapsed_seconds": round(elapsed, 4),
        "images_per_second": round(
            processed / max(elapsed, 1e-9), 3
        ),
        "integrity": integrity,
        "successful": (
            failed == 0
            and not remaining_records
            and integrity == "ok"
        ),
    }

    write_report(report_path, report)

    print("\n=== FINAL HASH REPORT ===")
    print(json.dumps(report, indent=4))
    print(f"Report: {report_path}")
    print(f"Errors: {error_path}")

    if not report["successful"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
