"""Build and verify WildSentinel image caches."""

import argparse
import csv
import json
import os
import shutil
import sys
import time

from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from wildsentinel.data.image_cache import (
    load_cache_config,
    generate_cache_split,
    compute_file_sha256,
    estimate_cache_bytes,
    build_cache_fingerprint,
    read_cache_checkpoint,
    open_cache_array,
)

from wildsentinel.data.cache_publish import (
    publish_cache_split,
    sync_directory,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="WildSentinel image cache builder"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/image_cache.json"),
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="all",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check configuration without generating images",
    )

    parser.add_argument(
        "--workers",
        type=int,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
    )

    parser.add_argument(
        "--verify-samples",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="Compare every generated image with its source",
    )

    return parser.parse_args()


def load_records(path):
    groups = {
        "train": [],
        "val": [],
        "test": [],
    }

    filenames = set()
    sequences = set()
    cameras = {}

    required = {
        "split",
        "sequence_id",
        "location",
        "file_name",
        "label",
    }

    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Invalid manifest columns")

        for row in reader:
            split = row["split"]

            if split not in groups:
                raise ValueError(f"Invalid split: {split}")

            if any(not row.get(key) for key in required):
                raise ValueError("Missing manifest field")

            filename = row["file_name"]
            sequence = row["sequence_id"]
            location = row["location"]

            relative = Path(filename)

            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid image path: {filename}")

            if filename in filenames:
                raise ValueError(f"Duplicate image: {filename}")

            if sequence in sequences:
                raise ValueError(f"Duplicate sequence: {sequence}")

            if location in cameras and cameras[location] != split:
                raise ValueError(f"Camera leakage: {location}")

            cameras[location] = split
            filenames.add(filename)
            sequences.add(sequence)

            groups[split].append(row)

    return groups


def validate_published(
    directory,
    records,
    config,
    manifest_hash,
    split,
):
    metadata_path = directory / "metadata.json"
    images_path = directory / "images.npy"
    records_path = directory / "records.csv"

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    fingerprint = build_cache_fingerprint(
        records,
        config,
        manifest_hash,
    )

    if metadata.get("fingerprint") != fingerprint:
        raise ValueError(f"{split}: fingerprint mismatch")

    if metadata.get("manifest_sha256") != manifest_hash:
        raise ValueError(f"{split}: manifest mismatch")

    if metadata.get("split") != split:
        raise ValueError(f"{split}: split mismatch")

    if metadata.get("total") != len(records):
        raise ValueError(f"{split}: count mismatch")

    if metadata.get("verified") is not True:
        raise ValueError(f"{split}: unverified cache")

    array = open_cache_array(
        images_path,
        len(records),
        config,
    )

    del array

    if compute_file_sha256(images_path) != metadata["cache_sha256"]:
        raise ValueError(f"{split}: image checksum mismatch")

    if compute_file_sha256(records_path) != metadata["records_sha256"]:
        raise ValueError(f"{split}: records checksum mismatch")

    return metadata


def save_report(path, report):
    temporary = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, path)
        sync_directory(path.parent)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    args = parse_args()

    config = load_cache_config(args.config)

    if args.workers is not None:
        if args.workers <= 0:
            raise ValueError("Workers must be positive")

        config["generation"]["max_workers"] = args.workers

    if args.batch_size is not None:
        if args.batch_size <= 0:
            raise ValueError("Batch size must be positive")

        config["generation"]["batch_size"] = args.batch_size

    if args.verify_samples <= 0:
        raise ValueError("Verification count must be positive")

    manifest = Path(config["manifest_path"])
    output = Path(config["output_dir"])
    image_dir = Path(config["image_dir"])

    manifest_hash = compute_file_sha256(manifest)
    groups = load_records(manifest)

    if compute_file_sha256(manifest) != manifest_hash:
        raise ValueError("Manifest changed while reading")

    splits = (
        config["splits"]
        if args.split == "all"
        else [args.split]
    )

    print("=== WILDSENTINEL IMAGE CACHE ===")
    print("Manifest:", manifest)
    print("Manifest SHA-256:", manifest_hash)
    print("Output:", output)
    print("Workers:", config["generation"]["max_workers"])
    print("Batch size:", config["generation"]["batch_size"])
    print("Resolution:",
          config["preprocessing"]["width"],
          "x",
          config["preprocessing"]["height"])
    print("Dry run:", args.dry_run)

    print("\n=== DATASET PREFLIGHT ===")

    required = 0
    total = 0
    pending = 0
    cached = 0
    existing = {}

    for split in splits:
        records = groups[split]
        count = len(records)

        if not count:
            raise ValueError(f"Empty split: {split}")

        total += count

        size = estimate_cache_bytes(count, config)

        final = output / split
        working = output / ".working" / split
        checkpoint = working / "progress.json"
        partial = working / "images.partial.npy"

        completed = 0
        status = "NEW"

        if final.exists():
            existing[split] = validate_published(
                final,
                records,
                config,
                manifest_hash,
                split,
            )

            completed = count
            status = "VERIFIED"

        elif checkpoint.exists():
            fingerprint = build_cache_fingerprint(
                records,
                config,
                manifest_hash,
            )

            completed = read_cache_checkpoint(
                checkpoint,
                split,
                count,
                fingerprint,
            )

            if partial.exists():
                array = open_cache_array(
                    partial, count, config
                )
                del array

            elif completed:
                raise FileNotFoundError(
                    f"{split}: missing partial cache"
                )

            status = "RESUME"

        elif partial.exists():
            raise RuntimeError(
                f"{split}: partial cache without checkpoint"
            )

        if split not in existing:
            for row in records:
                path = image_dir / row["file_name"]

                if not path.is_file():
                    raise FileNotFoundError(path)

            required += estimate_cache_bytes(
                count - completed,
                config,
            )

        cached += completed
        pending += count - completed

        print(
            f"{split:6} | "
            f"{count:>7,} images | "
            f"{size / 1024**3:>7.3f} GiB | "
            f"Cached: {completed:>7,} | "
            f"{status}",
            flush=True,
        )

    disk_path = output

    while not disk_path.exists():
        disk_path = disk_path.parent

    free = shutil.disk_usage(disk_path).free

    reserve = (
        config["storage"]["min_free_disk_gib"]
        * 1024**3
    )

    print("\n=== STORAGE CONTROL ===")
    print(f"Total images: {total:,}")
    print(f"Cached images: {cached:,}")
    print(f"Pending images: {pending:,}")
    print(f"Required payload: {required / 1024**3:.3f} GiB")
    print(f"Free space: {free / 1024**3:.3f} GiB")
    print(f"Reserve: {reserve / 1024**3:.3f} GiB")
    print(f"Estimated remaining: {(free-required)/1024**3:.3f} GiB")

    overhead = 64 * 1024**2

    if free < required + reserve + overhead:
        raise OSError("Insufficient disk space")

    print("\nPREFLIGHT PASSED")

    if args.dry_run:
        print("Dry run complete. No cache generated.")
        return 0

    output.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()

    results = {}

    for split in splits:
        records = groups[split]
        working = output / ".working" / split

        if split in existing:
            print(f"\n{split}: verified cache reused")

            results[split] = {
                "status": "reused",
                "metadata": existing[split],
            }
            continue

        generation = generate_cache_split(
            records,
            split,
            config,
            manifest_hash,
            working,
        )

        sample_size = (
            len(records)
            if args.verify_all
            else args.verify_samples
        )

        metadata = publish_cache_split(
            records,
            split,
            config,
            manifest_hash,
            working,
            output,
            sample_size=sample_size,
        )

        results[split] = {
            "status": "generated",
            "generation": generation,
            "metadata": metadata,
        }

        print(f"\n{split}: PUBLICATION COMPLETE")

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_hash,
        "total_images": total,
        "elapsed_seconds": round(
            time.perf_counter() - start, 4
        ),
        "splits": results,
        "successful": True,
    }

    report_path = output / "cache_report.json"

    save_report(report_path, report)

    print("\n=== FINAL CACHE REPORT ===")
    print(f"Total images: {total:,}")
    print(f"Elapsed: {report['elapsed_seconds']:.2f} seconds")
    print("Report:", report_path)
    print("\nIMAGE CACHE BUILD COMPLETED")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Run again to resume.")
        raise SystemExit(130)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
