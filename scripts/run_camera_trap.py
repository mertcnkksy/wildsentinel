"""Run the frozen two-stage system on photos or the live camera.

Folder:  python scripts/run_camera_trap.py --images photos --output out
Camera:  python scripts/run_camera_trap.py --camera --output out

Run with PYTHONPATH=src. Source photos are never changed or deleted. The
models were trained on Snapshot Serengeti photos, so labels of other
scenes are only a demonstration.
"""

import argparse
import json
import platform
import time

from pathlib import Path

from wildsentinel.inference.camera_trap import (
    capture_photo,
    display_name,
    find_images,
    process_frame,
    save_results,
)
from wildsentinel.inference.empty_filter import EmptyFrameModel
from wildsentinel.inference.two_stage import SpeciesModel, TwoStageSystem


def load_system(models: Path, configs: Path, threads: int):
    """Load both models and compare them with the frozen settings."""

    frozen_filter = json.loads(
        (configs / "empty_frame_filter.json").read_text(encoding="utf-8")
    )
    frozen_species = json.loads(
        (configs / "species_classifier.json").read_text(encoding="utf-8")
    )
    empty_filter = EmptyFrameModel(
        models / "empty_filter.onnx", threads=threads
    )
    species = SpeciesModel(
        models / "species_classifier.onnx", threads=threads
    )

    for model, frozen in (
        (empty_filter, frozen_filter), (species, frozen_species)
    ):
        if model.metadata["onnx_sha256"] != frozen["model"]["onnx_sha256"]:
            raise SystemExit("A model differs from the frozen model")

    threshold = frozen_filter["decision"]["threshold"]

    if frozen_species["decision"]["filter_threshold"] != threshold:
        raise SystemExit("The frozen settings use different thresholds")

    return TwoStageSystem(empty_filter, species, threshold)


def device_name() -> str:
    try:
        return Path("/proc/device-tree/model").read_text().strip("\0\n ")
    except OSError:
        return platform.machine()


def report_line(record: dict) -> str:
    """Describe one decision for the terminal."""

    decision = (
        f"KEPT     {display_name(record['label'])} "
        f"({record['probability']:.0%})"
        if record["decision"] == "kept" else "REMOVED"
    )

    return f"{record['total_ms']:6.0f} ms | {record['file']:32} | {decision}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="Folder of JPEG photos")
    source.add_argument(
        "--camera", action="store_true", help="Use the Raspberry Pi camera")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--no-info-strip", action="store_true",
        help="The photos have no information strip at the bottom")
    parser.add_argument(
        "--count", type=int, default=10, help="Number of camera photos")
    parser.add_argument(
        "--interval", type=float, default=5.0,
        help="Seconds between the start of two camera photos")
    arguments = parser.parse_args()

    if arguments.count <= 0 or arguments.interval < 0:
        parser.error("--count must be positive and --interval not negative")

    if arguments.output.exists():
        raise SystemExit(f"Output already exists: {arguments.output}")

    system = load_system(
        arguments.models, arguments.configs, arguments.threads
    )
    _, channels, height, width = system.empty_filter.input_shape
    config = {"preprocessing": {
        "channels": channels, "height": height, "width": width,
    }}
    paths = None if arguments.camera else find_images(arguments.images)
    info_strip = not (arguments.camera or arguments.no_info_strip)
    records, failed = [], []

    arguments.output.mkdir(parents=True)
    device = device_name()
    print(f"WildSentinel | {device} | "
          f"{'camera' if arguments.camera else arguments.images}")

    try:
        for index in range(
            arguments.count if arguments.camera else len(paths)
        ):
            start = time.monotonic()

            if arguments.camera:
                photos = arguments.output / "photos"
                photos.mkdir(exist_ok=True)
                path = capture_photo(photos / f"photo_{index + 1:05}.jpg")
            else:
                path = paths[index]

            try:
                record = process_frame(system, path, config, info_strip)
            except (OSError, ValueError) as error:
                failed.append(path.name)
                print(f"SKIPPED | {path.name} | {error}", flush=True)
                continue

            records.append(record)
            print(report_line(record), flush=True)

            if arguments.camera and index + 1 < arguments.count:
                elapsed = time.monotonic() - start
                time.sleep(max(0.0, arguments.interval - elapsed))
    except KeyboardInterrupt:
        print("\nStopped. Saving the finished photos.")
    except RuntimeError as error:
        print(f"ERROR | {error}")

    if not records:
        # Remove only empty folders, so the command can be repeated.
        for folder in (arguments.output / "photos", arguments.output):
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()

        raise SystemExit("No photo was processed")

    summary = save_results(arguments.output, records, device)

    print(f"\n{summary['frames']} photos | {summary['kept']} kept | "
          f"{summary['removed']} removed "
          f"({summary['frame_reduction']:.0%}) | {len(failed)} skipped")

    for label, count in summary["labels"].items():
        print(f"  {display_name(label):20}{count:5}")

    print(f"Time per photo: median {summary['total_ms']['median']:.0f} ms | "
          f"p95 {summary['total_ms']['p95']:.0f} ms")
    print(f"Report: {arguments.output / 'report.html'}")


if __name__ == "__main__":
    main()
