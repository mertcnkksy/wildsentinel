"""Camera-trap demonstration: photo sources, decisions and reports.

This module needs only NumPy, Pillow and ONNX Runtime. It never changes
or deletes a source photo.
"""

import csv
import html
import json
import subprocess
import time

from collections import Counter
from pathlib import Path

import numpy as np

from PIL import Image

from wildsentinel.data.image_cache import preprocess_image


# The aspect ratio matches the model input, so no borders are added.
CAMERA_SIZE = (2048, 1434)

DISPLAY_NAMES = {
    "empty": "No clear animal",
    "gazellegrants": "Grant's gazelle",
    "gazellethomsons": "Thomson's gazelle",
    "hyenaspotted": "Spotted hyena",
}

FIELDS = (
    "file", "decision", "animal_probability", "label", "probability",
    "preprocess_ms", "inference_ms", "total_ms",
)

PAGE = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>WildSentinel results</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; margin: 2rem auto;
        max-width: 75rem; padding: 0 1rem; color: #1d2a22; }}
ul {{ display: grid; gap: 1rem; padding: 0; list-style: none;
      grid-template-columns: repeat(auto-fill, minmax(15rem, 1fr)); }}
img {{ width: 100%; display: block; }}
.removed img {{ opacity: .45; }}
strong, small {{ display: block; }}
small {{ color: #55635a; overflow-wrap: anywhere; }}
</style>
<h1>WildSentinel results</h1>
<p>{summary}</p>
<ul>
{items}
</ul>
</html>
"""


def find_images(folder: str | Path) -> list[Path]:
    """Return the JPEG files of a folder in name order."""

    paths = sorted(
        path for path in Path(folder).iterdir()
        if path.suffix.lower() in (".jpg", ".jpeg")
    )

    if not paths:
        raise ValueError(f"No JPEG images in {folder}")

    return paths


def capture_photo(path: str | Path) -> Path:
    """Take one photo with the Raspberry Pi camera."""

    width, height = CAMERA_SIZE

    try:
        subprocess.run(
            [
                "rpicam-still", "--nopreview", "--timeout", "1000",
                "--width", str(width), "--height", str(height),
                "--output", str(path),
            ],
            check=True, capture_output=True, text=True, timeout=30,
        )
    except FileNotFoundError as error:
        raise RuntimeError("rpicam-still is not installed") from error
    except subprocess.CalledProcessError as error:
        reason = (error.stderr or "").strip().splitlines()
        raise RuntimeError(
            f"Camera failed: {reason[-1] if reason else 'unknown reason'}"
        ) from error

    return Path(path)


def process_frame(
    system, path: str | Path, config: dict, info_strip: bool = True
) -> dict:
    """Classify one photo and measure the processing time."""

    start = time.perf_counter_ns()
    image = preprocess_image(path, config, info_strip=info_strip)
    middle = time.perf_counter_ns()
    result = system.predict(image)
    end = time.perf_counter_ns()

    preprocess = (middle - start) / 1e6
    inference = (end - middle) / 1e6

    return {
        "path": Path(path),
        "file": Path(path).name,
        "decision": "kept" if result["forwarded"] else "removed",
        "animal_probability": result["animal_probability"],
        "label": result["label"],
        "probability": result["probability"],
        "preprocess_ms": preprocess,
        "inference_ms": inference,
        "total_ms": preprocess + inference,
    }


def display_name(label: str) -> str:
    """Return a readable class name."""

    return DISPLAY_NAMES.get(label, label.capitalize())


def summarize(records: list[dict]) -> dict:
    """Return the decisions, labels and latency of all photos."""

    kept = [record for record in records if record["decision"] == "kept"]

    def latency(items):
        values = [item["total_ms"] for item in items]

        return {
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
        } if values else None

    return {
        "frames": len(records),
        "kept": len(kept),
        "removed": len(records) - len(kept),
        "frame_reduction": 1 - len(kept) / len(records),
        "labels": dict(Counter(
            record["label"] for record in kept
        ).most_common()),
        "total_ms": latency(records),
        "kept_total_ms": latency(kept),
    }


def save_results(
    output: Path, records: list[dict], device: str
) -> dict:
    """Write the CSV file, the summary and the HTML report."""

    summary = {"device": device, **summarize(records)}

    with (output / "results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    thumbnails = output / "thumbnails"
    thumbnails.mkdir()
    items = []

    for index, record in enumerate(records):
        name = f"{index:05}.jpg"

        with Image.open(record["path"]) as image:
            image.draft("RGB", (480, 480))
            image.thumbnail((480, 480))
            image.convert("RGB").save(thumbnails / name, quality=80)

        if record["decision"] == "kept":
            title = (f"{display_name(record['label'])} "
                     f"({record['probability']:.0%})")
        else:
            title = "Removed as empty"

        items.append(
            f'<li class="{record["decision"]}">'
            f'<img src="thumbnails/{name}" alt="" loading="lazy">'
            f"<strong>{html.escape(title)}</strong>"
            f"<small>{html.escape(record['file'])} | animal score "
            f"{record['animal_probability']:.3f} | "
            f"{record['total_ms']:.0f} ms</small></li>"
        )

    (output / "report.html").write_text(
        PAGE.format(
            summary=html.escape(
                f"{summary['frames']} photos on {device}: "
                f"{summary['kept']} kept, {summary['removed']} removed. "
                f"Median time {summary['total_ms']['median']:.0f} ms."
            ),
            items="\n".join(items),
        ),
        encoding="utf-8",
    )

    return summary
