"""Evaluate the frozen empty-frame filter on the test split once.

The protocol is described in docs/experiments.md. The script
refuses to run when the frozen settings, the protocol or this
code differ from the current commit, or when results exist. Run
from the repository root with PYTHONPATH=src:.
"""

import argparse
import csv
import json
import subprocess
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sklearn.metrics import roc_auc_score

from scripts.compare_experiments import RECORD_FIELDS
from wildsentinel.evaluation.thresholds import (
    metrics_at_threshold,
    operating_point_bootstrap,
)
from wildsentinel.inference.empty_filter import EmptyFrameModel
from wildsentinel.training.dataset import CachedImageDataset


FROZEN_PATH = Path("configs/empty_frame_filter.json")
MODEL_PATH = Path("data/exports/EXP-002-seed-43/classifier_480x336.onnx")
CACHE_PATH = Path("data/cache/480x336")
OUTPUT_PATH = Path("data/experiments/test/empty-frame-filter")
ACCESS_LOG = Path("data/experiments/test/access_log.txt")

GOALS = {"recall": 0.95, "frame_reduction": 0.60}


def git(*arguments: str) -> str:
    """Return the output of a Git command."""

    return subprocess.run(
        ["git", *arguments], check=True, capture_output=True, text=True
    ).stdout.strip()


def group_metrics(labels, scores, values, threshold) -> dict:
    """Count missed animals and forwarded frames per category."""

    result = {}

    for value in np.unique(values):
        selected = values == value
        animals = selected & (labels == 1)
        passed = scores >= threshold

        result[str(value)] = {
            "images": int(selected.sum()),
            "animals": int(animals.sum()),
            "missed": int((animals & ~passed).sum()),
            "forwarded": int((selected & passed).sum()),
        }

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-single-use", action="store_true", required=True
    )
    parser.parse_args()

    if OUTPUT_PATH.exists():
        raise SystemExit("The test split has already been evaluated")

    if git("status", "--porcelain"):
        raise SystemExit("Commit all changes before the test evaluation")

    commit = git("rev-parse", "HEAD")
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    threshold = frozen["decision"]["threshold"]

    model = EmptyFrameModel(MODEL_PATH)

    if model.metadata["onnx_sha256"] != frozen["model"]["onnx_sha256"]:
        raise SystemExit("The model differs from the frozen model")

    dataset = CachedImageDataset(
        CACHE_PATH, "test", model.input_shape[1:]
    )

    ACCESS_LOG.parent.mkdir(parents=True, exist_ok=True)

    with ACCESS_LOG.open("a", encoding="utf-8") as stream:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        stream.write(f"{now} | commit {commit} | evaluation started\n")

    scores = np.empty(len(dataset), dtype=np.float64)
    start = time.monotonic()

    for index in range(len(dataset)):
        scores[index] = model.predict(dataset[index][0].numpy())

        if (index + 1) % 2500 == 0 or index + 1 == len(dataset):
            print(f"  {index + 1}/{len(dataset)} | "
                  f"{(index + 1) / (time.monotonic() - start):.0f} img/s",
                  flush=True)

    with dataset.records_path.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))

    # Save the scores first, so a later error never requires a
    # second pass over the test split.
    OUTPUT_PATH.mkdir(parents=True)

    with (OUTPUT_PATH / "test_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([*RECORD_FIELDS, "animal_probability"])
        writer.writerows(
            [*(row[field] for field in RECORD_FIELDS), repr(float(score))]
            for row, score in zip(records, scores)
        )

    labels = np.asarray(dataset.labels)
    cameras = np.array([row["location"] for row in records])
    species = np.array([row["label"] for row in records])

    metrics = metrics_at_threshold(labels, scores, threshold)
    intervals = operating_point_bootstrap(
        labels, scores, cameras, threshold
    )

    summary = {
        "schema_version": 1,
        "split": "test",
        "commit": commit,
        "onnx_sha256": frozen["model"]["onnx_sha256"],
        "threshold": threshold,
        "images": len(labels),
        "cameras": len(np.unique(cameras)),
        "metrics": metrics,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "bootstrap": intervals,
        "goals": {
            name: {
                "minimum": goal,
                "value": metrics[name],
                "met": metrics[name] >= goal,
                "interval_above_goal":
                    intervals[name]["interval_95"][0] >= goal,
            }
            for name, goal in GOALS.items()
        },
        "by_camera": group_metrics(labels, scores, cameras, threshold),
        "by_species": group_metrics(labels, scores, species, threshold),
    }

    (OUTPUT_PATH / "test_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    validation = frozen["validation"]

    print(f"\nTEST | {len(labels)} images | {summary['cameras']} cameras | "
          f"threshold {threshold!r}")
    print(f"\n{'Metric':20}{'Validation':>11}{'Test':>9}   95% interval")

    for name in ("recall", "frame_reduction", "precision",
                 "average_precision"):
        low, high = intervals[name]["interval_95"]
        print(f"{name:20}{validation[name]:>11.4f}"
              f"{intervals[name]['value']:>9.4f}   "
              f"[{low:.4f}, {high:.4f}]")

    print(f"{'roc_auc':20}{validation['roc_auc']:>11.4f}"
          f"{summary['roc_auc']:>9.4f}")
    print(f"\nTP {metrics['tp']} | FN {metrics['fn']} | "
          f"FP {metrics['fp']} | TN {metrics['tn']} | "
          f"forwarded {metrics['forwarded']}")

    for name, goal in summary["goals"].items():
        print(f"GOAL | {name} >= {goal['minimum']:.0%} | "
              f"{goal['value']:.1%} | "
              f"{'MET' if goal['met'] else 'NOT MET'}")

    print("\nMissed animals by species")

    for name, item in summary["by_species"].items():
        if item["animals"]:
            print(f"  {name:16} {item['missed']:>4} of {item['animals']}")

    print("\nMissed animals by camera")

    for name, item in sorted(
        summary["by_camera"].items(), key=lambda pair: -pair[1]["missed"]
    ):
        if item["missed"]:
            print(f"  {name:5} {item['missed']:>4} of {item['animals']}")

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
