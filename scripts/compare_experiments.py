"""Compare two classifiers on identical validation images.

Run from the repository root with PYTHONPATH=src.
"""

import argparse
import csv
import json

from pathlib import Path

import numpy as np

from wildsentinel.evaluation.thresholds import paired_group_bootstrap


RECORD_FIELDS = (
    "index", "file_name", "sequence_id", "location",
    "label", "binary_label",
)


def load_evaluation(directory: Path) -> tuple[list[dict], dict]:
    """Load predictions and the threshold summary."""

    with (directory / "validation_predictions.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))

    summary = json.loads(
        (directory / "threshold_summary.json").read_text(encoding="utf-8")
    )

    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    arguments = parser.parse_args()

    if arguments.output.exists():
        raise FileExistsError(arguments.output)

    first, first_summary = load_evaluation(arguments.baseline)
    second, second_summary = load_evaluation(arguments.candidate)

    if len(first) != len(second) or any(
        left[field] != right[field]
        for left, right in zip(first, second)
        for field in RECORD_FIELDS
    ):
        raise ValueError("Experiments use different validation records")

    labels = np.array([int(row["binary_label"]) for row in first])
    cameras = np.array([row["location"] for row in first])
    scores = [
        np.array([float(row["animal_probability"]) for row in rows])
        for rows in (first, second)
    ]

    result = {
        "schema_version": 1,
        "split": "val",
        "images": len(labels),
        "baseline": first_summary["experiment"],
        "candidate": second_summary["experiment"],
        "bootstrap": paired_group_bootstrap(
            labels, *scores, cameras, resamples=arguments.resamples
        ),
        "recall_targets": {
            target: {
                name: {
                    key: summary["recall_targets"][target][key]
                    for key in (
                        "threshold", "recall", "fn", "fp",
                        "frame_reduction",
                    )
                }
                for name, summary in (
                    ("baseline", first_summary),
                    ("candidate", second_summary),
                )
            }
            for target in first_summary["recall_targets"]
        },
    }

    cutoffs = [
        summary["recall_targets"]["0.95"]["threshold"]
        for summary in (first_summary, second_summary)
    ]

    result["cameras_at_95_recall"] = {}

    for camera in np.unique(cameras):
        animals = (cameras == camera) & (labels == 1)

        result["cameras_at_95_recall"][str(camera)] = {
            "animals": int(animals.sum()),
            "baseline_missed": int((scores[0][animals] < cutoffs[0]).sum()),
            "candidate_missed": int((scores[1][animals] < cutoffs[1]).sum()),
        }

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    print(f"{result['baseline']} -> {result['candidate']} | "
          f"{result['bootstrap']['groups']} cameras | "
          f"{arguments.resamples} resamples")

    for name in ("average_precision", "frame_reduction"):
        item = result["bootstrap"][name]
        low, high = item["interval_95"]
        print(
            f"{name:18} | {item['baseline']:.4f} -> "
            f"{item['candidate']:.4f} | difference "
            f"{item['difference']:+.4f} | 95% CI "
            f"[{low:+.4f}, {high:+.4f}] | positive "
            f"{item['positive_share']:.1%}"
        )

    print("\nRecall   Missed          False alarms      Frame reduction")

    for target, item in result["recall_targets"].items():
        old, new = item["baseline"], item["candidate"]
        print(
            f"{float(target):>5.0%} {old['fn']:>6} -> {new['fn']:<6}"
            f"{old['fp']:>8} -> {new['fp']:<8}"
            f"{old['frame_reduction']:>7.1%} -> "
            f"{new['frame_reduction']:.1%}"
        )

    print("\nMissed animals per camera at 95% recall")

    for camera, item in sorted(
        result["cameras_at_95_recall"].items(),
        key=lambda pair: -pair[1]["baseline_missed"],
    ):
        if item["baseline_missed"] or item["candidate_missed"]:
            print(
                f"{camera:5} {item['baseline_missed']:>4} -> "
                f"{item['candidate_missed']:<4} of {item['animals']}"
            )

    print(f"\nSaved: {arguments.output}")


if __name__ == "__main__":
    main()
