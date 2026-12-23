"""Compare two experiments across paired training seeds.

Run from the repository root with PYTHONPATH=src:. Experiments
must be evaluated with scripts/evaluate_validation.py first.
"""

import argparse
import json

from pathlib import Path

import numpy as np

from scripts.compare_experiments import RECORD_FIELDS, load_evaluation
from wildsentinel.evaluation.thresholds import (
    metrics_at_threshold,
    replicate_group_bootstrap,
    threshold_for_recall,
)


RECALL_TARGETS = (0.90, 0.95, 0.97, 0.98, 0.99)


def load_run(directory: Path) -> dict:
    """Load the seed, identifier and predictions of a run."""

    config = json.loads(
        (directory / "config.json").read_text(encoding="utf-8")
    )
    rows, summary = load_evaluation(directory / "evaluation")

    return {
        "experiment": config["experiment"]["id"],
        "seed": config["experiment"]["seed"],
        "epoch": summary["checkpoint_epoch"],
        "records": [
            tuple(row[field] for field in RECORD_FIELDS) for row in rows
        ],
        "scores": np.array(
            [float(row["animal_probability"]) for row in rows]
        ),
    }


def count_missed(runs, labels, values) -> dict[str, dict]:
    """Average missed animals per category at 95% recall."""

    result = {}

    for value in np.unique(values):
        animals = (values == value) & (labels == 1)

        if not animals.any():
            continue

        result[str(value)] = {
            "animals": int(animals.sum()),
            **{
                name: [
                    int((
                        run["scores"][animals]
                        < threshold_for_recall(labels, run["scores"], 0.95)
                    ).sum())
                    for run in group
                ]
                for name, group in runs.items()
            },
        }

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    arguments = parser.parse_args()

    if arguments.output.exists():
        raise FileExistsError(arguments.output)

    runs = {
        "baseline": [load_run(path) for path in arguments.baseline],
        "candidate": [load_run(path) for path in arguments.candidate],
    }

    seeds = [run["seed"] for run in runs["baseline"]]

    if (
        seeds != [run["seed"] for run in runs["candidate"]]
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Experiments must use the same distinct seeds")

    for group in runs.values():
        if len({run["experiment"] for run in group}) != 1:
            raise ValueError("Runs of different experiments are mixed")

    records = runs["baseline"][0]["records"]

    if any(
        run["records"] != records for group in runs.values() for run in group
    ):
        raise ValueError("Runs use different validation records")

    column = {field: index for index, field in enumerate(RECORD_FIELDS)}
    labels = np.array([int(row[column["binary_label"]]) for row in records])
    cameras = np.array([row[column["location"]] for row in records])
    species = np.array([row[column["label"]] for row in records])

    comparison = replicate_group_bootstrap(
        labels,
        [run["scores"] for run in runs["baseline"]],
        [run["scores"] for run in runs["candidate"]],
        cameras,
        resamples=arguments.resamples,
    )

    precision = comparison["average_precision"]

    result = {
        "schema_version": 1,
        "split": "val",
        "images": len(labels),
        "seeds": seeds,
        "baseline": runs["baseline"][0]["experiment"],
        "candidate": runs["candidate"][0]["experiment"],
        "bootstrap": comparison,
        "criteria": {
            "positive_for_every_seed": min(precision["differences"]) > 0,
            "interval_above_zero": precision["interval_95"][0] > 0,
        },
        "recall_targets": {
            str(target): {
                name: [
                    {
                        key: metrics[key]
                        for key in ("threshold", "fn", "fp",
                                    "frame_reduction")
                    }
                    for metrics in (
                        metrics_at_threshold(
                            labels,
                            run["scores"],
                            threshold_for_recall(
                                labels, run["scores"], target
                            ),
                        )
                        for run in group
                    )
                ]
                for name, group in runs.items()
            }
            for target in RECALL_TARGETS
        },
        "missed_by_camera": count_missed(runs, labels, cameras),
        "missed_by_species": count_missed(runs, labels, species),
    }

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    print(f"{result['baseline']} -> {result['candidate']} | seeds {seeds} | "
          f"{comparison['groups']} cameras")

    for name in ("average_precision", "frame_reduction"):
        item = comparison[name]
        print(f"\n{name}")

        for seed, old, new, difference in zip(
            seeds, item["baseline"], item["candidate"], item["differences"]
        ):
            print(f"  seed {seed} | {old:.4f} -> {new:.4f} | "
                  f"{difference:+.4f}")

        low, high = item["interval_95"]
        print(f"  mean    | {item['baseline_mean']:.4f} -> "
              f"{item['candidate_mean']:.4f} | "
              f"{item['mean_difference']:+.4f} | "
              f"95% CI [{low:+.4f}, {high:+.4f}]")

    print("\nMean over seeds")
    print("Recall   False alarms         Frame reduction")

    for target, item in result["recall_targets"].items():
        old, new = (
            {
                key: np.mean([run[key] for run in item[name]])
                for key in ("fp", "frame_reduction")
            }
            for name in ("baseline", "candidate")
        )
        print(f"{float(target):>5.0%} {old['fp']:>8.0f} -> {new['fp']:<8.0f}"
              f"{old['frame_reduction']:>8.1%} -> "
              f"{new['frame_reduction']:.1%}")

    for title, key in (("species", "missed_by_species"),
                       ("camera", "missed_by_camera")):
        print(f"\nMissed animals at 95% recall by {title}, mean over seeds")

        for name, item in sorted(
            result[key].items(),
            key=lambda pair: -np.mean(pair[1]["baseline"]),
        ):
            old = np.mean(item["baseline"])
            new = np.mean(item["candidate"])

            if max(old, new) >= 2:
                print(f"  {name:16} {old:>5.1f} -> {new:<5.1f} "
                      f"of {item['animals']}")

    print("\nCRITERIA:", result["criteria"])
    print(f"Saved: {arguments.output}")


if __name__ == "__main__":
    main()
