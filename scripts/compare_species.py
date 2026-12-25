"""Compare a species experiment with EXP-003 on validation data.

The decision rule was fixed before the training runs: the candidate is
selected only if the 95% camera-level interval of its macro F1 gain lies
above zero. Otherwise the simpler EXP-003 is kept. EXP-005 must also meet
the latency budget on the Raspberry Pi 5, which is measured separately.

Frames that the frozen empty-frame filter rejects count as empty, so the
result describes the complete two-stage system. The test split is never
read. Run from the repository root with PYTHONPATH=src:.
"""

import argparse
import copy
import csv
import json

from pathlib import Path

import numpy as np

from wildsentinel.evaluation.species import (
    class_f1,
    confusion_matrix,
    macro_f1,
    paired_macro_f1_bootstrap,
    two_stage_predictions,
)


BASELINE = "EXP-003"
PLANNED_CHANGES = {
    "EXP-004": ("loss", "class_weights"),
    "EXP-005": ("model", "architecture"),
}
SEEDS = (42, 43, 44)
GAZELLES = ("gazellegrants", "gazellethomsons")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_run(directory):
    """Load the saved validation predictions of one finished run."""

    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())

    if not summary["finished"]:
        raise ValueError(f"{directory} is not finished")

    return {
        "config": json.loads((directory / "config.json").read_text()),
        "summary": summary,
        "rows": read_csv(directory / "val_predictions.csv"),
    }


def load_filter_scores(path):
    """Return the filter score of each validation file."""

    rows = read_csv(path)
    scores = {
        row["file_name"]: float(row["animal_probability"]) for row in rows
    }

    if len(scores) != len(rows):
        raise ValueError("Duplicate file in filter predictions")

    return scores


def shared_settings(config, planned):
    """Remove the settings that are planned to differ."""

    config = copy.deepcopy(config)

    for key in ("id", "name", "seed"):
        del config["experiment"][key]

    section, key = planned
    del config[section][key]

    return config


def check_runs(runs, candidate):
    """Require equal data, settings and seeds for both experiments."""

    planned = PLANNED_CHANGES[candidate]
    everything = [run for group in runs.values() for run in group]
    reference = everything[0]

    def frames(run):
        return [
            (row["file_name"], row["location"], row["label"])
            for row in run["rows"]
        ]

    for run in everything:
        if shared_settings(run["config"], planned) != shared_settings(
            reference["config"], planned
        ):
            raise ValueError("Runs differ in unplanned settings")

        if frames(run) != frames(reference):
            raise ValueError("Runs differ in their validation frames")

    seeds = [
        [run["config"]["experiment"]["seed"] for run in runs[name]]
        for name in (BASELINE, candidate)
    ]

    if seeds[0] != seeds[1]:
        raise ValueError("Runs differ in their seeds")


def compare(runs, filter_scores, threshold, resamples=10_000):
    """Apply the decision rule and describe both experiments."""

    candidate = next(name for name in runs if name != BASELINE)
    check_runs(runs, candidate)

    rows = runs[BASELINE][0]["rows"]
    names = runs[BASELINE][0]["config"]["dataset"]["class_names"]
    position = {name: index for index, name in enumerate(names)}
    labels = np.array([position[row["label"]] for row in rows])
    cameras = np.array([row["location"] for row in rows])

    if set(filter_scores) != {row["file_name"] for row in rows}:
        raise ValueError("Filter and species predictions cover other files")

    scores = np.array([filter_scores[row["file_name"]] for row in rows])

    classifier = {
        name: [
            np.array([position[row["predicted"]] for row in run["rows"]])
            for run in group
        ]
        for name, group in runs.items()
    }
    system = {
        name: [
            two_stage_predictions(item, scores, threshold) for item in group
        ]
        for name, group in classifier.items()
    }

    def matrices(group):
        return np.stack([
            confusion_matrix(labels, item, len(names)) for item in group
        ])

    # Merge both gazelle species to measure how often they are confused.
    merged = np.arange(len(names))
    merged[position[GAZELLES[1]]] = position[GAZELLES[0]]

    bootstrap = paired_macro_f1_bootstrap(
        labels, system[BASELINE], system[candidate], cameras,
        len(names), resamples=resamples,
    )
    improved = bootstrap["interval_95"][0] > 0

    return {
        "bootstrap": bootstrap,
        "selected": candidate if improved else BASELINE,
        "seeds": [
            run["config"]["experiment"]["seed"] for run in runs[BASELINE]
        ],
        "classifier_macro_f1": {
            name: macro_f1(matrices(group)).tolist()
            for name, group in classifier.items()
        },
        "system_macro_f1": {
            name: macro_f1(matrices(group)).tolist()
            for name, group in system.items()
        },
        "system_macro_f1_merged_gazelles": {
            name: [
                float(macro_f1(confusion_matrix(
                    merged[labels], merged[item], len(names)
                )))
                for item in group
            ]
            for name, group in system.items()
        },
        "best_epochs": {
            name: [run["summary"]["best_epoch"] for run in group]
            for name, group in runs.items()
        },
        "species": {
            name: {
                "frames": int((labels == index).sum()),
                "cameras": len(set(cameras[labels == index])),
                **{
                    experiment: float(
                        class_f1(matrices(group))[:, index].mean()
                    )
                    for experiment, group in system.items()
                },
            }
            for index, name in enumerate(names)
        },
    }


def report(result):
    """Print the comparison in a compact form."""

    def values(items):
        return " ".join(f"{item:.4f}" for item in items)

    candidate = next(
        name for name in result["system_macro_f1"] if name != BASELINE
    )

    print("Seeds:", *result["seeds"])

    for title, key in (
        ("Classifier alone, macro F1", "classifier_macro_f1"),
        ("Two-stage system, macro F1", "system_macro_f1"),
        ("Two-stage system, gazelles merged",
         "system_macro_f1_merged_gazelles"),
    ):
        print(f"\n{title}")

        for name, items in result[key].items():
            print(f"  {name}  {values(items)}  mean {np.mean(items):.4f}")

    print(f"\n{'Two-stage F1':17}{'frames':>8}{'cameras':>9}"
          f"{BASELINE:>10}{candidate:>10}")

    for name, item in result["species"].items():
        print(f"{name:17}{item['frames']:8}{item['cameras']:9}"
              f"{item[BASELINE]:10.3f}{item[candidate]:10.3f}")

    bootstrap = result["bootstrap"]
    low, high = bootstrap["interval_95"]

    print("\nBest epochs:", result["best_epochs"])
    print(f"Macro F1 gain of {candidate}: {bootstrap['difference']:+.4f} "
          f"[{low:+.4f}, {high:+.4f}] | {bootstrap['groups']} cameras")
    print("SELECTED:", result["selected"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", choices=sorted(PLANNED_CHANGES), required=True)
    parser.add_argument(
        "--runs", type=Path, default=Path("data/experiments/species"))
    parser.add_argument(
        "--filter-predictions", type=Path,
        default=Path("data/experiments/seeds/seed-43/EXP-002/"
                     "onnx_evaluation/validation_predictions.csv"))
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    output = arguments.output or Path(
        "data/experiments/comparisons",
        f"{BASELINE}-{arguments.candidate}.json",
    )

    if output.exists():
        raise FileExistsError(output)

    frozen = json.loads(
        Path("configs/empty_frame_filter.json").read_text(encoding="utf-8")
    )
    runs = {
        name: [
            load_run(arguments.runs / f"seed-{seed}" / name)
            for seed in SEEDS
        ]
        for name in (BASELINE, arguments.candidate)
    }
    result = compare(
        runs, load_filter_scores(arguments.filter_predictions),
        frozen["decision"]["threshold"],
    )
    report(result)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved:", output)


if __name__ == "__main__":
    main()
