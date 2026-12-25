"""Evaluate the frozen two-stage system on the test split once.

The protocol is described in section 10 of docs/experiments.md. The
filter scores of the earlier test evaluation are reused, so the filter
is not evaluated again. The script refuses to run when the frozen
settings or the code differ from the current commit, or when results
exist. Run from the repository root with PYTHONPATH=src:.
"""

import argparse
import csv
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.compare_species import GAZELLES, load_filter_scores
from scripts.evaluate_test import (
    ACCESS_LOG,
    CACHE_PATH,
    FROZEN_PATH as FILTER_CONFIG,
    OUTPUT_PATH as FILTER_RESULTS,
    git,
)
from scripts.export_onnx import file_sha256
from wildsentinel.evaluation.species import (
    class_f1,
    confusion_matrix,
    macro_f1,
    macro_f1_bootstrap,
    two_stage_predictions,
)
from wildsentinel.inference.two_stage import SpeciesModel
from wildsentinel.training.dataset import CachedImageDataset


FROZEN_PATH = Path("configs/species_classifier.json")
OUTPUT_PATH = Path("data/experiments/test/species-classifier")
FILTER_PREDICTIONS_SHA256 = (
    "b58a61b918808877a03d0676f49789f070dee0c80f77779ada957379c7e229a1"
)
MACRO_F1_GOAL = 0.60


def summarize(
    labels, predicted, filter_scores, cameras, names, threshold,
    resamples=10_000,
) -> dict:
    """Describe the two-stage system and the classifier alone."""

    count = len(names)
    system = two_stage_predictions(predicted, filter_scores, threshold)
    forwarded = np.asarray(filter_scores) >= threshold
    matrix = confusion_matrix(labels, system, count)
    correct = np.diagonal(matrix)
    support = matrix.sum(axis=1)
    assigned = matrix.sum(axis=0)
    animals = labels != 0

    merged = np.arange(count)
    first, second = (names.index(name) for name in GAZELLES)
    merged[second] = first

    result = macro_f1_bootstrap(
        labels, system, cameras, count, resamples=resamples
    )

    return {
        "images": len(labels),
        "cameras": len(np.unique(cameras)),
        "two_stage": {
            "macro_f1": result,
            "macro_f1_merged_gazelles": float(macro_f1(
                confusion_matrix(merged[labels], merged[system], count)
            )),
            "animals_with_correct_species": float(
                (system == labels)[animals].mean()
            ),
            "animals_removed_by_filter": float(
                (~forwarded)[animals].mean()
            ),
            "forwarded_animals_labelled_empty": float(
                (predicted == 0)[animals & forwarded].mean()
            ),
        },
        "classifier_macro_f1": float(macro_f1(
            confusion_matrix(labels, predicted, count)
        )),
        "goal": {
            "metric": "two_stage.macro_f1",
            "minimum": MACRO_F1_GOAL,
            "value": result["value"],
            "met": result["value"] >= MACRO_F1_GOAL,
            "interval_above_goal":
                result["interval_95"][0] >= MACRO_F1_GOAL,
        },
        "by_class": {
            name: {
                "frames": int(support[index]),
                "cameras": len(set(cameras[labels == index])),
                "precision": (
                    float(correct[index] / assigned[index])
                    if assigned[index] else 0.0
                ),
                "recall": (
                    float(correct[index] / support[index])
                    if support[index] else None
                ),
                "f1": (
                    float(class_f1(matrix)[index])
                    if support[index] else None
                ),
            }
            for index, name in enumerate(names)
        },
        "confusion_matrix": matrix.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-single-use", action="store_true", required=True
    )
    parser.parse_args()

    if OUTPUT_PATH.exists():
        raise SystemExit("The species test evaluation has already run")

    if git("status", "--porcelain"):
        raise SystemExit("Commit all changes before the test evaluation")

    commit = git("rev-parse", "HEAD")
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    frozen_filter = json.loads(FILTER_CONFIG.read_text(encoding="utf-8"))
    settings = frozen["model"]
    threshold = frozen_filter["decision"]["threshold"]

    if (
        frozen["decision"]["filter_threshold"] != threshold
        or frozen["decision"]["filter_onnx_sha256"]
        != frozen_filter["model"]["onnx_sha256"]
    ):
        raise SystemExit("The filter differs from the frozen filter")

    filter_path = FILTER_RESULTS / "test_predictions.csv"

    if file_sha256(filter_path) != FILTER_PREDICTIONS_SHA256:
        raise SystemExit("The filter test predictions have changed")

    model = SpeciesModel(Path(
        "data/exports",
        f"{settings['experiment']}-seed-{settings['seed']}",
        "classifier_480x336.onnx",
    ))
    names = model.class_names

    if (
        model.metadata["onnx_sha256"] != settings["onnx_sha256"]
        or names != settings["class_names"]
    ):
        raise SystemExit("The model differs from the frozen model")

    dataset = CachedImageDataset(
        CACHE_PATH, "test", model.input_shape[1:], class_names=names
    )
    records = dataset.read_records()
    filter_scores = load_filter_scores(filter_path)

    if set(filter_scores) != {row["file_name"] for row in records}:
        raise SystemExit("The filter was evaluated on other files")

    with ACCESS_LOG.open("a", encoding="utf-8") as stream:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        stream.write(
            f"{now} | commit {commit} | species evaluation started\n"
        )

    probabilities = np.empty((len(dataset), len(names)))
    start = time.monotonic()

    for index in range(len(dataset)):
        probabilities[index] = model.predict(dataset[index][0].numpy())

        if (index + 1) % 2500 == 0 or index + 1 == len(dataset):
            print(f"  {index + 1}/{len(dataset)} | "
                  f"{(index + 1) / (time.monotonic() - start):.0f} img/s",
                  flush=True)

    predicted = probabilities.argmax(axis=1)
    scores = np.array([filter_scores[row["file_name"]] for row in records])

    # Save the predictions first, so a later error never requires a
    # second pass over the test split.
    OUTPUT_PATH.mkdir(parents=True)

    with (OUTPUT_PATH / "test_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "file_name", "location", "label", "animal_probability",
            "predicted", *(f"p_{name}" for name in names),
        ])
        writer.writerows(
            [
                row["file_name"], row["location"], row["label"],
                repr(float(score)), names[index],
                *map(repr, map(float, values)),
            ]
            for row, score, index, values in zip(
                records, scores, predicted, probabilities
            )
        )

    summary = {
        "schema_version": 1,
        "split": "test",
        "commit": commit,
        "experiment": settings["experiment"],
        "seed": settings["seed"],
        "onnx_sha256": settings["onnx_sha256"],
        "filter_threshold": threshold,
        **summarize(
            np.asarray(dataset.labels), predicted, scores,
            np.array([row["location"] for row in records]),
            names, threshold,
        ),
    }
    (OUTPUT_PATH / "test_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    system = summary["two_stage"]
    value = system["macro_f1"]["value"]
    low, high = system["macro_f1"]["interval_95"]
    reference = frozen["validation"]

    print(f"\nTEST | {summary['images']} images | "
          f"{summary['cameras']} cameras | {settings['experiment']} "
          f"seed {settings['seed']}")
    print(f"Two-stage macro F1: {value:.4f} [{low:.4f}, {high:.4f}] | "
          f"validation {reference['two_stage_macro_f1']['value']:.4f}")
    print(f"Classifier alone:   {summary['classifier_macro_f1']:.4f}")
    print(f"Gazelles merged:    {system['macro_f1_merged_gazelles']:.4f}")
    print("Animals with correct species: "
          f"{system['animals_with_correct_species']:.1%}")
    print("Animals removed by the filter: "
          f"{system['animals_removed_by_filter']:.1%}")
    print("Forwarded animals labelled empty: "
          f"{system['forwarded_animals_labelled_empty']:.1%}")
    print(f"GOAL | macro F1 >= {MACRO_F1_GOAL:.2f} | {value:.4f} | "
          f"{'MET' if summary['goal']['met'] else 'NOT MET'}")

    print(f"\n{'Class':17}{'frames':>7}{'cameras':>8}{'precision':>10}"
          f"{'recall':>8}{'F1':>7}{'val F1':>8}")

    for name, item in summary["by_class"].items():
        recall, score = (
            float("nan") if item[key] is None else item[key]
            for key in ("recall", "f1")
        )
        print(f"{name:17}{item['frames']:7}{item['cameras']:8}"
              f"{item['precision']:10.3f}{recall:8.3f}{score:7.3f}"
              f"{reference['species_f1'][name]:8.3f}")

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
