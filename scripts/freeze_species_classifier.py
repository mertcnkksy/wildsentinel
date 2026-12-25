"""Select, export and freeze the species classifier.

The rules were fixed in docs/experiments.md before the training and the
latency measurement. The candidate needs a macro F1 gain over EXP-003
and must fit the latency budget on the Raspberry Pi 5. The seed with the
highest validation macro F1 of the two-stage system is used.

Scores come from the exported ONNX model on the validation split. The
test split is never loaded. Run from the repository root with
PYTHONPATH=src:.
"""

import argparse
import csv
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime

from scripts.compare_species import BASELINE, load_filter_scores, read_csv
from scripts.export_onnx import export_classifier, file_sha256
from wildsentinel.evaluation.species import (
    class_f1,
    confusion_matrix,
    macro_f1,
    macro_f1_bootstrap,
    two_stage_predictions,
)
from wildsentinel.inference.two_stage import SpeciesModel
from wildsentinel.training.dataset import CachedImageDataset


LATENCY_BUDGET_MS = 200.0
LATENCY_MODELS = {
    "EXP-003": "species_small_480x336",
    "EXP-005": "species_large_480x336",
}

# Float32 predictions differ from the FP16 predictions used in training.
# A larger change points to a preprocessing or export error.
MAXIMUM_F1_CHANGE = 0.01

FILTER_CONFIG = Path("configs/empty_frame_filter.json")
FILTER_PREDICTIONS = Path(
    "data/experiments/seeds/seed-43/EXP-002/"
    "onnx_evaluation/validation_predictions.csv"
)


def select_run(comparison: dict, latency: dict) -> dict:
    """Apply both selection conditions and choose the seed."""

    if "Raspberry Pi 5" not in latency["device"]:
        raise ValueError("The latency was not measured on a Raspberry Pi 5")

    results = {
        item["model"]: item
        for item in latency["results"] if item["threads"] == 4
    }

    if not {"empty_filter", *LATENCY_MODELS.values()} <= set(results):
        raise ValueError("Expected all models with four threads")

    scores = comparison["system_macro_f1"]
    candidate = next(name for name in scores if name != BASELINE)
    totals = {
        name: results["empty_filter"]["pipeline"]["p95_ms"]
        + results[LATENCY_MODELS[name]]["inference"]["p95_ms"]
        for name in (BASELINE, candidate)
    }
    better = comparison["selected"] == candidate
    fits = totals[candidate] <= LATENCY_BUDGET_MS
    name = candidate if better and fits else BASELINE

    return {
        "experiment": name,
        "seed": comparison["seeds"][int(np.argmax(scores[name]))],
        "macro_f1_condition_met": better,
        "latency_condition_met": fits,
        "latency_p95_ms": totals[name],
        "candidate_latency_p95_ms": totals[candidate],
        "latency_budget_ms": LATENCY_BUDGET_MS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument(
        "--comparison", type=Path,
        default=Path("data/experiments/comparisons/EXP-003-EXP-005.json"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("configs/species_classifier.json"))
    arguments = parser.parse_args()

    selection = select_run(
        json.loads(arguments.comparison.read_text(encoding="utf-8")),
        json.loads(arguments.latency.read_text(encoding="utf-8")),
    )
    name, seed = selection["experiment"], selection["seed"]
    print(f"SELECTED: {name} | seed {seed} | "
          f"two-stage p95 {selection['latency_p95_ms']:.1f} ms")

    experiment = Path(f"data/experiments/species/seed-{seed}/{name}")
    predictions = experiment / "onnx_evaluation"
    model_path = Path(
        f"data/exports/{name}-seed-{seed}/classifier_480x336.onnx"
    )

    for path in (arguments.output, predictions, model_path):
        if path.exists():
            raise FileExistsError(path)

    export_classifier(experiment / "best.pt", model_path, 480, 336)
    model = SpeciesModel(model_path)
    names = model.class_names
    config = json.loads(
        (experiment / "config.json").read_text(encoding="utf-8")
    )
    dataset = CachedImageDataset(
        config["dataset"]["cache_dir"], "val", model.input_shape[1:],
        class_names=names,
    )
    labels = np.asarray(dataset.labels)
    records = dataset.read_records()
    probabilities = np.empty((len(dataset), len(names)))
    start = time.monotonic()

    for index in range(len(dataset)):
        probabilities[index] = model.predict(dataset[index][0].numpy())

        if (index + 1) % 2500 == 0 or index + 1 == len(dataset):
            print(f"  {index + 1}/{len(dataset)} | "
                  f"{(index + 1) / (time.monotonic() - start):.0f} img/s",
                  flush=True)

    reference = read_csv(experiment / "val_predictions.csv")

    if [row["file_name"] for row in reference] != [
        row["file_name"] for row in records
    ]:
        raise ValueError("Reference predictions are not aligned")

    frozen_filter = json.loads(FILTER_CONFIG.read_text(encoding="utf-8"))
    threshold = frozen_filter["decision"]["threshold"]
    filter_scores = load_filter_scores(FILTER_PREDICTIONS)
    scores = np.array([filter_scores[row["file_name"]] for row in records])
    predicted = probabilities.argmax(axis=1)
    training = np.array([names.index(row["predicted"]) for row in reference])
    system = two_stage_predictions(predicted, scores, threshold)
    matrix = confusion_matrix(labels, system, len(names))
    result = macro_f1_bootstrap(
        labels, system, [row["location"] for row in records], len(names)
    )
    change = result["value"] - float(macro_f1(confusion_matrix(
        labels, two_stage_predictions(training, scores, threshold),
        len(names),
    )))

    if abs(change) > MAXIMUM_F1_CHANGE:
        raise ValueError(f"Macro F1 changed by {change:+.6f}")

    predictions.mkdir()

    with (predictions / "validation_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "file_name", "location", "label", "predicted",
            *(f"p_{item}" for item in names),
        ])
        writer.writerows(
            [
                row["file_name"], row["location"], row["label"],
                names[index], *map(repr, map(float, values)),
            ]
            for row, index, values in zip(records, predicted, probabilities)
        )

    metadata = model.metadata
    frozen = {
        "schema_version": 1,
        "task": config["experiment"]["task"],
        "frozen_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "selection": {
            **selection,
            "comparison_sha256": file_sha256(arguments.comparison),
            "latency_sha256": file_sha256(arguments.latency),
        },
        "model": {
            "experiment": name,
            "seed": seed,
            "checkpoint_epoch": metadata["checkpoint_epoch"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "onnx_sha256": metadata["onnx_sha256"],
            "input_shape": list(model.input_shape),
            "class_names": names,
            "normalization": metadata["normalization"],
        },
        "decision": {
            "rule": "label forwarded frames with the most probable class",
            "filter_onnx_sha256": frozen_filter["model"]["onnx_sha256"],
            "filter_threshold": threshold,
            "removes_frames": False,
        },
        "validation": {
            "images": len(labels),
            "two_stage_macro_f1": result,
            "species_f1": dict(zip(names, class_f1(matrix).tolist())),
        },
        "comparison_with_training_precision": {
            "macro_f1_change": change,
            "changed_labels": int((predicted != training).sum()),
        },
        "runtime": {
            "onnxruntime": onnxruntime.__version__,
            "provider": "CPUExecutionProvider",
            "precision": "float32",
        },
    }
    arguments.output.write_text(
        json.dumps(frozen, indent=2) + "\n", encoding="utf-8"
    )

    low, high = result["interval_95"]
    print(f"\nTwo-stage macro F1: {result['value']:.4f} "
          f"[{low:.4f}, {high:.4f}] ({change:+.4f} from training)")
    print("Changed labels:",
          frozen["comparison_with_training_precision"]["changed_labels"])

    for item, value in frozen["validation"]["species_f1"].items():
        print(f"  {item:17}{value:.3f}")

    print(f"FROZEN: {arguments.output}")


if __name__ == "__main__":
    main()
