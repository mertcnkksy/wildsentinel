"""Select and freeze the decision threshold of an exported model.

Scores come from the exported ONNX model on the validation split.
The test split is never loaded. Run from the repository root with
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

from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.compare_experiments import RECORD_FIELDS, load_evaluation
from scripts.export_onnx import file_sha256
from wildsentinel.evaluation.thresholds import (
    metrics_at_threshold,
    threshold_for_recall,
)
from wildsentinel.inference.empty_filter import EmptyFrameModel
from wildsentinel.training.dataset import CachedImageDataset


# Float32 scores differ from the FP16 scores used in training. A
# larger change points to a preprocessing or export error.
MAXIMUM_AP_CHANGE = 5e-3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--recall-target", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    predictions = arguments.experiment / "onnx_evaluation"

    for path in (arguments.output, predictions):
        if path.exists():
            raise FileExistsError(path)

    config = json.loads(
        (arguments.experiment / "config.json").read_text(encoding="utf-8")
    )
    model = EmptyFrameModel(arguments.model)
    metadata = model.metadata
    dataset_config = config["dataset"]

    if metadata["latency_only"]:
        raise ValueError("The model was not trained at this input size")

    if metadata["checkpoint_sha256"] != file_sha256(
        arguments.experiment / "best.pt"
    ):
        raise ValueError("The model belongs to another checkpoint")

    dataset = CachedImageDataset(
        dataset_config["cache_dir"], "val", model.input_shape[1:]
    )
    labels = np.asarray(dataset.labels)

    scores = np.empty(len(dataset), dtype=np.float64)
    start = time.monotonic()

    for index in range(len(dataset)):
        scores[index] = model.predict(dataset[index][0].numpy())

        if (index + 1) % 2500 == 0 or index + 1 == len(dataset):
            print(f"  {index + 1}/{len(dataset)} | "
                  f"{(index + 1) / (time.monotonic() - start):.0f} img/s",
                  flush=True)

    records, reference = load_evaluation(
        arguments.experiment / "evaluation"
    )

    if [int(row["binary_label"]) for row in records] != labels.tolist():
        raise ValueError("Reference predictions are not aligned")

    reference_scores = np.array(
        [float(row["animal_probability"]) for row in records]
    )

    threshold = threshold_for_recall(
        labels, scores, arguments.recall_target
    )
    metrics = metrics_at_threshold(labels, scores, threshold)
    average_precision = float(average_precision_score(labels, scores))
    change = average_precision - reference["average_precision"]

    comparison = {
        "average_precision_change": change,
        "maximum_probability_difference": float(
            np.abs(scores - reference_scores).max()
        ),
        "changed_decisions": int(
            ((scores >= threshold) != (reference_scores >= threshold)).sum()
        ),
        "reference_threshold": threshold_for_recall(
            labels, reference_scores, arguments.recall_target
        ),
    }

    if abs(change) > MAXIMUM_AP_CHANGE:
        raise ValueError(f"Average precision changed by {change:+.6f}")

    predictions.mkdir()

    with (predictions / "validation_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([*RECORD_FIELDS, "animal_probability"])
        writer.writerows(
            [*(row[field] for field in RECORD_FIELDS), repr(float(score))]
            for row, score in zip(records, scores)
        )

    frozen = {
        "schema_version": 1,
        "task": config["experiment"]["task"],
        "frozen_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "model": {
            "experiment": config["experiment"]["id"],
            "seed": config["experiment"]["seed"],
            "checkpoint_epoch": metadata["checkpoint_epoch"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "onnx_sha256": metadata["onnx_sha256"],
            "input_shape": list(model.input_shape),
            "class_names": metadata["output"]["class_names"],
            "normalization": metadata["normalization"],
        },
        "decision": {
            "rule": "forward if animal_probability >= threshold",
            "threshold": threshold,
            "recall_target": arguments.recall_target,
            "selected_on": "val",
        },
        "validation": {
            "images": len(labels),
            "average_precision": average_precision,
            "roc_auc": float(roc_auc_score(labels, scores)),
            **{
                key: value
                for key, value in metrics.items()
                if key != "threshold"
            },
        },
        "comparison_with_training_precision": comparison,
        "runtime": {
            "onnxruntime": onnxruntime.__version__,
            "provider": "CPUExecutionProvider",
            "precision": "float32",
        },
    }

    arguments.output.write_text(
        json.dumps(frozen, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nAP: {average_precision:.6f} ({change:+.2e})")
    print("Largest probability difference: "
          f"{comparison['maximum_probability_difference']:.4f}")
    print(f"Changed decisions: {comparison['changed_decisions']}")
    print(f"Threshold: {threshold!r}")
    print(f"Recall: {metrics['recall']:.4f} | missed {metrics['fn']} | "
          f"false alarms {metrics['fp']} | "
          f"frame reduction {metrics['frame_reduction']:.1%}")
    print(f"FROZEN: {arguments.output}")


if __name__ == "__main__":
    main()
