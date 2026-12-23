"""Evaluate a trained classifier on the validation split.

Run from the repository root with PYTHONPATH=src:. The test split
is never loaded.
"""

import argparse
import csv
import hashlib
import json
import os

from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from sklearn.metrics import average_precision_score, roc_auc_score

from wildsentinel.evaluation.thresholds import (
    decision_metrics,
    metrics_at_threshold,
    sweep_thresholds,
    threshold_for_recall,
)
from wildsentinel.training.augmentation import BatchImageTransform
from wildsentinel.training.dataloader import create_dataloader
from wildsentinel.training.model import build_model
from wildsentinel.training.reproducibility import configure_reproducibility


RECALL_TARGETS = (0.90, 0.95, 0.97, 0.98, 0.99)
TOLERANCE = 1e-5


@torch.inference_mode()
def predict(checkpoint: dict, device: torch.device):
    """Return validation labels and animal probabilities."""

    config = checkpoint["config"]

    model = build_model(config, pretrained=False)
    model.set_stage(checkpoint["stage"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()

    transform = BatchImageTransform(
        config["augmentation"], **config["normalization"]
    ).to(device)

    labels, scores = [], []

    for images, targets in create_dataloader(config, split="val"):
        images = transform(
            images.to(device, non_blocking=True), split="val"
        )

        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(images)

        labels.append(targets)
        scores.append(logits.float().softmax(1)[:, 1].cpu())

    return (
        torch.cat(labels).numpy(),
        torch.cat(scores).numpy().astype(np.float64),
    )


def verify_against_training(
    directory: Path, epoch: int, summary: dict
) -> None:
    """Require agreement with the metrics recorded in training."""

    with (directory / "metrics.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        row = {
            int(item["epoch"]): item for item in csv.DictReader(stream)
        }[epoch]

    for key in ("tn", "fp", "fn", "tp"):
        if int(row[key]) != summary["baseline"][key]:
            raise ValueError(f"Confusion matrix mismatch: {key}")

    for key in ("average_precision", "roc_auc"):
        if abs(float(row[f"val_{key}"]) - summary[key]) > TOLERANCE:
            raise ValueError(f"Training metric mismatch: {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    directory = arguments.experiment
    output = arguments.output or directory / "evaluation"

    if output.exists():
        raise FileExistsError(output)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    checkpoint_path = directory / "best.pt"
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    config = checkpoint["config"]

    configure_reproducibility(config["experiment"]["seed"])

    labels, scores = predict(checkpoint, torch.device("cuda:0"))

    records_path = (
        Path(config["dataset"]["cache_dir"]) / "val" / "records.csv"
    )

    with records_path.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))

    if [int(item["binary_label"]) for item in records] != labels.tolist():
        raise ValueError("Predictions and records are not aligned")

    summary = {
        "schema_version": 1,
        "experiment": config["experiment"]["id"],
        "split": "val",
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest(),
        "input_size": [
            config["dataset"]["width"], config["dataset"]["height"]
        ],
        "images": len(labels),
        "average_precision": float(
            average_precision_score(labels, scores)
        ),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "baseline": metrics_at_threshold(
            labels, scores, config["evaluation"]["decision_threshold"]
        ),
        "recall_targets": {
            str(target): metrics_at_threshold(
                labels,
                scores,
                threshold_for_recall(labels, scores, target),
            )
            for target in RECALL_TARGETS
        },
    }

    verify_against_training(directory, checkpoint["epoch"], summary)

    output.mkdir(parents=True)

    with (output / "validation_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        fields = [
            "index", "file_name", "sequence_id", "location",
            "label", "binary_label",
        ]
        writer = csv.writer(stream)
        writer.writerow([*fields, "animal_probability"])
        writer.writerows(
            [*(item[field] for field in fields), repr(float(score))]
            for item, score in zip(records, scores)
        )

    sweep = sweep_thresholds(labels, scores)
    rows = [
        decision_metrics(threshold, tp=tp, fp=fp, fn=fn, tn=tn)
        for threshold, tp, fp, fn, tn in zip(
            *(sweep[key].tolist()
              for key in ("threshold", "tp", "fp", "fn", "tn"))
        )
    ]

    with (output / "threshold_analysis.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    (output / "threshold_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"{summary['experiment']} | epoch {summary['checkpoint_epoch']} | "
        f"AP {summary['average_precision']:.5f} | "
        f"ROC AUC {summary['roc_auc']:.5f} | training metrics match"
    )


if __name__ == "__main__":
    main()
