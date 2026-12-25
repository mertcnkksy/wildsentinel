"""Export a trained WildSentinel classifier to ONNX.

Run from the repository root with PYTHONPATH=src:.
"""

import argparse
import hashlib
import json
import os

from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch

from wildsentinel.training.model import build_model


INPUT_NAME = "images"
OUTPUT_NAME = "logits"

OPSET_VERSION = 20

PARITY_SAMPLES = 8
PARITY_TOLERANCE = 1e-3


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def load_classifier(checkpoint_path: Path):
    """Restore a classifier in evaluation mode on the CPU."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = build_model(checkpoint["config"], pretrained=False)
    model.set_stage(checkpoint["stage"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    return model, checkpoint


def measure_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    height: int,
    width: int,
    classes: int,
) -> float:
    """Return the largest logit difference on seeded inputs."""

    session = onnxruntime.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    generator = torch.Generator().manual_seed(42)
    largest = 0.0

    for _ in range(PARITY_SAMPLES):
        images = torch.randn(
            (1, 3, height, width),
            generator=generator,
        )

        with torch.inference_mode():
            expected = model(images).numpy()

        actual = session.run(
            [OUTPUT_NAME],
            {INPUT_NAME: images.numpy()},
        )[0]

        if actual.shape != (1, classes) or not np.isfinite(actual).all():
            raise ValueError("Invalid ONNX output")

        largest = max(largest, float(np.abs(actual - expected).max()))

    return largest


def export_classifier(
    checkpoint_path: Path,
    output_path: Path,
    width: int,
    height: int,
) -> dict:
    """Export a fixed-size float32 model and its metadata."""

    if width <= 0 or height <= 0:
        raise ValueError("Input size must be positive")

    if output_path.suffix != ".onnx":
        raise ValueError("Output must use the .onnx suffix")

    metadata_path = output_path.with_suffix(".json")

    for path in (output_path, metadata_path):
        if path.exists():
            raise FileExistsError(path)

    model, checkpoint = load_classifier(checkpoint_path)
    dataset = checkpoint["config"]["dataset"]
    classes = len(dataset["class_names"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.partial")

    try:
        torch.onnx.export(
            model,
            (torch.zeros(1, 3, height, width),),
            temporary,
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            opset_version=OPSET_VERSION,
            dynamo=True,
            external_data=False,
            verbose=False,
        )

        graph = onnx.load(temporary)
        onnx.checker.check_model(graph, full_check=True)

        difference = measure_parity(
            model, temporary, height, width, classes
        )

        if difference > PARITY_TOLERANCE:
            raise ValueError(f"ONNX parity failed: {difference}")

        metadata = {
            "schema_version": 1,
            "experiment": checkpoint["config"]["experiment"]["id"],
            "checkpoint_epoch": checkpoint["epoch"],
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "onnx_sha256": file_sha256(temporary),
            "size_bytes": temporary.stat().st_size,
            "input": {
                "name": INPUT_NAME,
                "shape": [1, 3, height, width],
                "dtype": "float32",
            },
            "output": {
                "name": OUTPUT_NAME,
                "shape": [1, classes],
                "class_names": dataset["class_names"],
            },
            "normalization": checkpoint["config"]["normalization"],
            "trained_input_size": [dataset["width"], dataset["height"]],
            "latency_only": (
                [width, height] != [dataset["width"], dataset["height"]]
            ),
            "opset": {
                item.domain or "ai.onnx": item.version
                for item in graph.opset_import
            },
            "parity_samples": PARITY_SAMPLES,
            "parity_max_abs_difference": difference,
            "versions": {
                "torch": torch.__version__,
                "onnx": onnx.__version__,
                "onnxruntime": onnxruntime.__version__,
            },
        }

        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )

        os.replace(temporary, output_path)

    finally:
        temporary.unlink(missing_ok=True)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)

    arguments = parser.parse_args()

    metadata = export_classifier(
        arguments.checkpoint,
        arguments.output,
        arguments.width,
        arguments.height,
    )

    print(f"Exported: {arguments.output}")
    print(f"Input: {metadata['input']['shape']}")
    print(f"Size: {metadata['size_bytes'] / 1024**2:.3f} MiB")
    print(f"Opset: {metadata['opset']}")
    print(f"Max logit difference: "
          f"{metadata['parity_max_abs_difference']:.3e}")
    print(f"Latency only: {metadata['latency_only']}")
    print(f"SHA-256: {metadata['onnx_sha256']}")


if __name__ == "__main__":
    main()
