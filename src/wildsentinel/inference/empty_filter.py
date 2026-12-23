"""ONNX Runtime inference for the empty-frame classifier.

This module needs only NumPy and ONNX Runtime, so the same code
runs on the workstation and on the target device.
"""

import hashlib
import json

from pathlib import Path

import numpy as np
import onnxruntime


class EmptyFrameModel:
    """Return animal probabilities for preprocessed images."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        threads: int = 4,
    ) -> None:
        if type(threads) is not int or threads <= 0:
            raise ValueError("Threads must be a positive integer")

        path = Path(model_path)

        self.metadata = json.loads(
            path.with_suffix(".json").read_text(encoding="utf-8")
        )

        content = path.read_bytes()

        if (
            hashlib.sha256(content).hexdigest()
            != self.metadata["onnx_sha256"]
        ):
            raise ValueError("Model checksum mismatch")

        if self.metadata["output"]["class_names"] != ["empty", "animal"]:
            raise ValueError("Unexpected class order")

        self.input_name = self.metadata["input"]["name"]
        self.input_shape = tuple(self.metadata["input"]["shape"])

        self._mean, self._std = (
            np.asarray(
                self.metadata["normalization"][key], dtype=np.float32
            ).reshape(1, 3, 1, 1)
            for key in ("mean", "std")
        )

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1

        self._session = onnxruntime.InferenceSession(
            content,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def normalize(self, image: np.ndarray) -> np.ndarray:
        """Convert a CHW uint8 image into a normalized batch."""

        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("Expected a uint8 NumPy array")

        if image.shape != self.input_shape[1:]:
            raise ValueError(
                f"Expected shape {self.input_shape[1:]}, "
                f"received {image.shape}"
            )

        batch = image[None].astype(np.float32)
        batch /= np.float32(255.0)
        batch -= self._mean
        batch /= self._std

        return batch

    def predict(self, image: np.ndarray) -> float:
        """Return the probability that an image shows an animal."""

        logits = self._session.run(
            None, {self.input_name: self.normalize(image)}
        )[0]

        if logits.shape != (1, 2) or not np.isfinite(logits).all():
            raise ValueError("Invalid model output")

        empty, animal = logits[0].astype(np.float64)

        return float(1.0 / (1.0 + np.exp(empty - animal)))
