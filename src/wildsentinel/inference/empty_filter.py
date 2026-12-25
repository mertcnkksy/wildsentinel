"""ONNX Runtime inference for the empty-frame classifier.

This module needs only NumPy and ONNX Runtime, so the same code
runs on the workstation and on the target device.
"""

from pathlib import Path

import numpy as np

from wildsentinel.inference.onnx_classifier import OnnxClassifier


class EmptyFrameModel(OnnxClassifier):
    """Return animal probabilities for preprocessed images."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        threads: int = 4,
    ) -> None:
        super().__init__(model_path, threads=threads)

        if self.class_names != ["empty", "animal"]:
            raise ValueError("Unexpected class order")

    def predict_batch(self, batch: np.ndarray) -> float:
        """Return the animal probability of one normalized image."""

        empty, animal = self.logits(batch)

        return float(1.0 / (1.0 + np.exp(empty - animal)))

    def predict(self, image: np.ndarray) -> float:
        """Return the probability that an image shows an animal."""

        return self.predict_batch(self.normalize(image))
