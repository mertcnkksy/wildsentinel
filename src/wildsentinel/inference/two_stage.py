"""Two-stage inference: empty-frame filter and species classifier.

This module needs only NumPy and ONNX Runtime, so the same code
runs on the workstation and on the target device.
"""

from pathlib import Path

import numpy as np

from wildsentinel.inference.empty_filter import EmptyFrameModel
from wildsentinel.inference.onnx_classifier import OnnxClassifier


class SpeciesModel(OnnxClassifier):
    """Return class probabilities for preprocessed images."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        threads: int = 4,
    ) -> None:
        super().__init__(model_path, threads=threads)

        if self.class_names[0] != "empty" or len(self.class_names) < 3:
            raise ValueError("Unexpected class order")

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """Return the class probabilities of one normalized image."""

        logits = self.logits(batch)
        scores = np.exp(logits - logits.max())

        return scores / scores.sum()

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Return the class probabilities of one image."""

        return self.predict_batch(self.normalize(image))


class TwoStageSystem:
    """Filter empty frames and label the forwarded frames.

    Only the filter decides whether a frame is kept. A forwarded frame
    that the species model labels as empty is still forwarded.
    """

    def __init__(
        self,
        empty_filter: EmptyFrameModel,
        species: SpeciesModel,
        threshold: float,
    ) -> None:
        for key in ("input", "normalization"):
            if empty_filter.metadata[key] != species.metadata[key]:
                raise ValueError("Models use different preprocessing")

        self.empty_filter = empty_filter
        self.species = species
        self.threshold = threshold

    def predict(self, image: np.ndarray) -> dict:
        """Return the filter decision and the species label."""

        batch = self.empty_filter.normalize(image)
        score = self.empty_filter.predict_batch(batch)
        result = {
            "forwarded": score >= self.threshold,
            "animal_probability": score,
            "label": None,
            "probability": None,
        }

        if result["forwarded"]:
            probabilities = self.species.predict_batch(batch)
            index = int(probabilities.argmax())
            result["label"] = self.species.class_names[index]
            result["probability"] = float(probabilities[index])

        return result
