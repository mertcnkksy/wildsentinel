"""Unit tests for the ONNX empty-frame model."""

import hashlib
import json
import tempfile
import unittest

from pathlib import Path

import numpy as np
import torch

try:
    import onnx
    import onnxruntime  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(
        "Export dependencies are not installed"
    ) from error

from onnx import TensorProto, helper, numpy_helper

from wildsentinel.inference.empty_filter import EmptyFrameModel
from wildsentinel.training.augmentation import BatchImageTransform


NORMALIZATION = {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

WEIGHT = np.array([[0.5, -1.0], [0.2, 0.3], [-0.4, 0.8]], dtype=np.float32)


class TestEmptyFrameModel(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        self.path = Path(directory.name) / "model.onnx"

        graph = helper.make_graph(
            [
                helper.make_node("GlobalAveragePool", ["images"], ["pool"]),
                helper.make_node("Flatten", ["pool"], ["flat"]),
                helper.make_node("MatMul", ["flat", "weight"], ["logits"]),
            ],
            "classifier",
            [helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, [1, 3, 4, 6])],
            [helper.make_tensor_value_info(
                "logits", TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(WEIGHT, "weight")],
        )

        onnx.save(
            helper.make_model(
                graph,
                opset_imports=[helper.make_opsetid("", 20)],
                ir_version=10,
            ),
            self.path,
        )

        self.metadata = {
            "onnx_sha256": hashlib.sha256(
                self.path.read_bytes()
            ).hexdigest(),
            "input": {"name": "images", "shape": [1, 3, 4, 6]},
            "output": {"class_names": ["empty", "animal"]},
            "normalization": NORMALIZATION,
        }
        self.save_metadata()

        self.image = np.random.default_rng(3).integers(
            0, 256, (3, 4, 6), dtype=np.uint8
        )

    def save_metadata(self):
        self.path.with_suffix(".json").write_text(
            json.dumps(self.metadata), encoding="utf-8"
        )

    def test_normalization_matches_training(self):
        transform = BatchImageTransform(
            {
                "enabled": False,
                "horizontal_flip_probability": 0.0,
                "brightness": 0.0,
                "contrast": 0.0,
                "saturation": 0.0,
            },
            **NORMALIZATION,
        )

        np.testing.assert_allclose(
            EmptyFrameModel(self.path).normalize(self.image),
            transform(
                torch.from_numpy(self.image[None]), split="val"
            ).numpy(),
            rtol=0,
            atol=1e-6,
        )

    def test_probability_matches_softmax(self):
        model = EmptyFrameModel(self.path, threads=1)
        logits = model.normalize(self.image).mean(axis=(2, 3)) @ WEIGHT

        self.assertAlmostEqual(
            model.predict(self.image),
            float(torch.from_numpy(logits).softmax(1)[0, 1]),
            places=6,
        )

    def test_checksum_mismatch(self):
        self.metadata["onnx_sha256"] = "0" * 64
        self.save_metadata()

        with self.assertRaises(ValueError):
            EmptyFrameModel(self.path)

    def test_class_order(self):
        self.metadata["output"]["class_names"] = ["animal", "empty"]
        self.save_metadata()

        with self.assertRaises(ValueError):
            EmptyFrameModel(self.path)

    def test_invalid_inputs(self):
        model = EmptyFrameModel(self.path)

        with self.assertRaises(TypeError):
            model.predict(self.image.astype(np.float32))

        with self.assertRaises(ValueError):
            model.predict(self.image[:, :2])

        with self.assertRaises(ValueError):
            EmptyFrameModel(self.path, threads=0)


if __name__ == "__main__":
    unittest.main()
