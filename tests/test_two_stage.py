"""Unit tests for the species model and the two-stage system."""

import hashlib
import json
import tempfile
import unittest

from pathlib import Path

import numpy as np

try:
    import onnx
    import onnxruntime  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(
        "Export dependencies are not installed"
    ) from error

from onnx import TensorProto, helper, numpy_helper

from wildsentinel.inference.empty_filter import EmptyFrameModel
from wildsentinel.inference.two_stage import SpeciesModel, TwoStageSystem


NORMALIZATION = {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}
SPECIES = ["empty", "lion", "zebra"]


def save_model(path, weight, names, normalization=NORMALIZATION):
    """Save a linear classifier of the mean channel values."""

    weight = np.asarray(weight, dtype=np.float32)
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
            "logits", TensorProto.FLOAT, [1, weight.shape[1]])],
        [numpy_helper.from_array(weight, "weight")],
    )

    onnx.save(
        helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 20)],
            ir_version=10,
        ),
        path,
    )
    path.with_suffix(".json").write_text(json.dumps({
        "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "input": {"name": "images", "shape": [1, 3, 4, 6]},
        "output": {"class_names": names},
        "normalization": normalization,
    }), encoding="utf-8")

    return path


class TwoStageTests(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

        # Bright images are animals. Red ones are lions, blue ones zebras.
        self.filter = EmptyFrameModel(save_model(
            self.root / "filter.onnx",
            [[0, 1], [0, 1], [0, 1]], ["empty", "animal"],
        ))
        self.species = SpeciesModel(save_model(
            self.root / "species.onnx",
            [[0, 3, 0], [0, 0, 0], [0, 0, 3]], SPECIES,
        ))
        self.system = TwoStageSystem(self.filter, self.species, 0.5)

    def image(self, red, green, blue):
        channels = np.array([red, green, blue], dtype=np.uint8)

        return np.broadcast_to(
            channels[:, None, None], (3, 4, 6)
        ).copy()

    def test_species_probabilities(self):
        image = self.image(255, 0, 0)
        logits = self.species.normalize(image).mean(axis=(2, 3)) @ (
            np.array([[0, 3, 0], [0, 0, 0], [0, 0, 3]], dtype=np.float32)
        )
        expected = np.exp(logits[0]) / np.exp(logits[0]).sum()

        np.testing.assert_allclose(
            self.species.predict(image), expected, rtol=1e-5
        )

    def test_large_logits_do_not_overflow(self):
        model = SpeciesModel(save_model(
            self.root / "extreme.onnx",
            [[0, 9000, 0], [0, 0, 0], [0, 0, 0]], SPECIES,
        ))
        result = model.predict(self.image(255, 0, 0))

        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(result.sum(), 1.0)

    def test_forwarded_frame_gets_a_species(self):
        result = self.system.predict(self.image(255, 200, 0))

        self.assertTrue(result["forwarded"])
        self.assertEqual(result["label"], "lion")
        self.assertGreater(result["probability"], 1 / 3)

    def test_rejected_frame_skips_the_species_model(self):
        self.system.species.predict_batch = None
        result = self.system.predict(self.image(0, 0, 0))

        self.assertFalse(result["forwarded"])
        self.assertIsNone(result["label"])

    def test_empty_label_does_not_remove_the_frame(self):
        species = SpeciesModel(save_model(
            self.root / "cautious.onnx",
            [[3, 0, 0], [3, 0, 0], [3, 0, 0]], SPECIES,
        ))
        system = TwoStageSystem(self.filter, species, 0.5)
        result = system.predict(self.image(255, 255, 255))

        self.assertEqual(result["label"], "empty")
        self.assertTrue(result["forwarded"])

    def test_threshold_is_inclusive(self):
        image = self.image(120, 120, 120)
        score = self.filter.predict(image)
        system = TwoStageSystem(self.filter, self.species, score)

        self.assertTrue(system.predict(image)["forwarded"])

    def test_different_preprocessing_is_rejected(self):
        species = SpeciesModel(save_model(
            self.root / "other.onnx", np.zeros((3, 3)), SPECIES,
            {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        ))

        with self.assertRaisesRegex(ValueError, "preprocessing"):
            TwoStageSystem(self.filter, species, 0.5)

    def test_empty_must_be_the_first_species_class(self):
        path = save_model(
            self.root / "order.onnx", np.zeros((3, 3)),
            ["lion", "empty", "zebra"],
        )

        with self.assertRaisesRegex(ValueError, "class order"):
            SpeciesModel(path)


if __name__ == "__main__":
    unittest.main()
