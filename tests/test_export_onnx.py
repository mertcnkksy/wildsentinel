"""Offline tests for the WildSentinel ONNX export script."""

import json
import tempfile
import unittest

from pathlib import Path

import torch

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    import onnxscript  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(
        "Export dependencies are not installed"
    ) from error

from scripts.export_onnx import export_classifier, file_sha256
from wildsentinel.training.model import FINE_TUNING, build_model


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "training.json"
)


class TestExportOnnx(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)

        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

        state = torch.get_rng_state()
        cls.addClassCleanup(torch.set_rng_state, state)
        torch.random.default_generator.manual_seed(42)

        model = build_model(config, pretrained=False)

        cls.checkpoint = cls.root / "best.pt"

        torch.save(
            {
                "epoch": 1,
                "stage": FINE_TUNING,
                "config": config,
                "model": model.state_dict(),
            },
            cls.checkpoint,
        )

        cls.output = cls.root / "model.onnx"

        cls.metadata = export_classifier(
            cls.checkpoint,
            cls.output,
            width=96,
            height=64,
        )

    def test_input_shape(self):
        self.assertEqual(
            self.metadata["input"]["shape"],
            [1, 3, 64, 96],
        )

    def test_hashes(self):
        self.assertEqual(
            self.metadata["onnx_sha256"],
            file_sha256(self.output),
        )
        self.assertEqual(
            self.metadata["checkpoint_sha256"],
            file_sha256(self.checkpoint),
        )

    def test_metadata_file(self):
        stored = json.loads(
            self.output.with_suffix(".json").read_text(encoding="utf-8")
        )

        self.assertEqual(stored, self.metadata)

    def test_untrained_size_is_latency_only(self):
        self.assertTrue(self.metadata["latency_only"])

    def test_no_partial_file(self):
        self.assertEqual(list(self.root.glob(".*partial*")), [])

    def test_existing_output_is_preserved(self):
        before = file_sha256(self.output)

        with self.assertRaises(FileExistsError):
            export_classifier(self.checkpoint, self.output, 96, 64)

        self.assertEqual(file_sha256(self.output), before)

    def test_species_model_has_one_output_per_class(self):
        config = json.loads(
            CONFIG_PATH.with_name("training_exp005.json")
            .read_text(encoding="utf-8")
        )
        checkpoint = self.root / "species.pt"
        torch.save(
            {
                "epoch": 2,
                "stage": FINE_TUNING,
                "config": config,
                "model": build_model(
                    config, pretrained=False
                ).state_dict(),
            },
            checkpoint,
        )
        metadata = export_classifier(
            checkpoint, self.root / "species.onnx", 96, 64
        )

        self.assertEqual(metadata["output"]["shape"], [1, 13])
        self.assertEqual(
            metadata["output"]["class_names"],
            config["dataset"]["class_names"],
        )

    def test_invalid_arguments(self):
        for name, width, height in (
            ("a.onnx", 0, 64),
            ("a.onnx", 96, -1),
            ("a.pt", 96, 64),
        ):
            with self.subTest(name=name, width=width, height=height):
                with self.assertRaises(ValueError):
                    export_classifier(
                        self.checkpoint,
                        self.root / name,
                        width,
                        height,
                    )


if __name__ == "__main__":
    unittest.main()
