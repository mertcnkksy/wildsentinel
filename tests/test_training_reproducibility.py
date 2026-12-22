"""Tests for training reproducibility and RNG checkpoint utilities."""

import io
import os
import random
import unittest

from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch

from wildsentinel.training.reproducibility import (
    RNG_STATE_VERSION,
    capture_rng_state,
    configure_reproducibility,
    create_augmentation_generator,
    restore_rng_state,
    validate_seed,
)


class SeedValidationTests(unittest.TestCase):

    def test_zero_seed(self):
        validate_seed(0)

    def test_default_seed(self):
        validate_seed(42)

    def test_maximum_seed(self):
        validate_seed(2**64 - 1)

    def test_negative_seed(self):
        with self.assertRaises(ValueError):
            validate_seed(-1)

    def test_overflow_seed(self):
        with self.assertRaises(ValueError):
            validate_seed(2**64)

    def test_boolean_seed(self):
        for value in (True, False):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_seed(value)

    def test_float_seed(self):
        with self.assertRaises(ValueError):
            validate_seed(42.0)

    def test_string_seed(self):
        with self.assertRaises(ValueError):
            validate_seed("42")

    def test_none_seed(self):
        with self.assertRaises(ValueError):
            validate_seed(None)


class ReproducibilityTestCase(unittest.TestCase):

    def setUp(self):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()

        deterministic = (
            torch.are_deterministic_algorithms_enabled()
        )

        warn_only = (
            torch.is_deterministic_algorithms_warn_only_enabled()
        )

        benchmark = torch.backends.cudnn.benchmark
        cudnn_deterministic = torch.backends.cudnn.deterministic

        self.addCleanup(random.setstate, python_state)
        self.addCleanup(np.random.set_state, numpy_state)
        self.addCleanup(torch.set_rng_state, torch_state)

        self.addCleanup(
            torch.use_deterministic_algorithms,
            deterministic,
            warn_only=warn_only,
        )

        self.addCleanup(
            setattr,
            torch.backends.cudnn,
            "benchmark",
            benchmark,
        )

        self.addCleanup(
            setattr,
            torch.backends.cudnn,
            "deterministic",
            cudnn_deterministic,
        )

        environment = patch.dict(
            os.environ,
            {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        )

        environment.start()
        self.addCleanup(environment.stop)

        cuda_initialized = patch(
            "torch.cuda.is_initialized",
            return_value=False,
        )

        cuda_initialized.start()
        self.addCleanup(cuda_initialized.stop)

        cuda_seed = patch("torch.cuda.manual_seed_all")
        cuda_seed.start()
        self.addCleanup(cuda_seed.stop)

        configure_reproducibility(42)

        self.generator = create_augmentation_generator(
            42,
            "cpu",
        )

    def generate(self):
        return {
            "python": random.random(),
            "numpy": np.random.rand(32),
            "torch": torch.rand(32),
            "augmentation": torch.rand(
                32,
                generator=self.generator,
            ),
        }

    def assert_values_equal(self, first, second):
        self.assertEqual(
            first["python"],
            second["python"],
        )

        np.testing.assert_array_equal(
            first["numpy"],
            second["numpy"],
        )

        for key in ("torch", "augmentation"):
            self.assertTrue(
                torch.equal(first[key], second[key]),
                key,
            )


class ConfigurationTests(ReproducibilityTestCase):

    def test_python_reproducibility(self):
        first = random.random()

        configure_reproducibility(42)

        self.assertEqual(first, random.random())

    def test_numpy_reproducibility(self):
        first = np.random.rand(32)

        configure_reproducibility(42)

        np.testing.assert_array_equal(
            first,
            np.random.rand(32),
        )

    def test_torch_reproducibility(self):
        first = torch.rand(32)

        configure_reproducibility(42)

        self.assertTrue(
            torch.equal(first, torch.rand(32))
        )

    def test_different_seeds(self):
        first = torch.rand(32)

        configure_reproducibility(123)

        self.assertFalse(
            torch.equal(first, torch.rand(32))
        )

    def test_deterministic_algorithms(self):
        self.assertTrue(
            torch.are_deterministic_algorithms_enabled()
        )

    def test_cudnn_determinism(self):
        self.assertTrue(
            torch.backends.cudnn.deterministic
        )

    def test_benchmark_disabled(self):
        self.assertFalse(
            torch.backends.cudnn.benchmark
        )

    def test_disable_determinism(self):
        configure_reproducibility(
            42,
            deterministic=False,
        )

        self.assertFalse(
            torch.are_deterministic_algorithms_enabled()
        )

        self.assertFalse(
            torch.backends.cudnn.deterministic
        )

    def test_invalid_deterministic_flag(self):
        for value in (1, 0, None, "true"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    configure_reproducibility(42, value)

    def test_large_seed(self):
        configure_reproducibility(2**64 - 1)

        self.assertEqual(
            torch.initial_seed(),
            2**64 - 1,
        )

    def test_cublas_configuration(self):
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)

        configure_reproducibility(42)

        self.assertEqual(
            os.environ["CUBLAS_WORKSPACE_CONFIG"],
            ":4096:8",
        )

    def test_preserve_valid_cublas_configuration(self):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

        configure_reproducibility(42)

        self.assertEqual(
            os.environ["CUBLAS_WORKSPACE_CONFIG"],
            ":16:8",
        )

    def test_late_cublas_configuration_rejected(self):
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)

        with patch(
            "torch.cuda.is_initialized",
            return_value=True,
        ):
            with self.assertRaises(RuntimeError):
                configure_reproducibility(42)


class GeneratorTests(ReproducibilityTestCase):

    def test_generator_type(self):
        self.assertIsInstance(
            self.generator,
            torch.Generator,
        )

    def test_generator_device(self):
        self.assertEqual(
            self.generator.device.type,
            "cpu",
        )

    def test_generator_seed(self):
        self.assertEqual(
            self.generator.initial_seed(),
            42,
        )

    def test_same_seed(self):
        second = create_augmentation_generator(42, "cpu")

        self.assertTrue(
            torch.equal(
                torch.rand(100, generator=self.generator),
                torch.rand(100, generator=second),
            )
        )

    def test_different_seed(self):
        second = create_augmentation_generator(123, "cpu")

        self.assertFalse(
            torch.equal(
                torch.rand(100, generator=self.generator),
                torch.rand(100, generator=second),
            )
        )

    def test_global_rng_isolation(self):
        before = torch.get_rng_state().clone()

        torch.rand(100, generator=self.generator)

        self.assertTrue(
            torch.equal(before, torch.get_rng_state())
        )

    def test_generator_independence(self):
        second = create_augmentation_generator(42, "cpu")

        before = second.get_state().clone()

        torch.rand(100, generator=self.generator)

        self.assertTrue(
            torch.equal(before, second.get_state())
        )

    def test_invalid_seed(self):
        with self.assertRaises(ValueError):
            create_augmentation_generator(-1, "cpu")

    def test_unsupported_device(self):
        with self.assertRaises(ValueError):
            create_augmentation_generator(42, "meta")

    def test_cuda_unavailable(self):
        with patch(
            "torch.cuda.is_available",
            return_value=False,
        ):
            with self.assertRaises(RuntimeError):
                create_augmentation_generator(42, "cuda")


class RNGStateTests(ReproducibilityTestCase):

    def test_state_schema(self):
        state = capture_rng_state(self.generator)

        self.assertEqual(
            state["schema_version"],
            RNG_STATE_VERSION,
        )

    def test_cpu_only_state(self):
        state = capture_rng_state(self.generator)

        self.assertEqual(state["torch_cuda"], [])
        self.assertEqual(state["augmentation_device"], "cpu")

    def test_exact_restoration(self):
        state = capture_rng_state(self.generator)

        expected = self.generate()

        for _ in range(10):
            self.generate()

        restore_rng_state(state, self.generator)

        self.assert_values_equal(
            expected,
            self.generate(),
        )

    def test_repeated_restoration(self):
        state = capture_rng_state(self.generator)

        expected = self.generate()

        for _ in range(3):
            restore_rng_state(state, self.generator)

            self.assert_values_equal(
                expected,
                self.generate(),
            )

    def test_snapshot_independence(self):
        state = capture_rng_state(self.generator)

        saved_cpu = state["torch_cpu"].clone()
        saved_aug = state["augmentation"].clone()

        self.generate()

        self.assertTrue(
            torch.equal(saved_cpu, state["torch_cpu"])
        )

        self.assertTrue(
            torch.equal(saved_aug, state["augmentation"])
        )

    def test_checkpoint_roundtrip(self):
        state = capture_rng_state(self.generator)

        expected = self.generate()

        buffer = io.BytesIO()

        torch.save(state, buffer)
        buffer.seek(0)

        loaded = torch.load(
            buffer,
            map_location="cpu",
            weights_only=True,
        )

        restore_rng_state(loaded, self.generator)

        self.assert_values_equal(
            expected,
            self.generate(),
        )

    def test_invalid_capture_generator(self):
        with self.assertRaises(TypeError):
            capture_rng_state(None)

    def test_invalid_restore_generator(self):
        state = capture_rng_state(self.generator)

        with self.assertRaises(TypeError):
            restore_rng_state(state, None)

    def test_invalid_state_type(self):
        with self.assertRaises(TypeError):
            restore_rng_state([], self.generator)

    def test_missing_state_fields(self):
        state = capture_rng_state(self.generator)

        for key in state:
            with self.subTest(key=key):
                incomplete = dict(state)
                del incomplete[key]

                with self.assertRaises(ValueError):
                    restore_rng_state(
                        incomplete,
                        self.generator,
                    )

    def test_unknown_schema_version(self):
        state = capture_rng_state(self.generator)
        state["schema_version"] = 999

        with self.assertRaises(ValueError):
            restore_rng_state(state, self.generator)

    def test_boolean_schema_version(self):
        state = capture_rng_state(self.generator)
        state["schema_version"] = True

        with self.assertRaises(ValueError):
            restore_rng_state(state, self.generator)

    def test_device_mismatch(self):
        state = capture_rng_state(self.generator)
        state["augmentation_device"] = "cuda:0"

        with self.assertRaises(ValueError):
            restore_rng_state(state, self.generator)

    def test_invalid_cuda_collection(self):
        state = capture_rng_state(self.generator)
        state["torch_cuda"] = "invalid"

        with self.assertRaises(ValueError):
            restore_rng_state(state, self.generator)

    def test_saved_cuda_state_without_cuda(self):
        state = capture_rng_state(self.generator)

        state["torch_cuda"] = [
            torch.zeros(16, dtype=torch.uint8)
        ]

        with patch(
            "torch.cuda.is_available",
            return_value=False,
        ):
            with self.assertRaises(RuntimeError):
                restore_rng_state(state, self.generator)

    def test_cuda_device_count_mismatch(self):
        state = capture_rng_state(self.generator)

        state["torch_cuda"] = [
            torch.zeros(16, dtype=torch.uint8)
        ]

        with patch(
            "torch.cuda.is_available",
            return_value=True,
        ), patch(
            "torch.cuda.device_count",
            return_value=2,
        ):
            with self.assertRaises(ValueError):
                restore_rng_state(state, self.generator)

    def test_invalid_state_preserves_rng(self):
        state = capture_rng_state(self.generator)

        invalid = deepcopy(state)

        invalid["augmentation"] = torch.zeros(
            3,
            dtype=torch.uint8,
        )

        self.generate()

        before = capture_rng_state(self.generator)

        with self.assertRaises((RuntimeError, ValueError)):
            restore_rng_state(invalid, self.generator)

        after = capture_rng_state(self.generator)

        self.assertEqual(
            before["python"],
            after["python"],
        )

        self.assertEqual(
            before["numpy"],
            after["numpy"],
        )

        for key in ("torch_cpu", "augmentation"):
            self.assertTrue(
                torch.equal(before[key], after[key])
            )


if __name__ == "__main__":
    unittest.main()
