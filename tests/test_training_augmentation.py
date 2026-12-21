"""Unit tests for batched training image transformations."""

import unittest

import torch
from torchvision.transforms import functional as F

from wildsentinel.training.augmentation import BatchImageTransform


class AugmentationTestCase(unittest.TestCase):

    def setUp(self):
        self.config = {
            "enabled": True,
            "horizontal_flip_probability": 0.5,
            "brightness": 0.05,
            "contrast": 0.05,
            "saturation": 0.10,
        }

        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

        self.images = torch.randint(
            0,
            256,
            (8, 3, 24, 32),
            dtype=torch.uint8,
            generator=self.generator(),
        )

        self.transform = self.create()

    @staticmethod
    def generator(seed=42):
        return torch.Generator().manual_seed(seed)

    def create(self, **changes):
        return BatchImageTransform(
            {**self.config, **changes},
            self.mean,
            self.std,
        )

    def apply(self, split="train", seed=42):
        return self.transform(
            self.images,
            split=split,
            generator=self.generator(seed),
        )

    def reference(self):
        return F.normalize(
            self.images.float() / 255.0,
            self.mean,
            self.std,
        )


class TestConfiguration(AugmentationTestCase):

    def test_mean_buffer(self):
        self.assertEqual(
            self.transform.mean.shape,
            (1, 3, 1, 1),
        )

    def test_std_buffer(self):
        self.assertEqual(
            self.transform.std.shape,
            (1, 3, 1, 1),
        )

    def test_registered_buffers(self):
        buffers = dict(self.transform.named_buffers())
        self.assertIn("mean", buffers)
        self.assertIn("std", buffers)

    def test_no_trainable_parameters(self):
        self.assertEqual(
            sum(p.numel() for p in self.transform.parameters()),
            0,
        )

    def test_invalid_enabled(self):
        for value in (0, 1, "true", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.create(enabled=value)

    def test_invalid_strengths(self):
        for key in (
            "horizontal_flip_probability",
            "brightness",
            "contrast",
            "saturation",
        ):
            for value in (
                -0.01,
                1.01,
                True,
                False,
                None,
                "0.1",
                float("nan"),
                float("inf"),
                float("-inf"),
            ):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        self.create(**{key: value})

    def test_zero_strengths(self):
        transform = self.create(
            horizontal_flip_probability=0,
            brightness=0,
            contrast=0,
            saturation=0,
        )

        result = transform(self.images, split="train")

        torch.testing.assert_close(result, self.reference())

    def test_maximum_strengths(self):
        transform = self.create(
            horizontal_flip_probability=1,
            brightness=1,
            contrast=1,
            saturation=1,
        )

        result = transform(
            self.images,
            split="train",
            generator=self.generator(),
        )

        self.assertTrue(torch.isfinite(result).all().item())

    def test_invalid_mean_length(self):
        with self.assertRaises(ValueError):
            BatchImageTransform(
                self.config, [0.4, 0.5], self.std
            )

    def test_invalid_std_length(self):
        with self.assertRaises(ValueError):
            BatchImageTransform(
                self.config, self.mean, [0.2, 0.3]
            )

    def test_invalid_mean_values(self):
        for value in (-1, 1.1, True, float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BatchImageTransform(
                        self.config,
                        [value, 0.5, 0.5],
                        self.std,
                    )

    def test_invalid_std_values(self):
        for value in (0, -1, True, float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BatchImageTransform(
                        self.config,
                        self.mean,
                        [value, 0.2, 0.2],
                    )


class TestInputValidation(AugmentationTestCase):

    def test_invalid_split(self):
        for split in ("training", "validation", "", None):
            with self.subTest(split=split):
                with self.assertRaises(ValueError):
                    self.transform(self.images, split=split)

    def test_invalid_input_type(self):
        with self.assertRaises(TypeError):
            self.transform([], split="train")

    def test_float_input(self):
        with self.assertRaises(TypeError):
            self.transform(self.images.float(), split="train")

    def test_integer_input(self):
        with self.assertRaises(TypeError):
            self.transform(self.images.long(), split="train")

    def test_missing_batch_dimension(self):
        with self.assertRaises(ValueError):
            self.transform(self.images[0], split="train")

    def test_invalid_channels(self):
        for channels in (1, 2, 4):
            with self.subTest(channels=channels):
                images = torch.zeros(
                    (2, channels, 8, 8),
                    dtype=torch.uint8,
                )

                with self.assertRaises(ValueError):
                    self.transform(images, split="train")

    def test_empty_batch(self):
        with self.assertRaises(ValueError):
            self.transform(self.images[:0], split="train")

    def test_empty_spatial_dimension(self):
        with self.assertRaises(ValueError):
            self.transform(
                self.images[:, :, :0, :],
                split="train",
            )


class TestTransformation(AugmentationTestCase):

    def test_output_shape(self):
        self.assertEqual(
            self.apply().shape,
            self.images.shape,
        )

    def test_output_dtype(self):
        self.assertEqual(
            self.apply().dtype,
            torch.float32,
        )

    def test_cpu_device(self):
        self.assertEqual(self.apply().device.type, "cpu")

    def test_finite_output(self):
        self.assertTrue(
            torch.isfinite(self.apply()).all().item()
        )

    def test_original_preserved(self):
        original = self.images.clone()

        for split in ("train", "val", "test"):
            self.apply(split)

        self.assertTrue(torch.equal(original, self.images))

    def test_no_shared_storage(self):
        result = self.apply()

        self.assertNotEqual(
            result.data_ptr(),
            self.images.data_ptr(),
        )

    def test_no_gradients(self):
        self.assertFalse(self.apply().requires_grad)

    def test_single_image(self):
        result = self.transform(
            self.images[:1],
            split="train",
            generator=self.generator(),
        )

        self.assertEqual(result.shape, (1, 3, 24, 32))

    def test_non_contiguous_input(self):
        images = self.images.transpose(2, 3)

        self.assertFalse(images.is_contiguous())

        result = self.transform(
            images,
            split="train",
            generator=self.generator(),
        )

        self.assertEqual(result.shape, images.shape)

    def test_black_images(self):
        self.images.zero_()

        torch.testing.assert_close(
            self.apply(),
            self.reference(),
        )

    def test_white_images(self):
        self.images.fill_(255)

        result = self.apply()

        self.assertTrue(torch.isfinite(result).all().item())

    def test_normalized_range(self):
        result = self.apply()

        pixels = (
            result * self.transform.std
            + self.transform.mean
        )

        self.assertGreaterEqual(pixels.min().item(), -1e-6)
        self.assertLessEqual(pixels.max().item(), 1.000001)


class TestSplitIsolation(AugmentationTestCase):

    def test_validation_normalization(self):
        torch.testing.assert_close(
            self.apply("val"),
            self.reference(),
        )

    def test_test_normalization(self):
        torch.testing.assert_close(
            self.apply("test"),
            self.reference(),
        )

    def test_validation_test_equality(self):
        self.assertTrue(
            torch.equal(self.apply("val"), self.apply("test"))
        )

    def test_training_augmentation(self):
        self.assertFalse(
            torch.equal(self.apply("train"), self.apply("val"))
        )

    def test_disabled_augmentation(self):
        transform = self.create(enabled=False)

        result = transform(self.images, split="train")

        torch.testing.assert_close(result, self.reference())

    def test_validation_rng_preserved(self):
        generator = self.generator()
        state = generator.get_state().clone()

        self.transform(
            self.images,
            split="val",
            generator=generator,
        )

        self.assertTrue(torch.equal(state, generator.get_state()))

    def test_test_rng_preserved(self):
        generator = self.generator()
        state = generator.get_state().clone()

        self.transform(
            self.images,
            split="test",
            generator=generator,
        )

        self.assertTrue(torch.equal(state, generator.get_state()))


class TestReproducibility(AugmentationTestCase):

    def test_same_seed(self):
        self.assertTrue(
            torch.equal(self.apply(seed=42), self.apply(seed=42))
        )

    def test_different_seeds(self):
        self.assertFalse(
            torch.equal(self.apply(seed=42), self.apply(seed=43))
        )

    def test_generator_advances(self):
        generator = self.generator()
        state = generator.get_state().clone()

        self.transform(
            self.images,
            split="train",
            generator=generator,
        )

        self.assertFalse(torch.equal(state, generator.get_state()))

    def test_generator_restore(self):
        generator = self.generator()

        self.transform(
            self.images,
            split="train",
            generator=generator,
        )

        state = generator.get_state().clone()

        expected = self.transform(
            self.images,
            split="train",
            generator=generator,
        )

        restored = self.generator()
        restored.set_state(state)

        actual = self.transform(
            self.images,
            split="train",
            generator=restored,
        )

        self.assertTrue(torch.equal(actual, expected))

    def test_global_rng_isolation(self):
        state = torch.get_rng_state().clone()

        self.apply()

        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_independent_image_transforms(self):
        images = self.images[:1].repeat(8, 1, 1, 1)

        result = self.transform(
            images,
            split="train",
            generator=self.generator(),
        )

        self.assertGreater(
            torch.unique(result.flatten(1), dim=0).shape[0],
            1,
        )


class TestTorchvisionEquivalence(AugmentationTestCase):

    def test_full_horizontal_flip(self):
        transform = self.create(
            horizontal_flip_probability=1.0,
            brightness=0,
            contrast=0,
            saturation=0,
        )

        actual = transform(self.images, split="train")
        expected = F.hflip(self.reference())

        torch.testing.assert_close(actual, expected)

    def test_combined_reference(self):
        count = len(self.images)

        for seed in (0, 42, 123, 2026, 9999):
            with self.subTest(seed=seed):
                generator = self.generator(seed)

                flags = torch.rand(
                    (count, 1, 1, 1),
                    generator=generator,
                ) < 0.5

                def factors(strength):
                    return torch.empty(
                        (count, 1, 1, 1)
                    ).uniform_(
                        1 - strength,
                        1 + strength,
                        generator=generator,
                    ).flatten().tolist()

                brightness = factors(0.05)
                contrast = factors(0.05)
                saturation = factors(0.10)

                expected = []

                for index, image in enumerate(self.images):
                    image = image.float() / 255.0

                    if flags[index].item():
                        image = F.hflip(image)

                    image = F.adjust_brightness(
                        image, brightness[index]
                    )
                    image = F.adjust_contrast(
                        image, contrast[index]
                    )
                    image = F.adjust_saturation(
                        image, saturation[index]
                    )

                    expected.append(
                        F.normalize(image, self.mean, self.std)
                    )

                torch.testing.assert_close(
                    self.apply(seed=seed),
                    torch.stack(expected),
                    atol=1e-5,
                    rtol=0.0,
                )


if __name__ == "__main__":
    unittest.main()
