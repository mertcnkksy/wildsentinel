"""Batched image augmentation and normalization for WildSentinel."""

import math

import torch
from torch import Tensor, nn


class BatchImageTransform(nn.Module):
    """Apply independent image transformations on CPU or CUDA."""

    def __init__(
        self,
        augmentation: dict,
        mean: list[float],
        std: list[float],
    ) -> None:
        super().__init__()

        if type(augmentation["enabled"]) is not bool:
            raise ValueError("Invalid augmentation enabled flag")

        self.enabled = augmentation["enabled"]

        self.flip_probability = self._validate_value(
            augmentation["horizontal_flip_probability"],
            "horizontal_flip_probability",
        )

        self.brightness = self._validate_value(
            augmentation["brightness"],
            "brightness",
        )

        self.contrast = self._validate_value(
            augmentation["contrast"],
            "contrast",
        )

        self.saturation = self._validate_value(
            augmentation["saturation"],
            "saturation",
        )

        self._validate_normalization(mean, std)

        self.register_buffer(
            "mean",
            torch.tensor(
                mean,
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                std,
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
        )

    @staticmethod
    def _validate_value(value: float, name: str) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(f"Invalid {name}: {value}")

        return float(value)

    @staticmethod
    def _validate_normalization(
        mean: list[float],
        std: list[float],
    ) -> None:
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("Expected three RGB normalization values")

        for value in mean:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError("Invalid normalization mean")

        for value in std:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError("Invalid normalization std")

    @staticmethod
    def _grayscale(images: Tensor) -> Tensor:
        red, green, blue = images.unbind(dim=1)

        gray = (
            0.2989 * red
            + 0.5870 * green
            + 0.1140 * blue
        )

        return gray.unsqueeze(1)

    @staticmethod
    def _random_factor(
        images: Tensor,
        strength: float,
        generator: torch.Generator | None,
    ) -> Tensor:
        return torch.empty(
            (images.shape[0], 1, 1, 1),
            device=images.device,
            dtype=torch.float32,
        ).uniform_(
            1.0 - strength,
            1.0 + strength,
            generator=generator,
        )

    def _horizontal_flip(
        self,
        images: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        if self.flip_probability == 0.0:
            return images

        if self.flip_probability == 1.0:
            return images.flip(-1)

        mask = torch.rand(
            (images.shape[0], 1, 1, 1),
            device=images.device,
            dtype=torch.float32,
            generator=generator,
        ) < self.flip_probability

        return torch.where(
            mask,
            images.flip(-1),
            images,
        )

    def _adjust_brightness(
        self,
        images: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        if self.brightness == 0.0:
            return images

        factor = self._random_factor(
            images,
            self.brightness,
            generator,
        )

        return (images * factor).clamp_(0.0, 1.0)

    def _adjust_contrast(
        self,
        images: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        if self.contrast == 0.0:
            return images

        factor = self._random_factor(
            images,
            self.contrast,
            generator,
        )

        mean = self._grayscale(images).mean(
            dim=(2, 3),
            keepdim=True,
        )

        return (
            factor * images
            + (1.0 - factor) * mean
        ).clamp_(0.0, 1.0)

    def _adjust_saturation(
        self,
        images: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        if self.saturation == 0.0:
            return images

        factor = self._random_factor(
            images,
            self.saturation,
            generator,
        )

        gray = self._grayscale(images)

        return (
            factor * images
            + (1.0 - factor) * gray
        ).clamp_(0.0, 1.0)

    @torch.no_grad()
    def forward(
        self,
        images: Tensor,
        *,
        split: str,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Transform a uint8 NCHW batch into normalized float32."""

        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        if not isinstance(images, Tensor):
            raise TypeError("Expected a torch.Tensor")

        if images.dtype != torch.uint8:
            raise TypeError("Expected uint8 input images")

        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected shape (N, 3, H, W)")

        if images.numel() == 0:
            raise ValueError("Empty image batch")

        if images.device != self.mean.device:
            raise ValueError(
                "Images and transform must use the same device"
            )

        with torch.autocast(
            device_type=images.device.type,
            enabled=False,
        ):
            result = images.to(
                dtype=torch.float32
            ).div_(255.0)

            if split == "train" and self.enabled:
                result = self._horizontal_flip(
                    result, generator
                )

                result = self._adjust_brightness(
                    result, generator
                )

                result = self._adjust_contrast(
                    result, generator
                )

                result = self._adjust_saturation(
                    result, generator
                )

            result.sub_(self.mean).div_(self.std)

        return result
