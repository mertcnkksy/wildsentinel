"""Reproducibility utilities for WildSentinel training."""

import os
import random

import numpy as np
import torch


RNG_STATE_VERSION = 1

CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def validate_seed(seed: int) -> None:
    """Validate a nonnegative 64-bit random seed."""

    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError(
            "Seed must be an integer in [0, 2**64)"
        )


def configure_reproducibility(
    seed: int,
    deterministic: bool = True,
) -> None:
    """Configure process-wide RNGs and PyTorch determinism."""

    validate_seed(seed)

    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a boolean")

    if deterministic:
        current = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

        if current not in (":4096:8", ":16:8"):
            if torch.cuda.is_initialized():
                raise RuntimeError(
                    "Configure cuBLAS before CUDA initialization"
                )

            os.environ["CUBLAS_WORKSPACE_CONFIG"] = (
                CUBLAS_WORKSPACE_CONFIG
            )

    random.seed(seed)

    np.random.seed(seed % (2**32))

    torch.manual_seed(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic

    torch.use_deterministic_algorithms(
        deterministic
    )


def create_augmentation_generator(
    seed: int,
    device: str | torch.device,
) -> torch.Generator:
    """Create an independent augmentation RNG."""

    validate_seed(seed)

    target = torch.device(device)

    if target.type not in ("cpu", "cuda"):
        raise ValueError(
            "Expected a CPU or CUDA device"
        )

    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    generator = torch.Generator(device=target)

    generator.manual_seed(seed)

    return generator


def capture_rng_state(
    augmentation_generator: torch.Generator,
) -> dict:
    """Capture global and augmentation RNG states."""

    if not isinstance(augmentation_generator, torch.Generator):
        raise TypeError("Expected a torch.Generator")

    numpy_state = np.random.get_state()

    cuda_states = []

    if torch.cuda.is_initialized():
        cuda_states = [
            state.clone()
            for state in torch.cuda.get_rng_state_all()
        ]

    return {
        "schema_version": RNG_STATE_VERSION,
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": cuda_states,
        "augmentation": (
            augmentation_generator.get_state().clone()
        ),
        "augmentation_device": str(
            augmentation_generator.device
        ),
    }


def restore_rng_state(
    state: dict,
    augmentation_generator: torch.Generator,
) -> None:
    """Restore RNG states captured in the same environment."""

    if not isinstance(state, dict):
        raise TypeError("RNG state must be a dictionary")

    if not isinstance(augmentation_generator, torch.Generator):
        raise TypeError("Expected a torch.Generator")

    required = {
        "schema_version",
        "python",
        "numpy",
        "torch_cpu",
        "torch_cuda",
        "augmentation",
        "augmentation_device",
    }

    if not required.issubset(state):
        raise ValueError("Incomplete RNG state")

    if (
        type(state["schema_version"]) is not int
        or state["schema_version"] != RNG_STATE_VERSION
    ):
        raise ValueError("Unsupported RNG state version")

    if state["augmentation_device"] != str(
        augmentation_generator.device
    ):
        raise ValueError("Augmentation device mismatch")

    cuda_states = state["torch_cuda"]

    if not isinstance(cuda_states, list):
        raise ValueError("Invalid CUDA RNG state collection")

    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Saved CUDA RNG states require CUDA"
            )

        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError("CUDA device count mismatch")

    elif torch.cuda.is_initialized():
        raise ValueError(
            "Missing RNG states for initialized CUDA devices"
        )

    numpy_state = state["numpy"]

    numpy_tuple = (
        numpy_state["algorithm"],
        np.asarray(
            numpy_state["keys"],
            dtype=np.uint32,
        ),
        numpy_state["position"],
        numpy_state["has_gauss"],
        numpy_state["cached_gaussian"],
    )

    # Validate states before modifying global generators.
    random.Random().setstate(state["python"])

    np.random.RandomState().set_state(numpy_tuple)

    torch.Generator(device="cpu").set_state(
        state["torch_cpu"].cpu()
    )

    torch.Generator(
        device=augmentation_generator.device
    ).set_state(
        state["augmentation"].cpu()
    )

    for index, cuda_state in enumerate(cuda_states):
        torch.Generator(
            device=f"cuda:{index}"
        ).set_state(cuda_state.cpu())

    random.setstate(state["python"])

    np.random.set_state(numpy_tuple)

    torch.set_rng_state(state["torch_cpu"].cpu())

    if cuda_states:
        torch.cuda.set_rng_state_all(
            [item.cpu() for item in cuda_states]
        )

    augmentation_generator.set_state(
        state["augmentation"].cpu()
    )
