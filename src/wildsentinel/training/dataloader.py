"""Reproducible data loading for WildSentinel training."""

import random

from collections.abc import Iterator

import numpy as np
import torch

from torch.utils.data import DataLoader, Sampler

from wildsentinel.training.config import (
    SPECIES_TASK,
    validate_training_config,
)
from wildsentinel.training.dataset import CachedImageDataset


def seed_worker(worker_id: int) -> None:
    """Initialize Python and NumPy RNGs for each worker."""

    worker_seed = torch.initial_seed() % (2**32)

    random.seed(worker_seed)
    np.random.seed(worker_seed)

    torch.set_num_threads(1)


class EpochRandomSampler(Sampler[int]):
    """Generate reproducible sample permutations per epoch."""

    def __init__(
        self,
        dataset: CachedImageDataset,
        seed: int = 42,
    ) -> None:

        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")

        if len(dataset) == 0:
            raise ValueError("Dataset cannot be empty")

        self.dataset = dataset
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the current zero-based training epoch."""

        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")

        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()

        generator.manual_seed(
            (self.seed + self.epoch) % (2**64)
        )

        indices = torch.randperm(
            len(self.dataset),
            generator=generator,
        )

        return iter(indices.tolist())

    def __len__(self) -> int:
        return len(self.dataset)


def create_dataloader(
    config: dict,
    split: str,
    verify_image_checksum: bool = False,
) -> DataLoader:
    """Create a DataLoader for a single dataset split."""

    validate_training_config(config)

    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid dataset split: {split}")

    dataset_config = config["dataset"]
    loader_config = config["dataloader"]

    seed = config["experiment"]["seed"]

    image_shape = (
        dataset_config["channels"],
        dataset_config["height"],
        dataset_config["width"],
    )

    options = {}

    if config["experiment"]["task"] == SPECIES_TASK:
        options["class_names"] = dataset_config["class_names"]

    dataset = CachedImageDataset(
        cache_dir=dataset_config["cache_dir"],
        split=split,
        image_shape=image_shape,
        verify_image_checksum=verify_image_checksum,
        **options,
    )

    is_training = split == "train"

    workers = loader_config["num_workers"]

    generator = torch.Generator()
    generator.manual_seed(seed % (2**64))

    sampler = None

    if is_training and loader_config["shuffle_train"]:
        sampler = EpochRandomSampler(
            dataset,
            seed=seed,
        )

    use_cuda = config["training"]["device"] == "cuda"

    kwargs = {
        "dataset": dataset,
        "batch_size": loader_config["batch_size"],
        "shuffle": False,
        "sampler": sampler,
        "num_workers": workers,
        "pin_memory": (
            loader_config["pin_memory"]
            and use_cuda
        ),
        "drop_last": (
            loader_config["drop_last"]
            if is_training else False
        ),
        "generator": generator,
    }

    if workers > 0:
        kwargs.update({
            "worker_init_fn": seed_worker,
            "persistent_workers": (
                loader_config["persistent_workers"]
            ),
            "prefetch_factor": (
                loader_config["prefetch_factor"]
            ),
        })

    return DataLoader(**kwargs)


def create_training_loaders(
    config: dict,
    verify_image_checksum: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation loaders."""

    train_loader = create_dataloader(
        config,
        split="train",
        verify_image_checksum=verify_image_checksum,
    )

    validation_loader = create_dataloader(
        config,
        split="val",
        verify_image_checksum=verify_image_checksum,
    )

    return train_loader, validation_loader


def set_training_epoch(
    loader: DataLoader,
    epoch: int,
) -> None:
    """Set the deterministic sample order for an epoch."""

    if type(epoch) is not int or epoch < 0:
        raise ValueError("Epoch must be a nonnegative integer")

    if isinstance(loader.sampler, EpochRandomSampler):
        loader.sampler.set_epoch(epoch)
