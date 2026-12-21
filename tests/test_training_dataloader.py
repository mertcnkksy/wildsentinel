"""Unit tests for reproducible training data loaders."""

import unittest

from pathlib import Path
from unittest.mock import patch

import torch

from torch.utils.data import (
    Dataset,
    DataLoader,
    SequentialSampler,
)

from wildsentinel.training.config import load_training_config

from wildsentinel.training.dataloader import (
    EpochRandomSampler,
    create_dataloader,
    create_training_loaders,
    set_training_epoch,
    seed_worker,
)


class SyntheticDataset(Dataset):
    """Small deterministic dataset independent of external files."""

    def __init__(
        self,
        cache_dir=None,
        split="train",
        image_shape=(3, 8, 8),
        verify_image_checksum=False,
    ):
        self.split = split
        self.image_shape = image_shape
        self.verify_image_checksum = verify_image_checksum

        self.size = {
            "train": 103,
            "val": 35,
            "test": 27,
        }[split]

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        image = torch.full(
            self.image_shape,
            index,
            dtype=torch.uint8,
        )

        return image, index % 2


class EpochRandomSamplerTests(unittest.TestCase):

    def setUp(self):
        self.dataset = SyntheticDataset()

    def test_sampler_length(self):
        sampler = EpochRandomSampler(self.dataset)

        self.assertEqual(len(sampler), 103)

    def test_all_indices_present(self):
        sampler = EpochRandomSampler(self.dataset)

        self.assertEqual(
            sorted(sampler),
            list(range(103)),
        )

    def test_no_duplicate_indices(self):
        sampler = EpochRandomSampler(self.dataset)

        indices = list(sampler)

        self.assertEqual(len(indices), len(set(indices)))

    def test_same_seed_same_order(self):
        first = EpochRandomSampler(self.dataset, seed=42)
        second = EpochRandomSampler(self.dataset, seed=42)

        self.assertEqual(list(first), list(second))

    def test_different_seed_different_order(self):
        first = EpochRandomSampler(self.dataset, seed=42)
        second = EpochRandomSampler(self.dataset, seed=43)

        self.assertNotEqual(list(first), list(second))

    def test_different_epoch_different_order(self):
        sampler = EpochRandomSampler(self.dataset)

        sampler.set_epoch(0)
        first = list(sampler)

        sampler.set_epoch(1)
        second = list(sampler)

        self.assertNotEqual(first, second)

    def test_repeated_epoch_same_order(self):
        sampler = EpochRandomSampler(self.dataset)

        sampler.set_epoch(5)
        first = list(sampler)

        sampler.set_epoch(8)
        sampler.set_epoch(5)

        self.assertEqual(first, list(sampler))

    def test_resume_epoch_order(self):
        original = EpochRandomSampler(self.dataset, seed=42)

        for epoch in range(13):
            original.set_epoch(epoch)
            expected = list(original)

        resumed = EpochRandomSampler(self.dataset, seed=42)
        resumed.set_epoch(12)

        self.assertEqual(expected, list(resumed))

    def test_invalid_seed(self):
        for seed in (-1, True, 1.5, None):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    EpochRandomSampler(self.dataset, seed=seed)

    def test_invalid_epoch(self):
        sampler = EpochRandomSampler(self.dataset)

        for epoch in (-1, True, 1.5, None):
            with self.subTest(epoch=epoch):
                with self.assertRaises(ValueError):
                    sampler.set_epoch(epoch)

    def test_empty_dataset(self):
        self.dataset.size = 0

        with self.assertRaises(ValueError):
            EpochRandomSampler(self.dataset)

    def test_global_rng_preserved(self):
        before = torch.get_rng_state().clone()

        sampler = EpochRandomSampler(self.dataset)
        list(sampler)

        after = torch.get_rng_state()

        self.assertTrue(torch.equal(before, after))


class TrainingDataLoaderTests(unittest.TestCase):

    def setUp(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "training.json"
        )

        self.config = load_training_config(path)

        self.config["training"]["device"] = "cpu"
        self.config["training"]["mixed_precision"] = False

        self.config["dataset"]["width"] = 8
        self.config["dataset"]["height"] = 8

        settings = self.config["dataloader"]

        settings["batch_size"] = 16
        settings["num_workers"] = 0
        settings["persistent_workers"] = False

        patcher = patch(
            "wildsentinel.training.dataloader.CachedImageDataset",
            SyntheticDataset,
        )

        patcher.start()
        self.addCleanup(patcher.stop)

    def collect_indices(self, loader):
        indices = []

        for images, labels in loader:
            batch_indices = images[:, 0, 0, 0].long()

            self.assertTrue(
                torch.equal(batch_indices % 2, labels)
            )

            indices.extend(batch_indices.tolist())

        return indices

    def test_loader_type(self):
        loader = create_dataloader(self.config, "train")

        self.assertIsInstance(loader, DataLoader)

    def test_train_sampler(self):
        loader = create_dataloader(self.config, "train")

        self.assertIsInstance(loader.sampler, EpochRandomSampler)

    def test_validation_sampler(self):
        loader = create_dataloader(self.config, "val")

        self.assertIsInstance(loader.sampler, SequentialSampler)

    def test_test_sampler(self):
        loader = create_dataloader(self.config, "test")

        self.assertIsInstance(loader.sampler, SequentialSampler)

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            create_dataloader(self.config, "unknown")

    def test_batch_count(self):
        loader = create_dataloader(self.config, "train")

        self.assertEqual(len(loader), 7)

    def test_batch_shape(self):
        loader = create_dataloader(self.config, "train")

        images, labels = next(iter(loader))

        self.assertEqual(tuple(images.shape), (16, 3, 8, 8))
        self.assertEqual(tuple(labels.shape), (16,))

    def test_batch_dtypes(self):
        loader = create_dataloader(self.config, "train")

        images, labels = next(iter(loader))

        self.assertEqual(images.dtype, torch.uint8)
        self.assertEqual(labels.dtype, torch.int64)

    def test_last_batch_preserved(self):
        loader = create_dataloader(self.config, "train")

        batches = list(loader)

        self.assertEqual(len(batches[-1][0]), 7)

    def test_training_drop_last(self):
        self.config["dataloader"]["drop_last"] = True

        loader = create_dataloader(self.config, "train")

        self.assertEqual(len(loader), 6)
        self.assertEqual(len(self.collect_indices(loader)), 96)

    def test_validation_never_drops_samples(self):
        self.config["dataloader"]["drop_last"] = True

        loader = create_dataloader(self.config, "val")

        self.assertFalse(loader.drop_last)

        self.assertEqual(
            self.collect_indices(loader),
            list(range(35)),
        )

    def test_test_never_drops_samples(self):
        self.config["dataloader"]["drop_last"] = True

        loader = create_dataloader(self.config, "test")

        self.assertFalse(loader.drop_last)

        self.assertEqual(
            self.collect_indices(loader),
            list(range(27)),
        )

    def test_zero_workers(self):
        loader = create_dataloader(self.config, "train")

        self.assertEqual(loader.num_workers, 0)
        self.assertIsNone(loader.prefetch_factor)
        self.assertFalse(loader.persistent_workers)

    def test_cpu_pin_memory_disabled(self):
        loader = create_dataloader(self.config, "train")

        self.assertFalse(loader.pin_memory)

    def test_shuffle_disabled(self):
        self.config["dataloader"]["shuffle_train"] = False

        loader = create_dataloader(self.config, "train")

        self.assertIsInstance(loader.sampler, SequentialSampler)

        self.assertEqual(
            self.collect_indices(loader),
            list(range(103)),
        )

    def test_complete_training_epoch(self):
        loader = create_dataloader(self.config, "train")

        indices = self.collect_indices(loader)

        self.assertEqual(sorted(indices), list(range(103)))
        self.assertEqual(len(set(indices)), 103)

    def test_repeatable_training_epoch(self):
        loader = create_dataloader(self.config, "train")

        set_training_epoch(loader, 4)
        first = self.collect_indices(loader)

        set_training_epoch(loader, 4)
        second = self.collect_indices(loader)

        self.assertEqual(first, second)

    def test_epoch_change(self):
        loader = create_dataloader(self.config, "train")

        set_training_epoch(loader, 0)
        first = self.collect_indices(loader)

        set_training_epoch(loader, 1)
        second = self.collect_indices(loader)

        self.assertNotEqual(first, second)

    def test_invalid_training_epoch(self):
        loader = create_dataloader(self.config, "train")

        with self.assertRaises(ValueError):
            set_training_epoch(loader, -1)

    def test_validation_order_preserved(self):
        loader = create_dataloader(self.config, "val")

        set_training_epoch(loader, 10)

        self.assertEqual(
            self.collect_indices(loader),
            list(range(35)),
        )

    def test_checksum_option_forwarded(self):
        loader = create_dataloader(
            self.config,
            "train",
            verify_image_checksum=True,
        )

        self.assertTrue(loader.dataset.verify_image_checksum)

    def test_training_loader_pair(self):
        train, validation = create_training_loaders(
            self.config
        )

        self.assertEqual(train.dataset.split, "train")
        self.assertEqual(validation.dataset.split, "val")
        self.assertEqual(len(train.dataset), 103)
        self.assertEqual(len(validation.dataset), 35)

    def test_multiple_workers(self):
        self.config["dataloader"]["num_workers"] = 2

        loader = create_dataloader(self.config, "train")

        indices = self.collect_indices(loader)

        self.assertEqual(sorted(indices), list(range(103)))

    def test_worker_count_preserves_order(self):
        single = create_dataloader(self.config, "train")

        set_training_epoch(single, 3)
        expected = self.collect_indices(single)

        self.config["dataloader"]["num_workers"] = 2

        parallel = create_dataloader(self.config, "train")

        set_training_epoch(parallel, 3)
        actual = self.collect_indices(parallel)

        self.assertEqual(expected, actual)

    def test_persistent_workers(self):
        self.config["dataloader"]["num_workers"] = 2
        self.config["dataloader"]["persistent_workers"] = True

        loader = create_dataloader(self.config, "train")

        self.assertTrue(loader.persistent_workers)

        set_training_epoch(loader, 0)
        first = self.collect_indices(loader)

        set_training_epoch(loader, 1)
        second = self.collect_indices(loader)

        self.assertNotEqual(first, second)
        self.assertEqual(sorted(first), sorted(second))

    def test_worker_seed_initialization(self):
        with (
            patch("torch.initial_seed", return_value=42),
            patch("random.seed") as python_seed,
            patch("numpy.random.seed") as numpy_seed,
            patch("torch.set_num_threads") as threads,
        ):
            seed_worker(0)

            python_seed.assert_called_once_with(42)
            numpy_seed.assert_called_once_with(42)
            threads.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
