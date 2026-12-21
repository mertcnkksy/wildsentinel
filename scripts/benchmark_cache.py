"""Benchmark original JPEG and memory-mapped image loading."""

import csv
import gc
import random
import statistics
import time

from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import pil_to_tensor

from wildsentinel.data.preprocessing import remove_info_strip


class JPEGDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = Path("data/images") / record["file_name"]

        with Image.open(path) as source:
            image = remove_info_strip(source).convert("RGB")

            image = ImageOps.pad(
                image,
                (320, 224),
                method=Image.Resampling.LANCZOS,
                color="black",
            )

            tensor = pil_to_tensor(image)

        return tensor, int(record["label"] != "empty")


class CachedDataset(Dataset):

    def __init__(self, records, path):
        self.records = records
        self.path = path
        self.images = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self.images is None:
            self.images = np.load(
                self.path,
                mmap_mode="r",
                allow_pickle=False,
            )

        tensor = torch.from_numpy(self.images[index].copy())
        label = int(self.records[index]["label"] != "empty")

        return tensor, label


def benchmark(dataset, workers, order, expected_animals):
    loader = DataLoader(
        dataset,
        batch_size=64,
        sampler=order,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )

    times = []

    for repeat in range(4):
        total = 0
        animals = 0

        start = time.perf_counter()

        for images, labels in loader:
            assert images.shape[1:] == (3, 224, 320)
            assert images.dtype == torch.uint8

            total += images.shape[0]
            animals += labels.sum().item()

        elapsed = time.perf_counter() - start

        assert total == len(dataset)
        assert animals == expected_animals

        if repeat > 0:
            times.append(elapsed)

        name = "Warmup" if repeat == 0 else f"Run {repeat}"

        print(
            f"  {name} | {elapsed:.4f} s | "
            f"{total / elapsed:.2f} img/s",
            flush=True,
        )

    del loader
    gc.collect()

    median = statistics.median(times)

    return {
        "workers": workers,
        "median_seconds": round(median, 6),
        "images_per_second": round(len(dataset) / median, 2),
        "std_seconds": round(statistics.stdev(times), 6),
    }


def main():
    torch.set_num_threads(1)

    root = Path("data/analysis/cache_pilot")

    with (root / "records.csv").open(
        encoding="utf-8"
    ) as file:
        records = list(csv.DictReader(file))

    assert len(records) == 1024

    expected_animals = sum(
        r["label"] != "empty" for r in records
    )

    order = list(range(len(records)))
    random.Random(42).shuffle(order)

    results = []

    print("=== JPEG VS MEMORY-MAPPED CACHE ===")
    print("Images:", len(records))
    print("Animals:", expected_animals)
    print("Batch size: 64")
    print("Resolution: 320x224")
    print("Measured runs: 3")

    print("\n=== ORIGINAL JPEG | 12 WORKERS ===")

    baseline = benchmark(
        JPEGDataset(records), 12, order, expected_animals
    )

    baseline["source"] = "JPEG"
    results.append(baseline)

    for workers in [0, 2, 4, 8, 12]:
        print(
            f"\n=== MEMORY-MAPPED | {workers} WORKERS ===",
            flush=True,
        )

        dataset = CachedDataset(records, root / "images.npy")

        result = benchmark(
            dataset, workers, order, expected_animals
        )

        result["source"] = "MEMMAP"
        results.append(result)

        del dataset
        gc.collect()

    print("\n=== FINAL BENCHMARK RESULTS ===")

    print(
        f"{'Source':10}"
        f"{'Workers':>9}"
        f"{'Time(s)':>12}"
        f"{'Img/s':>12}"
        f"{'Speedup':>12}"
    )

    for result in results:
        speedup = (
            result["images_per_second"]
            / baseline["images_per_second"]
        )

        print(
            f"{result['source']:10}"
            f"{result['workers']:9}"
            f"{result['median_seconds']:12.4f}"
            f"{result['images_per_second']:12.2f}"
            f"{speedup:11.2f}x"
        )

    best = max(
        results[1:],
        key=lambda r: r["images_per_second"],
    )

    speedup = (
        best["images_per_second"]
        / baseline["images_per_second"]
    )

    print("\n=== BEST CACHE CONFIGURATION ===")
    print("Workers:", best["workers"])
    print("Images/s:", best["images_per_second"])
    print(f"Speedup: {speedup:.2f}x")
    print(f"Loading time reduction: {(1 - 1/speedup)*100:.2f}%")

    output = Path("data/analysis/cache_benchmark.csv")

    with output.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    print("Saved:", output)
    print("\nBENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
