# Performance Benchmarks

## 1. Objective

This document presents experimental measurements collected
during the development of the WildSentinel data pipeline.

The experiments investigate image similarity, parallel
preprocessing, storage efficiency, data loading throughput
and GPU training performance.

The results informed the initial training configuration
for the empty-frame classification model.

## 2. Experimental Environment

### 2.1 Hardware

| Component | Specification |
|-----------|---------------|
| CPU | Intel Core i5-13500H |
| Physical cores | 12 |
| Logical processors | 16 |
| Available system RAM capacity | 14 GiB |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| GPU memory reported by PyTorch | 5,772.81 MiB |
| GPU power limit reported by NVIDIA SMI | 70 W |
| Compute capability | 8.9 |
| Storage | NVMe SSD |
| Architecture | x86-64 |

### 2.2 Software

| Component | Version |
|-----------|---------|
| Operating system | Ubuntu Linux |
| Python | 3.12.16 |
| PyTorch | 2.13.0+cu132 |
| Torchvision | 0.28.0+cu132 |
| CUDA runtime reported by PyTorch | 13.2 |
| NumPy | 2.5.5 |
| Pillow | 13.0.0 |
| NVIDIA driver | 595.112.07 |

All GPU training measurements were collected on the
development laptop.

Raspberry Pi 5 inference measurements will be documented
separately.

## 3. Perceptual Image Hashing

### 3.1 Objective

Camera-trap images frequently contain similar backgrounds
across different observations.

A perceptual hashing experiment investigated visually
similar images carrying different binary labels.

The analysis was restricted to the training partition.

### 3.2 Configuration

| Parameter | Value |
|-----------|-------|
| Algorithm | Difference hash (dHash) |
| Hash length | 64 bits |
| Distance metric | Hamming distance |
| Camera information strip removal | Enabled |
| Comparison scope | Same camera |
| Label comparison | Empty versus animal |
| Automatic removal | Disabled |
| Storage | SQLite |
| Processing workers | 8 |
| Batch size | 100 |

### 3.3 Parallel Processing Benchmark

An initial experiment compared serial and parallel
hash extraction using 100 images.

| Method | Execution time | Successful images |
|--------|---------------:|------------------:|
| Serial | 4.805 s | 100 |
| Parallel | 1.912 s | 100 |

Parallel execution achieved a 2.51× speedup in this trial.

Both implementations produced identical hashes while
preserving record ordering.

A subsequent benchmark evaluated five worker configurations
over five measurement rounds.

| Workers | Mean time (s) | Median time (s) | Throughput (images/s) | Speedup |
|--------:|--------------:|----------------:|----------------------:|--------:|
| 1 | 4.506 | 4.480 | 22.32 | 1.00× |
| 2 | 2.772 | 2.777 | 36.02 | 1.61× |
| 4 | 1.888 | 1.972 | 50.70 | 2.27× |
| 8 | 1.958 | 1.920 | 52.08 | 2.33× |
| 12 | 2.027 | 2.039 | 49.03 | 2.20× |

Eight workers achieved the highest median throughput
among the tested configurations.

### 3.4 Full Training Partition

The complete hashing run processed the training partition
using a resumable SQLite cache.

| Metric | Result |
|--------|-------:|
| Training images | 42,000 |
| Previously cached images | 100 |
| Newly computed hashes | 41,900 |
| Failed images | 0 |
| Unique sequences | 42,000 |
| Unique cameras | 117 |
| Unique hash values | 35,966 |
| Processing time | 591.02 s |
| Processing throughput | 70.89 images/s |
| SQLite database size | 10.79 MiB |
| Database integrity | Passed |

The complete dataset experiment achieved higher throughput
than the initial small-sample benchmark.

Differences in workload duration, filesystem caching and
system conditions may influence these measurements.

## 4. Cross-Label Similarity Analysis

### 4.1 Experimental Scope

Each animal-labelled training image was compared with
empty-labelled images from the same camera location.

| Metric | Value |
|--------|------:|
| Training images | 42,000 |
| Empty images | 27,240 |
| Animal images | 14,760 |
| Camera locations | 117 |
| Eligible camera locations | 110 |
| Empty-only camera locations | 7 |
| Pairwise comparisons | 2,684,890 |
| Comparison execution time | 1.025 s |

The comparison time excludes JPEG decoding and initial
perceptual hash generation.

### 4.2 Pairwise Distance Distribution

The following counts are cumulative.

| Hamming distance | Image pairs | Percentage |
|-----------------:|------------:|-----------:|
| ≤ 0 | 384 | 0.0143% |
| ≤ 3 | 12,916 | 0.4811% |
| ≤ 5 | 41,188 | 1.5341% |
| ≤ 10 | 232,318 | 8.6528% |
| ≤ 15 | 618,296 | 23.0287% |

### 4.3 Nearest Empty-Frame Matches

For each animal-labelled image, the minimum Hamming
distance to an empty-labelled image was recorded.

| Minimum distance | Animal images | Percentage |
|-----------------:|--------------:|-----------:|
| ≤ 0 | 172 | 1.17% |
| ≤ 3 | 1,804 | 12.22% |
| ≤ 5 | 3,670 | 24.86% |
| ≤ 10 | 9,257 | 62.72% |
| ≤ 15 | 12,825 | 86.89% |

These results describe visual similarity candidates.
The actual annotation error rate remains unknown.

### 4.4 Species-Level Candidate Distribution

The following analysis uses a maximum Hamming distance of 5.

| Species label | Candidates | Training images | Percentage |
|---------------|-----------:|----------------:|-----------:|
| gazellethomsons | 2,094 | 7,650 | 27.37% |
| gazellegrants | 294 | 1,295 | 22.70% |
| guineafowl | 211 | 953 | 22.14% |
| zebra | 216 | 915 | 23.61% |
| hyenaspotted | 202 | 748 | 27.01% |
| warthog | 108 | 659 | 16.39% |
| hartebeest | 148 | 561 | 26.38% |
| giraffe | 90 | 504 | 17.86% |
| lion | 53 | 425 | 12.47% |
| elephant | 105 | 421 | 24.94% |
| buffalo | 68 | 414 | 16.43% |
| reedbuck | 81 | 215 | 37.67% |

### 4.5 Camera I09 Case Study

Camera I09 exhibited repeated visually similar observations
with substantial foreground obstruction.

Its selected manifest records contained 604 images,
including 590 empty-labelled images and six elephant-labelled
images.

Two elephant-labelled observations exhibited strong visual
similarity to multiple empty-labelled observations.

| Reference image | Minimum distance | Matches at distance ≤ 5 |
|-----------------|-----------------:|------------------------:|
| PICT4917 | 0 | 99 |
| PICT0984 | 1 | 13 |

Pixel-level comparison confirmed that the six inspected
nearest-match pairs contained different pixel data,
including the pair with identical perceptual hashes.

Manual inspection also identified valid animal observations
with backgrounds resembling empty frames.

Small or partially visible animals can have limited influence
on a global 64-bit perceptual hash.

### 4.6 Dataset Decision

Two ambiguous observations were recorded in
`configs/label_reviews.json` for further investigation.

The original annotations were preserved.

| Action | Count |
|--------|------:|
| Flagged records | 2 |
| Automatically modified labels | 0 |
| Automatically removed images | 0 |

Perceptual similarity is used as a review prioritization
mechanism. Automatic filtering based solely on Hamming
distance remains disabled.

## 5. Original JPEG Loading Benchmark

### 5.1 Methodology

A deterministic random sample of 1,024 training images
was selected using seed 42.

The sample contained 372 animal-labelled images.

Each image underwent JPEG decoding, camera information
strip removal, RGB conversion, aspect-ratio-preserving
resizing and conversion to a uint8 tensor.

| Parameter | Value |
|-----------|------:|
| Images | 1,024 |
| Batch size | 64 |
| Width | 320 |
| Height | 224 |
| CPU threads per PyTorch process | 1 |

### 5.2 Results

| DataLoader workers | Time (s) | Images/s |
|-------------------:|---------:|---------:|
| 0 | 44.835 | 22.84 |
| 2 | 22.783 | 44.94 |
| 4 | 11.960 | 85.62 |
| 8 | 8.813 | 116.20 |
| 12 | 8.138 | 125.83 |

Twelve workers achieved the highest throughput in this
initial experiment.

At the measured rate, loading 42,000 training images would
require approximately 5.56 minutes per epoch.

This estimate excludes model computation.

## 6. Memory-Mapped Cache Benchmark

### 6.1 Pilot Cache Generation

A pilot cache was generated using the same 1,024-image sample.

| Metric | Result |
|--------|-------:|
| Images | 1,024 |
| Output shape | (1024, 3, 224, 320) |
| Data type | uint8 |
| Payload size | 210 MiB |
| Workers | 8 |
| Generation time | 8.414 s |
| Generation throughput | 121.70 images/s |
| Pixel-equivalent images | 1,024 |
| Pixel mismatches | 0 |

The cache architecture and validation procedures are
documented in [Image Cache Architecture](image-cache.md).

### 6.2 Loading Performance

The second experiment compared original JPEG loading
with memory-mapped cache access.

Each configuration used one warmup run followed by three
measured runs.

The table reports median execution times and throughput.

| Source | Workers | Median time (s) | Images/s | Speedup |
|--------|--------:|----------------:|---------:|--------:|
| JPEG | 12 | 10.9779 | 93.28 | 1.00× |
| Memory-mapped | 0 | 0.3227 | 3,172.90 | 34.01× |
| Memory-mapped | 2 | 0.1656 | 6,184.89 | 66.30× |
| Memory-mapped | 4 | 0.2026 | 5,055.51 | 54.20× |
| Memory-mapped | 8 | 0.1930 | 5,306.17 | 56.88× |
| Memory-mapped | 12 | 0.1977 | 5,178.95 | 55.52× |

The two-worker memory-mapped configuration achieved
6,184.89 images per second.

The measured loading speedup was 66.30×, corresponding
to a 98.49% reduction in loading time.

### 6.3 Interpretation

The pilot cache occupied 210 MiB and could fit within
the operating system page cache.

The experiment therefore represents repeated loading
of a relatively small, warmed dataset.

The 66.30× result applies to the measured data loading
workload. End-to-end training performance requires
independent GPU measurements.

The initial JPEG worker benchmark and the comparative
cache benchmark were separate experiments, which explains
the different JPEG reference measurements.

## 7. GPU Training Benchmark

### 7.1 Model Configuration

The GPU benchmark used MobileNetV3-Small with a binary
classification output.

| Parameter | Value |
|-----------|-------|
| Architecture | MobileNetV3-Small |
| Parameters | 1,519,906 |
| Initialization | Random |
| Output classes | 2 |
| Input resolution | 320 × 224 |
| Batch size | 64 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Loss function | Cross-entropy |
| Mixed precision | FP16 AMP |
| DataLoader workers | 2 |
| Pinned memory | Enabled |
| Persistent workers | Enabled |

The benchmark included data loading, host-to-device transfer,
normalization, forward propagation, loss computation,
backpropagation and optimizer updates.

Only training partition images were used.

### 7.2 Real-Image Training Measurements

The first GPU experiment used ten warmup steps followed
by three measurement windows of 100 training steps each.

| Run | Images/s | Time (s) | Peak allocated VRAM (MiB) | Mean loss |
|----:|---------:|---------:|--------------------------:|----------:|
| 1 | 1,107.73 | 5.778 | 815.42 | 0.53563 |
| 2 | 1,210.98 | 5.285 | 815.42 | 0.44161 |
| 3 | 1,239.76 | 5.162 | 815.42 | 0.37478 |

| Metric | Result |
|--------|-------:|
| Average throughput | 1,186.16 images/s |
| Median throughput | 1,210.98 images/s |
| Peak allocated VRAM | 815.42 MiB |
| Allocated memory ratio | 14.13% |
| Estimated epoch duration | 34.68 s |

The training loop produced finite loss values and updated
model weights successfully.

The measurement windows continued training the same model.
Loss reduction alone cannot establish generalization
performance.

## 8. Batch Size Optimization

### 8.1 Experimental Methodology

Four batch sizes were evaluated using independent Python
processes.

The experiment maintained consistent dataset ordering,
model initialization seeds, preprocessing settings and
measurement image counts.

| Parameter | Value |
|-----------|------:|
| Batch sizes | 32, 64, 128, 256 |
| Warmup images per configuration | 2,560 |
| Measured images per run | 8,192 |
| Measurement runs per configuration | 3 |
| Measured images per configuration | 24,576 |
| DataLoader workers | 2 |
| Random seed | 42 |

CUDA synchronization was applied before and after each
measurement window.

### 8.2 Individual Measurements

| Batch size | Run 1 (images/s) | Run 2 (images/s) | Run 3 (images/s) |
|-----------:|-----------------:|-----------------:|-----------------:|
| 32 | 1,071.20 | 1,057.34 | 1,094.78 |
| 64 | 1,260.36 | 1,276.01 | 1,283.24 |
| 128 | 1,205.39 | 1,202.05 | 1,196.42 |
| 256 | 1,149.80 | 1,144.24 | 1,141.33 |

### 8.3 Summary

| Batch | Median images/s | Std. dev. | Allocated MiB | Reserved MiB | Estimated epoch (s) |
|------:|----------------:|----------:|--------------:|-------------:|--------------------:|
| 32 | 1,071.20 | 18.93 | 428.99 | 478 | 39.21 |
| 64 | 1,276.01 | 11.70 | 815.43 | 914 | 32.92 |
| 128 | 1,202.05 | 4.53 | 1,585.10 | 1,818 | 34.94 |
| 256 | 1,144.24 | 4.30 | 3,127.71 | 3,640 | 36.71 |

Batch size 64 achieved the highest median throughput among
the four tested configurations.

Larger batch sizes increased memory consumption while
reducing throughput in this experiment.

Batch size 64 was selected as the initial training
configuration.

The final training configuration remains subject to
validation performance and convergence experiments.

### 8.4 Estimated Training Duration

Using the measured median throughput of 1,276.01 images/s
and a training partition containing 42,000 images gives
the following estimates.

| Epochs | Estimated training duration |
|-------:|----------------------------:|
| 1 | 32.92 seconds |
| 10 | 5.49 minutes |
| 20 | 10.97 minutes |
| 30 | 16.46 minutes |
| 50 | 27.43 minutes |

These estimates exclude validation, additional augmentation,
checkpoint serialization and other training overhead.

## 9. Reproducibility

### 9.1 Perceptual Hash Generation

```bash
PYTHONPATH=src:. python scripts/compute_hashes.py --help
```

### 9.2 Image Cache Preflight

```bash
PYTHONPATH=src:. python scripts/build_image_cache.py --dry-run
```

### 9.3 JPEG and Cache Loading Benchmark

The pilot image cache and corresponding ordered records
must be available before running this benchmark.

```bash
PYTHONPATH=src:. python scripts/benchmark_cache.py
```

The benchmark requires a compatible PyTorch and Torchvision
installation in addition to the dataset dependencies.

### 9.4 Experimental Artifacts

The following generated files were retained locally.

| Artifact | Purpose |
|----------|---------|
| `data/analysis/hash_report.json` | Hash generation statistics |
| `data/analysis/nearest_empty_matches.csv` | Nearest cross-label matches |
| `data/analysis/distance_histogram.csv` | Hamming distance distribution |
| `data/analysis/dataloader_benchmark.csv` | JPEG loading measurements |
| `data/analysis/cache_benchmark.csv` | Cache loading measurements |
| `data/analysis/real_gpu_training_benchmark.json` | Real-image GPU benchmark |
| `data/analysis/batch_benchmark/batch_32.json` | Batch size 32 measurements |
| `data/analysis/batch_benchmark/batch_64.json` | Batch size 64 measurements |
| `data/analysis/batch_benchmark/batch_128.json` | Batch size 128 measurements |
| `data/analysis/batch_benchmark/batch_256.json` | Batch size 256 measurements |
| `data/cache/320x224/cache_report.json` | Full cache generation report |

The GPU and cross-label comparison experiments were conducted
using standalone experimental code. Their complete execution
scripts have not yet been integrated into the repository.

## 10. Limitations

- Measurements reflect a single development laptop.
- GPU temperature, power management and operating system
  page caching may influence throughput.
- The cache loading benchmark used a 1,024-image pilot set.
- Batch size measurements used three consecutive windows
  per configuration.
- Batch sizes were evaluated in a fixed execution order.
- Equal image counts result in different optimizer step
  counts across batch sizes.
- PyTorch allocated memory differs from total GPU memory
  consumption.
- Training throughput does not establish classification
  accuracy or generalization performance.
- The experiments exclude model validation and test-set
  evaluation.
- Perceptual similarity alone cannot establish annotation
  errors.
- Raspberry Pi inference latency, memory consumption and
  energy efficiency remain separate evaluation objectives.
