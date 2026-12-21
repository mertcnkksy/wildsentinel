# Image Cache Architecture

## 1. Objective

WildSentinel processes high-resolution camera-trap photographs
from the Snapshot Serengeti dataset.

Repeated JPEG decoding, camera information strip removal and image
resizing introduce CPU overhead during model training.

The image cache stores deterministic preprocessing results in
memory-mapped NumPy arrays. Training processes can access individual
images without loading the entire dataset into application memory.

The implementation supports parallel preprocessing, resumable
generation, integrity verification and atomic publication.

## 2. Dataset Scope

The image cache uses the final validated dataset manifest described
in [Dataset Preparation](dataset-preparation.md).

| Split | Images | Empty | Animal | Cameras |
|-------|-------:|------:|-------:|--------:|
| Train | 42,000 | 27,240 | 14,760 | 117 |
| Validation | 17,251 | 14,982 | 2,269 | 25 |
| Test | 19,650 | 16,724 | 2,926 | 25 |
| Total | 78,901 | 58,946 | 19,955 | 167 |

Each image corresponds to a unique sequence.

Camera locations remain mutually exclusive across training,
validation and test partitions.

## 3. Image Preprocessing

### 3.1 Input Characteristics

The complete image collection was inspected before cache generation.

| Property | Result |
|----------|-------:|
| Total images | 78,901 |
| JPEG images | 78,901 |
| RGB images | 78,901 |
| 2048 × 1536 images | 78,900 |
| 2592 × 1944 images | 1 |
| Inspection errors | 0 |

### 3.2 Processing Pipeline

Each source image undergoes the following operations.

1. Decode the original JPEG image.
2. Validate the source resolution.
3. Remove the camera information strip.
4. Convert the image to RGB.
5. Resize using Lanczos interpolation.
6. Preserve the aspect ratio using black padding.
7. Convert the image to channel-first layout.
8. Store the result as a contiguous uint8 array.

The aspect-ratio-preserving transformation retains the image
boundaries, including animals located near the edges of the frame.

### 3.3 Output Representation

| Parameter | Value |
|-----------|-------|
| Width | 320 pixels |
| Height | 224 pixels |
| Channels | 3 |
| Color space | RGB |
| Layout | CHW |
| Data type | uint8 |
| Interpolation | Lanczos |
| Padding | Black |
| Storage format | NumPy NPY |

Random augmentation, floating-point conversion and normalization
remain part of the training pipeline.

## 4. Memory-Mapped Storage

The cache uses NumPy memory-mapped arrays to provide indexed
access to preprocessed images.

The operating system manages file-backed memory pages, allowing
training workers to access portions of the dataset on demand.

### 4.1 Storage Calculation

The image payload size is calculated as follows.

```text
3 channels × 224 pixels × 320 pixels × 1 byte
= 215,040 bytes
= 210 KiB per image
```

| Split | Array shape | Payload size |
|-------|-------------|-------------:|
| Train | (42000, 3, 224, 320) | 8.411 GiB |
| Validation | (17251, 3, 224, 320) | 3.455 GiB |
| Test | (19650, 3, 224, 320) | 3.935 GiB |
| Total | 78,901 images | 15.802 GiB |

The storage calculation excludes NPY headers, CSV records,
metadata and filesystem overhead.

Storing the same image tensors as float32 would require
approximately 63.21 GiB of image payload.

The uint8 representation reduces tensor storage by 75%
relative to float32.

### 4.2 Output Directory

```text
data/cache/320x224/
├── train/
│   ├── images.npy
│   ├── records.csv
│   └── metadata.json
├── val/
│   ├── images.npy
│   ├── records.csv
│   └── metadata.json
├── test/
│   ├── images.npy
│   ├── records.csv
│   └── metadata.json
└── cache_report.json
```

The directory also contains internal working directories,
checkpoints and lock files used during generation.

Generated artifacts remain outside version control.

## 5. Record Alignment

Each published split contains a CSV file describing the
relationship between array indices and dataset records.

| Field | Description |
|-------|-------------|
| index | Position in the image array |
| split | Dataset partition |
| sequence_id | Original sequence identifier |
| location | Camera location |
| file_name | Relative source image path |
| label | Normalized category |
| binary_label | Empty or animal classification target |

Binary labels follow the mapping below.

| Category | Binary label |
|----------|-------------:|
| Empty | 0 |
| Animal | 1 |

The original species label remains available for subsequent
species classification experiments.

## 6. Parallel Cache Generation

The generation engine processes images using a thread pool.

| Parameter | Configuration |
|-----------|--------------:|
| Maximum workers | 8 |
| Batch size | 100 |
| Progress interval | 1,000 |
| Minimum free disk reserve | 10 GiB |
| Random seed | 42 |

Ordered result collection preserves manifest ordering during
parallel image preprocessing.

A single writer stores the processed images in the corresponding
array positions.

The generator reports progress, throughput, elapsed time and
estimated remaining time.

## 7. Checkpoint and Resume

### 7.1 Cache Fingerprint

The cache fingerprint incorporates the following information.

- Cache version.
- Preprocessing configuration.
- Manifest SHA-256 digest.
- Ordered dataset records.

The fingerprint is calculated using a deterministic JSON
representation and SHA-256.

Changes to record ordering, preprocessing settings or manifest
content invalidate an existing checkpoint.

### 7.2 Checkpoint Structure

The working directory contains two primary files.

| File | Purpose |
|------|---------|
| images.partial.npy | Partially generated image array |
| progress.json | Last confirmed generation progress |

The checkpoint stores the split name, record count, completed
record count, fingerprint, schema version and update timestamp.

### 7.3 Write Ordering

The generator uses the following sequence for each batch.

1. Process the source images.
2. Write the resulting arrays.
3. Flush memory-mapped changes.
4. Synchronize the underlying file.
5. Write a temporary checkpoint.
6. Synchronize the temporary checkpoint.
7. Atomically replace the previous checkpoint.
8. Synchronize the parent directory.

This ordering prevents the checkpoint from advancing before
the corresponding image data has been synchronized.

### 7.4 Interruption Experiment

A controlled experiment used 1,024 real training images.

The generation process was forcibly terminated immediately
after confirming the third batch.

| Metric | Result |
|--------|-------:|
| Total images | 1,024 |
| Images committed before interruption | 300 |
| Images preserved after restart | 300 |
| Images generated after restart | 724 |
| Pixel-equivalent images | 1,024 |
| Pixel mismatches | 0 |
| Recomputed images on subsequent execution | 0 |

The experiment verified recovery from process termination.
Physical power loss and storage hardware failure require
separate testing.

## 8. Atomic Publication

The publication module verifies completed image arrays before
making them available through the final split directory.

Publication follows these steps.

1. Acquire generation and publication locks.
2. Validate the checkpoint and cache fingerprint.
3. Verify the array structure.
4. Compare configured source image samples.
5. Calculate the image file checksum.
6. Create a temporary publication directory.
7. Create a hard link to the verified image array.
8. Write ordered CSV records and metadata.
9. Synchronize the publication directory.
10. Rename the directory to its final destination.
11. Remove the original partial file link.

Hard links allow publication without duplicating the image
payload on disk.

The working directory and publication directory must reside
on the same filesystem.

### 8.1 Publication Failure Experiment

A simulated directory rename failure was introduced during
publication using a temporary cache containing 100 images.

| Validation | Result |
|------------|--------|
| Original cache preserved | Passed |
| Incomplete final directory prevented | Passed |
| Temporary directory cleanup | Passed |
| Subsequent publication | Passed |
| Image checksum preservation | Passed |
| CSV ordering | Passed |
| Binary label consistency | Passed |
| Existing cache overwrite protection | Passed |

All 32 checks in the publication experiment passed.

## 9. Integrity Verification

### 9.1 Structural Validation

The cache reader validates the following properties.

- Expected record count.
- Array dimensions.
- uint8 data type.
- Contiguous memory layout.
- Memory-mapped representation.
- File size consistency.
- Read-only access by default.

### 9.2 Pixel-Level Validation

The verification procedure independently preprocesses selected
source JPEG images and compares the resulting arrays with their
cached representations.

The full dataset generation experiment enabled exhaustive
pixel comparison through the `--verify-all` option.

### 9.3 Controlled Corruption Experiment

A controlled experiment modified one bit in a single channel
of a cached image.

| Property | Value |
|----------|-------|
| Total images | 100 |
| Modified image index | 42 |
| Original pixel value | 86 |
| Modified pixel value | 87 |
| Modified bits | 1 |
| SHA-256 change detected | Yes |
| Incorrect image identified | Yes |
| Original checksum restored | Yes |
| Final pixel verification | Passed |

The experiment used a temporary cache and preserved the
original dataset.

### 9.4 Published Cache Validation

Published metadata contains separate SHA-256 digests for
the image array and CSV records.

Subsequent executions compare these digests with the current
files before reusing the published cache.

These checks detect changes relative to the recorded digests.

## 10. Full Dataset Generation Results

The complete cache was generated using eight workers,
a batch size of 100 and exhaustive pixel verification.

| Split | Images | Generation throughput | Generation time |
|-------|-------:|----------------------:|----------------:|
| Train | 42,000 | 66.80 images/s | 10m 29s |
| Validation | 17,251 | 73.42 images/s | 3m 55s |
| Test | 19,650 | 71.76 images/s | 4m 34s |
| Total | 78,901 | — | 18m 58s |

The total pipeline execution time, including exhaustive
verification and publication, was 6,041.38 seconds
(1 hour, 40 minutes and 41 seconds).

### 10.1 Independent Post-Publication Audit

A separate audit reopened all published arrays and compared
their metadata and CSV records against the source manifest.

| Metric | Result |
|--------|-------:|
| Total images | 78,901 |
| Unique file names | 78,901 |
| Unique sequences | 78,901 |
| Empty images | 58,946 |
| Animal images | 19,955 |
| Pixel mismatches recorded during generation | 0 |
| Shared cameras between train and validation | 0 |
| Shared cameras between train and test | 0 |
| Shared cameras between validation and test | 0 |
| Audit execution time | 23.48 seconds |

All image and CSV checksums matched their published metadata.

A subsequent dry run identified all 78,901 images as cached,
with zero pending records.

## 11. Usage

Run the commands from the repository root with the project
Python environment activated.

### 11.1 Install Dataset Dependencies

```bash
python -m pip install -r requirements.txt
```

### 11.2 Preflight Check

```bash
PYTHONPATH=src:. python scripts/build_image_cache.py \
    --split all \
    --dry-run
```

### 11.3 Generate and Verify All Splits

```bash
PYTHONPATH=src:. python -u scripts/build_image_cache.py \
    --split all \
    --workers 8 \
    --batch-size 100 \
    --verify-all
```

### 11.4 Generate a Single Split

```bash
PYTHONPATH=src:. python scripts/build_image_cache.py \
    --split train \
    --verify-all
```

### 11.5 Resume Interrupted Generation

Repeat the original generation command.

The generator validates the existing checkpoint and continues
from the last synchronized batch.

An interrupted verification phase may require repeating
verification for the affected split.

### 11.6 Run Automated Tests

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -q -b
```

## 12. Implementation Files

| File | Responsibility |
|------|----------------|
| `configs/image_cache.json` | Cache configuration |
| `src/wildsentinel/data/image_cache.py` | Preprocessing, generation, checkpoints and verification |
| `src/wildsentinel/data/cache_publish.py` | Atomic publication and metadata |
| `scripts/build_image_cache.py` | Command-line interface |
| `scripts/benchmark_cache.py` | Data loading performance experiments |
| `tests/test_image_cache.py` | Unit tests |
| `tests/test_cache_integration.py` | Integration tests |

## 13. Limitations

- Memory-mapped access performance depends on available RAM,
  operating system page caching and storage throughput.
- Cached images use a fixed resolution and preprocessing
  configuration.
- Changing the preprocessing pipeline requires a compatible
  cache version and regeneration when appropriate.
- The cache fingerprint does not include the content digest
  of every source JPEG.
- Default sampled pixel verification can miss errors outside
  the selected sample.
- The full verification option applies to newly generated
  caches. Existing published caches are checked through their
  recorded checksums.
- Publication relies on POSIX file locking, hard links and
  same-filesystem directory renaming.
- Pixel equality confirms preprocessing consistency.
  Annotation correctness requires independent evaluation.
- Training throughput and Raspberry Pi inference performance
  require separate measurements.
