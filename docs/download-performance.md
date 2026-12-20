# Download Pipeline Performance

## 1. Objective

The download pipeline was designed to support reliable,
resumable and concurrent image acquisition from
Snapshot Serengeti.

## 2. Parallel Download Benchmark

Initial experiments used batches of 20 images.

| Workers | Duration (s) | MiB/s | Images/s | Failures |
|---:|---:|---:|---:|---:|
| 4 | 11.17 | 1.08 | 1.79 | 0 |
| 8 | 5.89 | 2.06 | 3.40 | 0 |
| 12 | 4.55 | 2.66 | 4.39 | 0 |

Different image samples were used in each experiment.
Network conditions were not controlled.

These results represent preliminary measurements.

## 3. Stability Experiment

A subsequent experiment used 120 images distributed
across five batches of 24 images with 12 workers.

| Metric | Result |
|---|---:|
| Images | 120 |
| Successful downloads | 120 |
| Failed downloads | 0 |
| Duration | 28.60 s |
| Downloaded data | 73.23 MiB |
| Average throughput | 2.56 MiB/s |
| Images per second | 4.20 |

Based on these experiments, 12 workers and a batch
size of 24 were selected for the full download.

## 4. End-to-End Pilot Experiment

The complete download pipeline was evaluated using
the first 100 records from the dataset manifest.

| Metric | Initial run | Resume run |
|---|---:|---:|
| Processed | 100 | 100 |
| Downloaded | 99 | 0 |
| Skipped | 1 | 100 |
| Failed | 0 | 0 |
| Duration (s) | 23.647 | 0.717 |
| Downloaded (MiB) | 61.21 | 0 |

## 5. Resume Performance

The second execution reused all valid local images.

- Observed speedup: 32.98x
- Execution time reduction: 96.97%
- Avoided image transfer: 61.21 MiB

Existing images were validated through JPEG decoding.

## 6. Reliability Features

- Atomic file replacement
- JPEG decoding validation
- Exponential backoff
- Configurable retry limits
- Disk space safeguards
- Concurrent downloads
- Persistent CSV error logging
- JSON performance reporting
- Automatic reuse of valid local images

## 7. Limitations

The benchmark reflects a limited number of executions
under the available network conditions.

The resume experiment measured a fully cached workload.
Its speedup should not be generalized to partially
cached workloads.

Full dataset download performance remains to be measured.
