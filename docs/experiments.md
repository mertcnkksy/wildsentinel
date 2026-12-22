# Experiments

This document records completed experiments and the plans
of upcoming ones. Results of an upcoming experiment are
added only after its plan has been committed.

All results below refer to the validation split. The test
split has not been used for training, checkpoint selection,
threshold selection or error analysis.

## 1. EXP-001: MobileNetV3-Small Baseline at 320 × 224

### 1.1 Setup

| Property | Value |
|----------|-------|
| Task | Empty frame versus animal |
| Model | MobileNetV3-Small, ImageNet1K_V1 weights |
| Parameters | 1,519,906 |
| Input | 320 × 224 RGB |
| Training images | 42,000 (117 cameras) |
| Validation images | 17,251 (25 cameras) |
| Validation animals | 2,269 |
| Seed | 42 |
| Hardware | NVIDIA GeForce RTX 4050 Laptop GPU |
| Software | PyTorch 2.13.0, CUDA 13.2 |
| Configuration | `configs/training.json` |

Training used three epochs of last-layer training followed
by fine-tuning of all parameters. Early stopping ended the
run after 25 epochs. The checkpoint with the highest
validation average precision was epoch 24.

### 1.2 Validation Results at Threshold 0.5

| Metric | Value |
|--------|------:|
| Average precision | 0.8971 |
| ROC AUC | 0.9582 |
| Recall | 0.8841 |
| Specificity | 0.9045 |
| Precision | 0.5836 |
| F1 | 0.7031 |
| Balanced accuracy | 0.8943 |
| Accuracy | 0.9018 |

A classifier that labels every frame as empty reaches
0.8685 accuracy on this split. Accuracy is therefore not
used as a primary metric.

### 1.3 Threshold Analysis

Except for the default, each threshold is the highest score
that reaches the recall target on the validation split.

| Recall target | Threshold | Missed animals | False alarms | Frame reduction |
|---------------|----------:|---------------:|-------------:|----------------:|
| Default | 0.5000 | 263 | 1,431 | 80.1% |
| 90% | 0.3853 | 226 | 1,789 | 77.8% |
| 95% | 0.0798 | 113 | 3,952 | 64.6% |
| 97% | 0.0206 | 68 | 6,183 | 51.4% |
| 98% | 0.0074 | 45 | 8,094 | 40.2% |
| 99% | 0.0018 | 22 | 10,864 | 24.0% |

### 1.4 Stability Across Cameras

Recall intervals were estimated by resampling the 25
validation cameras with replacement 5,000 times.

| Recall target | Recall | 95% interval |
|---------------|-------:|-------------:|
| 90% | 90.0% | 83.6% to 94.2% |
| 95% | 95.0% | 91.5% to 97.4% |
| 97% | 97.0% | 94.5% to 98.6% |

In a leave-one-camera-out procedure, the threshold was
selected on 24 cameras and applied to the remaining one.

| Recall target | Pooled held-out recall | Frame reduction |
|---------------|-----------------------:|----------------:|
| 90% | 89.5% | 78.7% |
| 95% | 94.4% | 65.7% |
| 97% | 96.8% | 52.5% |

At the 95% target, recall was lowest at cameras T13 (69%)
and J12 (77%) and for guineafowl (81%).

### 1.5 Blind Label Audit

Sequence-level labels do not guarantee that an animal is
visible in the selected frame. The audit measured how many
of the 113 animals missed at the 95% target were visible.

The 113 missed frames were mixed with 37 randomly selected
empty frames below the same threshold and shown in random
order without labels, scores or file names. One reviewer
assigned each frame to visible, not visible or uncertain.

One missed frame was disclosed to the reviewer during the
instructions and was excluded, leaving 112.

| Decision | Missed animals | Empty controls |
|----------|---------------:|---------------:|
| Visible | 75 (67.0%) | 2 (5.4%) |
| Uncertain | 19 (17.0%) | 3 (8.1%) |
| Not visible | 18 (16.1%) | 32 (86.5%) |

The 95% Wilson interval for visible missed animals is 57.8%
to 75.0%. It assumes independent frames. Several frames show
the same scene, so the actual uncertainty is larger.

Removing the 18 not-visible frames would raise recall from
95.0% to at most 95.8%. Label noise therefore explains only
a small part of the missed animals. This is a one-sided
bound and not a corrected recall estimate, because correctly
detected animals were not audited.

### 1.6 Decision

The threshold was not frozen and the test split remains
unused. Model errors are addressed first.

### 1.7 Limitations

- The checkpoint and the thresholds were selected on the
  same validation split, which makes the results optimistic.
- The experiment used a single seed.
- Animals form 35.1% of the training split and 13.2% of the
  validation split. Scores are not calibrated probabilities.
- Scores were computed with FP16 autocast. Thresholds must be
  verified again on the validation split after model export.
- The dataset holds one frame per sequence and excludes humans
  and rare species. Frame reduction is not a field estimate.
- The label audit had a single reviewer.
- The script that produced the threshold tables is not yet
  part of the repository. The tables were recomputed from the
  stored predictions with identical results.

## 2. EXP-002: Input Resolution (Planned)

Status: latency measured, training not started.

### 2.1 Hypothesis

Visual inspection of the missed animals suggested that many
of them are small and distant. This observation has not been
quantified. The hypothesis is that a higher input resolution
improves the separation of animal and empty frames.

### 2.2 Design

| Property | EXP-001 | EXP-002 |
|----------|---------|---------|
| Input | 320 × 224 | 480 × 336 |
| Relative pixel count | 1.00 | 2.25 |
| Aspect ratio | 10:7 | 10:7 |

Data splits, model, augmentation, optimizer, learning rates,
batch size, stopping rule and seed remain unchanged.

### 2.3 Evaluation Plan

- Primary metric: difference in validation average precision,
  with a 95% interval from a paired camera-level bootstrap.
- Secondary metric: frame reduction at 95% validation recall.
- Cost metric: inference latency on Raspberry Pi 5, measured
  for both resolutions before training starts.

The higher resolution is preferred only if the interval of the
primary metric lies above zero and the measured latency fits
the budget.

The latency budget is 100 ms per frame. It applies to the 95th
percentile of preprocessing and inference combined, using four
threads. The budget was set before the measurement.

### 2.4 Known Risks

- A single seed cannot separate the effect of resolution from
  training variance. Additional seeds are required before an
  improvement is claimed.
- Recall on the 113 audited frames is not a valid comparison,
  because these frames were selected as errors of EXP-001.
- The validation split is reused across experiments. The final
  estimate comes from a single evaluation on the test split.

### 2.5 Latency on Raspberry Pi 5

Both models use the EXP-001 weights exported to ONNX. The
480 × 336 model was not trained at this size and serves only
the latency measurement. Its predictions are not evaluated.

| Property | Value |
|----------|-------|
| Device | Raspberry Pi 5 Model B Rev 1.1 |
| Operating system | Debian 13, aarch64 |
| Runtime | ONNX Runtime 1.32.0, float32, CPU |
| Images | 20 full-size JPEG files from the training split |
| Rounds | 4, with alternating configuration order |
| Samples per configuration | 800 inference, 160 pipeline |

The pipeline covers JPEG decoding, removal of the information
strip, resizing, normalization and inference. All values are
milliseconds.

| Input | Threads | Inference median | Preprocessing median | Pipeline median | Pipeline p95 |
|-------|--------:|-----------------:|---------------------:|----------------:|-------------:|
| 320 × 224 | 4 | 7.2 | 61.2 | 68.7 | 69.4 |
| 480 × 336 | 4 | 16.1 | 65.7 | 82.3 | 83.1 |
| 320 × 224 | 1 | 15.7 | 61.2 | 77.2 | 77.8 |
| 480 × 336 | 1 | 33.2 | 65.6 | 99.0 | 99.7 |

Peak process memory was 132 MiB at 320 × 224 and 165 MiB at
480 × 336.

The 480 × 336 input meets the latency budget. Inference time
grew by a factor of 2.23, close to the pixel ratio of 2.25.
Preprocessing took about 80% of the pipeline time at
480 × 336 with four threads.

No throttling was reported. The temperature rose from 49.6 °C
to 74.9 °C during the measurement and had not stabilized.
Sustained load, camera capture and energy use were not
measured.
