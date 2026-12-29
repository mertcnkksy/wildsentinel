# Experiments

This document records completed experiments and the plans
of upcoming ones. Results of an upcoming experiment are
added only after its plan has been committed.

Results refer to the validation split unless stated otherwise.
Test results appear only in sections 5 and 12. The test split
was not used for training, checkpoint selection, threshold
selection or model selection.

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
- The threshold tables were first produced by a script outside
  the repository. `scripts/evaluate_validation.py` later
  reproduced all 17,251 predictions exactly.

### 1.8 Reproducibility

The first four epochs were trained again with
`scripts/train.py` on the same computer. All recorded metrics
were identical to the original run. The remaining epochs were
not repeated.

## 2. EXP-002: Input Resolution

Status: completed with seeds 42, 43 and 44.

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

### 2.6 Results for Seed 42

Training completed all 30 epochs in 46 minutes. The best
checkpoint was the final epoch, so the model may not have
converged. EXP-001 stopped after 25 epochs.

Differences are EXP-002 minus EXP-001. Intervals come from
10,000 paired resamples of the 25 validation cameras.

| Metric | EXP-001 | EXP-002 | Difference | 95% interval |
|--------|--------:|--------:|-----------:|-------------:|
| Average precision | 0.8971 | 0.9125 | +0.0154 | +0.0031 to +0.0325 |
| Frame reduction at 95% recall | 64.6% | 68.5% | +3.9 points | -4.1 to +13.1 points |

| Recall target | False alarms, EXP-001 | False alarms, EXP-002 | Frame reduction, EXP-001 | Frame reduction, EXP-002 |
|---------------|------:|------:|------:|------:|
| 90% | 1,789 | 1,294 | 77.8% | 80.7% |
| 95% | 3,952 | 3,279 | 64.6% | 68.5% |
| 97% | 6,183 | 4,854 | 51.4% | 59.1% |
| 98% | 8,094 | 6,937 | 40.2% | 46.9% |
| 99% | 10,864 | 9,716 | 24.0% | 30.7% |

The primary criterion is met. The interval for average
precision lies above zero and the latency fits the budget. The
interval for frame reduction includes zero, so a workload
benefit is not established.

At 95% recall both models miss 113 animals, but at different
cameras. Misses fell at T13 (10 to 5), S11 (11 to 5) and I02
(8 to 3). They rose at J12 (28 to 33) and B05 (8 to 13).

The difference in average precision stayed positive when any
single camera was removed (+0.0106 to +0.0192).

The hypothesis named small, distant animals. Missed Thomson's
gazelles changed only from 30 to 29, and missed guineafowl
rose from 13 to 18. The overall ranking improved, but these
counts do not confirm the assumed mechanism.

### 2.7 Seed Replication Plan

Both experiments are repeated with seeds 43 and 44. Every
other setting remains unchanged, which gives three pairs.

An effect of resolution is claimed only if both conditions
hold:

- The difference in average precision is positive for every
  seed.
- The 95% paired camera-level interval of the seed-averaged
  difference lies above zero.

Results for all seeds are reported regardless of the outcome.
Three seeds describe the training variance only roughly.

### 2.8 Results Across Seeds

Both conditions of the replication plan are met.

| Seed | AP, EXP-001 | AP, EXP-002 | Difference |
|------|------------:|------------:|-----------:|
| 42 | 0.8971 | 0.9125 | +0.0154 |
| 43 | 0.8975 | 0.9218 | +0.0243 |
| 44 | 0.8931 | 0.9141 | +0.0211 |
| Mean | 0.8959 | 0.9161 | +0.0203 |

The 95% paired camera-level interval of the mean difference is
+0.0082 to +0.0369, based on 10,000 resamples.

The mean frame reduction at 95% recall rose from 63.9% to
69.7%. Its interval is -1.0 to +13.7 points and includes zero.

| Recall target | False alarms, EXP-001 | False alarms, EXP-002 | Frame reduction, EXP-001 | Frame reduction, EXP-002 |
|---------------|------:|------:|------:|------:|
| 90% | 1,729 | 1,200 | 78.1% | 81.2% |
| 95% | 4,066 | 3,072 | 63.9% | 69.7% |
| 97% | 6,373 | 4,612 | 50.3% | 60.5% |
| 98% | 8,084 | 6,665 | 40.2% | 48.5% |
| 99% | 10,947 | 9,150 | 23.5% | 33.9% |

Values are means over three seeds.

### 2.9 Interpretation

Under this training protocol, the 480 × 336 input improves
validation average precision at unseen camera locations. A
lower downstream workload is not established.

The effect on small animals is mixed. At 95% recall, mean
misses fell for Thomson's gazelles (33.7 to 27.0) and Grant's
gazelles (5.3 to 0.7). They rose for guineafowl (12.7 to 20.3)
and zebras (6.3 to 11.7). These comparisons are exploratory.

Early stopping used the same rule in both experiments, but
EXP-001 ran for 19 to 25 epochs and EXP-002 for 29 to 30. The
difference therefore reflects the resolution together with
the training length that the rule allowed.

The 480 × 336 input is used in the following steps.

## 3. Frozen Empty-Frame Filter

The model and threshold were fixed before any evaluation on the
test split. The settings are stored in
`configs/empty_frame_filter.json`.

| Property | Value |
|----------|-------|
| Model | EXP-002, seed 43, epoch 29 |
| Selection | Highest validation average precision of three seeds |
| Runtime | ONNX Runtime, float32, CPU |
| Recall target | 97% on the validation split |
| Threshold | 0.0199695 |

Training scores were computed with FP16. Float32 scores differed
by up to 0.26 for single images, while average precision changed
by less than 0.0001. The threshold was therefore selected from
the scores of the exported model.

| Validation metric | Value | 95% camera-level interval |
|-------------------|------:|--------------------------:|
| Recall | 97.0% | 94.4% to 98.6% |
| Frame reduction | 62.0% | 46.5% to 75.4% |
| Precision | 33.6% | 20.3% to 55.9% |
| Average precision | 0.9217 | 0.8326 to 0.9682 |

The filter misses 68 of 2,269 animals and forwards 6,552 of
17,251 frames, of which 4,351 are empty. When the threshold was
selected without the evaluated camera, pooled recall was 96.7%.

About two thirds of the forwarded frames are empty. The species
classifier therefore needs an additional empty class.

## 4. Test Protocol

This section was committed before the test evaluation.

- The frozen model and threshold are evaluated once on all
  19,650 test images from 25 unseen cameras.
- Primary metrics are recall and frame reduction at the frozen
  threshold.
- The goals are at least 95% recall and at least 60% frame
  reduction. Point estimates decide whether a goal is met.
- 95% intervals come from 10,000 resamples of the test cameras
  and are reported with every primary metric.
- Secondary metrics are average precision, ROC AUC, precision,
  the confusion matrix and misses by species and camera.
- No other model is evaluated on the test split.
- The model, threshold and goals are not changed after the
  evaluation. Results are reported regardless of the outcome.

Test results may be lower than the validation results, because
the checkpoint, seed and threshold were selected on validation
data.

## 5. Test Results of the Empty-Frame Filter

The test evaluation ran once on 23 December 2026 at commit
`8130ed4`. The model, threshold and goals followed the protocol
in section 4. The recall goal was met. The frame reduction goal
was not met.

| Metric | Validation | Test | 95% camera-level interval, test |
|--------|-----------:|-----:|--------------------------------:|
| Recall | 97.0% | 98.4% | 97.6% to 98.9% |
| Frame reduction | 62.0% | 57.0% | 41.5% to 69.5% |
| Precision | 33.6% | 34.1% | 20.4% to 50.0% |
| Average precision | 0.9217 | 0.9457 | 0.9061 to 0.9665 |
| ROC AUC | 0.9701 | 0.9808 | not computed |

| Goal | Result | Status |
|------|-------:|--------|
| Recall of at least 95% | 98.4% | Met |
| Frame reduction of at least 60% | 57.0% | Not met |

| | Forwarded | Removed |
|---|----------:|--------:|
| Animal | 2,879 | 47 |
| Empty | 5,571 | 11,153 |

### 5.1 Missed Animals

The filter missed 47 of 2,926 animals. Zebra (15 of 644) and
Thomson's gazelle (16 of 1,408) account for 31 of them. No lion
(118), hartebeest (57), elephant (23) or buffalo (12) was
missed. Several species have too few images for a reliable
species-level recall.

### 5.2 False Alarms

The filter forwarded 33.3% of the empty test frames, compared
with 29.0% on the validation split. Five of the 25 cameras (L12,
C06, H01, H04 and C07) produced 3,323 of the 5,571 false alarms,
which is 59.6%.

False alarm rates differ strongly between cameras. H01 forwarded
608 of 849 empty frames, while E07 forwarded 20 of 1,918. The
workload of a new installation therefore depends on its scene.

This camera analysis was performed after the evaluation and is
exploratory.

### 5.3 Conclusion

At unseen cameras the filter kept 98.4% of the labelled animals
and removed 57.0% of the frames. The lower limit of the recall
interval lies above the goal. The frame reduction interval is
wide and includes the goal of 60%.

The threshold remains unchanged. A stricter threshold would
raise the frame reduction, but selecting it now would use the
test split for tuning.

### 5.4 Limitations

- The data cover one season of one project. Performance in other
  regions is unknown.
- Each sequence contributes one frame. Humans, rare species and
  mixed sequences were excluded, so the values are not field
  estimates.
- Labels describe sequences. Some labelled frames may not show a
  visible animal.
- The test split is no longer unseen for the empty-frame filter.
  Any later change of the filter needs new test data.

## 6. Species Classifier: Plan for EXP-003 and EXP-004

This plan was written before any training run of the species
classifier. The classifier is the second stage of the system. It
receives the frames that the frozen empty-frame filter forwards.

### 6.1 Task

The classifier has 13 classes: the 12 species of the dataset and an
empty class. The empty class is necessary because 4,351 of the 6,552
forwarded validation frames (66%) are empty.

| Class | Train | Cameras | Validation | Cameras |
|-------|------:|--------:|-----------:|--------:|
| Empty | 27,240 | 117 | 14,982 | 25 |
| Thomson's gazelle | 7,650 | 83 | 1,096 | 17 |
| Grant's gazelle | 1,295 | 77 | 134 | 15 |
| Guineafowl | 953 | 51 | 68 | 6 |
| Zebra | 915 | 59 | 242 | 14 |
| Spotted hyena | 748 | 81 | 80 | 13 |
| Warthog | 659 | 63 | 76 | 14 |
| Hartebeest | 561 | 50 | 63 | 10 |
| Giraffe | 504 | 62 | 93 | 14 |
| Lion | 425 | 49 | 160 | 10 |
| Elephant | 421 | 50 | 152 | 15 |
| Buffalo | 414 | 30 | 54 | 8 |
| Reedbuck | 215 | 52 | 51 | 10 |

### 6.2 Metric

The primary metric is macro F1 over the 12 species on the complete
validation split. Frames that the filter rejects count as empty, so
the value describes the two-stage system. Every species has the same
influence. Accuracy is not suitable: 49% of the forwarded animals
are Thomson's gazelles.

### 6.3 Experiments

| | EXP-003 | EXP-004 |
|---|---------|---------|
| Loss | Cross-entropy | Class-weighted cross-entropy |
| Class weight | 1 | Proportional to 1 / sqrt(training frames) |
| Seeds | 42, 43, 44 | 42, 43, 44 |

The loss is the only difference. The square root limits the largest
weight ratio to 11, compared with 127 for inverse frequency.

Input size, network, augmentation, optimizer and learning rates are
those of EXP-002. Three training settings differ from EXP-002:

| Setting | EXP-002 | EXP-003 and EXP-004 | Reason |
|---------|--------:|--------------------:|--------|
| Maximum epochs | 30 | 60 | EXP-002 was best at epochs 28 to 30 |
| Scheduler patience | 2 | 3 | Macro F1 of rare species is noisier |
| Early stopping patience | 5 | 8 | Macro F1 of rare species is noisier |

The epoch with the highest macro F1 of the classifier alone is kept.
All six runs use the same computer.

### 6.4 Decision Rule

The mean macro F1 over the seeds is compared with a paired bootstrap
over the 25 validation cameras (10,000 resamples, seed 42). EXP-004
is selected only if the 95% interval of its gain lies above zero.
Otherwise EXP-003 is kept because it is simpler.

F1 per species and macro F1 with merged gazelle species are reported
as secondary results. They do not influence the decision.

### 6.5 Limitations Known in Advance

- Reedbuck, buffalo, hartebeest and guineafowl have 51 to 68
  validation frames. For Grant's gazelle, hartebeest, guineafowl and
  reedbuck, one camera provides more than half of the frames.
- The validation split selects the epoch and the experiment, so its
  values are optimistic. The test split remains closed until the
  model and all settings of the second stage are frozen.
- The empty-frame filter was already evaluated on the test split.
  Its result must not influence the choices for the second stage.

## 7. Validation Results of EXP-003 and EXP-004

All six runs finished on 24 December 2026 at commit `4e53544`. They
followed the plan in section 6. The decision rule selects EXP-003.
Class weighting lowered the result.

### 7.1 Decision

| Macro F1, two-stage system | Seed 42 | Seed 43 | Seed 44 | Mean |
|----------------------------|--------:|--------:|--------:|-----:|
| EXP-003, plain loss | 0.6234 | 0.6264 | 0.6243 | 0.6247 |
| EXP-004, weighted loss | 0.5704 | 0.5718 | 0.5719 | 0.5714 |

The difference is -0.0534 with a 95% camera-level interval of
-0.0731 to -0.0347. The macro F1 of the classifier without the
filter is 0.6245 for EXP-003 and 0.5659 for EXP-004.

With both gazelle species merged, the mean macro F1 over the
remaining 11 species classes is 0.6375 and 0.5865.

### 7.2 Results by Species

The values are means over three seeds for the two-stage system.
Precision and recall belong to EXP-003.

| Class | Frames | Cameras | Precision | Recall | F1 | F1, EXP-004 |
|-------|-------:|--------:|----------:|-------:|---:|------------:|
| Empty | 14,982 | 25 | 0.979 | 0.977 | 0.978 | 0.966 |
| Thomson's gazelle | 1,096 | 17 | 0.844 | 0.870 | 0.856 | 0.814 |
| Lion | 160 | 10 | 0.889 | 0.767 | 0.823 | 0.820 |
| Elephant | 152 | 15 | 0.836 | 0.737 | 0.781 | 0.720 |
| Zebra | 242 | 14 | 0.779 | 0.771 | 0.774 | 0.729 |
| Spotted hyena | 80 | 13 | 0.714 | 0.683 | 0.698 | 0.562 |
| Hartebeest | 63 | 10 | 0.689 | 0.704 | 0.696 | 0.682 |
| Giraffe | 93 | 14 | 0.572 | 0.767 | 0.650 | 0.593 |
| Warthog | 76 | 14 | 0.638 | 0.491 | 0.553 | 0.486 |
| Grant's gazelle | 134 | 15 | 0.529 | 0.495 | 0.509 | 0.446 |
| Buffalo | 54 | 8 | 0.620 | 0.432 | 0.507 | 0.501 |
| Reedbuck | 51 | 10 | 0.529 | 0.451 | 0.484 | 0.415 |
| Guineafowl | 68 | 6 | 0.133 | 0.221 | 0.164 | 0.089 |

The weighted loss raised the recall of several rare species, for
example reedbuck from 0.451 to 0.536. It lowered their precision
more, because more empty frames and common species were assigned to
them.

### 7.3 Error Analysis

This analysis was not planned and is exploratory.

- **Missed as empty:** The two-stage system assigns the empty class
  to 13.9% of the animals. The filter alone rejects 3.0%.
- **Gazelles:** 29% of the Grant's gazelles are classified as
  Thomson's gazelles.
- **Camera J12:** It provides 50 of the 68 guineafowl and 25 of the
  54 buffalo frames. Only 10% and 4% of them are correct. The low
  F1 of both species therefore depends strongly on one camera.

### 7.4 Consequence for the System

The recall goal of 95% applies to the filter. It would not hold if
frames were also deleted when the species classifier reports the
empty class: only 86.1% of the animals would remain. The classifier
must therefore label the forwarded frames and must not delete them.

### 7.5 Reproducibility

The runs used a shared NVIDIA DGX Spark (GB10) with PyTorch
2.13.0+cu132. The train and validation caches were rebuilt there
and have the same SHA-256 as the original caches. A separate run of
EXP-003 with seed 42 reproduced all metrics of the first four epochs
exactly. Reproducibility on other hardware was not tested.

## 8. Plan for EXP-005

This plan was written before any training run of EXP-005 and before
the latency measurement of its network.

### 8.1 Hypothesis

EXP-005 replaces MobileNetV3-Small with MobileNetV3-Large in the
species classifier. The larger network may recognize species better
at unseen cameras. This is an assumption: in EXP-003 the training
loss was lower than the validation loss, so limited capacity is not
the only possible cause of the errors.

### 8.2 Setup

The network is the only difference from EXP-003. Both networks start
from the ImageNet weights `IMAGENET1K_V1`. The loss is not weighted.
The seeds are 42, 43 and 44, and the runs use the same computer as
EXP-003.

### 8.3 Decision Rule

EXP-005 is selected only if both conditions hold:

1. The 95% camera-level interval of its macro F1 gain over EXP-003
   lies above zero. The metric is that of section 6.2.
2. The two-stage system meets a latency budget of 200 ms on the
   Raspberry Pi 5 with four threads. The value is the sum of the 95th
   percentiles of the filter pipeline (preprocessing and inference)
   and of the species inference.

Otherwise EXP-003 is kept. The budget of 100 ms for frames that only
pass the filter remains unchanged.

The latency is measured after the start of the training because the
device is temporarily not accessible. The measurement does not depend
on the trained weights, and the budget will not be changed.

### 8.4 Limitations Known in Advance

- EXP-005 is the third species experiment on the same validation
  split. Repeated selection makes the validation values optimistic.
- No further species experiment follows before the test evaluation.

## 9. Validation Results of EXP-005

All three runs finished on 25 December 2026 at commit `679bf7d`. The
first condition of section 8.3 is met. The latency condition is open
until the measurement on the Raspberry Pi 5.

### 9.1 Macro F1 Condition

| Macro F1, two-stage system | Seed 42 | Seed 43 | Seed 44 | Mean |
|----------------------------|--------:|--------:|--------:|-----:|
| EXP-003, MobileNetV3-Small | 0.6234 | 0.6264 | 0.6243 | 0.6247 |
| EXP-005, MobileNetV3-Large | 0.6511 | 0.6574 | 0.6470 | 0.6518 |

The gain is +0.0271 with a 95% camera-level interval of +0.0162 to
+0.0751. It stays positive when any single camera is left out (+0.022
to +0.040). The macro F1 of the classifier without the filter rose
from 0.6245 to 0.6444.

### 9.2 Results by Species

F1 values are means over three seeds for the two-stage system.

| Class | Frames | EXP-003 | EXP-005 | Difference |
|-------|-------:|--------:|--------:|-----------:|
| Empty | 14,982 | 0.978 | 0.974 | -0.004 |
| Zebra | 242 | 0.774 | 0.906 | +0.132 |
| Elephant | 152 | 0.781 | 0.858 | +0.077 |
| Thomson's gazelle | 1,096 | 0.856 | 0.846 | -0.010 |
| Lion | 160 | 0.823 | 0.820 | -0.003 |
| Hartebeest | 63 | 0.696 | 0.778 | +0.082 |
| Spotted hyena | 80 | 0.698 | 0.745 | +0.047 |
| Reedbuck | 51 | 0.484 | 0.689 | +0.205 |
| Giraffe | 93 | 0.650 | 0.599 | -0.051 |
| Buffalo | 54 | 0.507 | 0.588 | +0.081 |
| Grant's gazelle | 134 | 0.509 | 0.531 | +0.022 |
| Warthog | 76 | 0.553 | 0.325 | -0.228 |
| Guineafowl | 68 | 0.164 | 0.137 | -0.027 |

The share of animals with the correct species rose from 75.4% to
79.0%.

### 9.3 Error Analysis

This analysis was not planned and is exploratory. It does not change
the decision.

- **Warthog:** Recall is almost unchanged (0.491 and 0.496), but
  precision fell from 0.638 to 0.243. The number of empty frames
  labelled as warthog rose from 6 to 87 per seed. Camera J12
  provides 70 of them.
- **Other false labels on empty frames:** Camera T13 provides 127 of
  135 false guineafowl labels and camera I05 provides 76 of 82 false
  giraffe labels. The errors depend strongly on the background of
  single cameras.
- **Animals labelled as empty:** 11.3% of the animals, compared with
  13.9% in EXP-003. The rule of section 7.4 therefore remains
  necessary: the species classifier must not delete frames.

## 10. Test Protocol of the Species Classifier

This section was written before the latency measurement, before the
species classifier was frozen and before any species prediction on the
test split.

### 10.1 Relation to Section 4

Section 4 states that no other model is evaluated on the test split.
That rule prevents the comparison of several empty-frame filters on
test data. The species classifier solves a different task and receives
one test evaluation of its own. The filter is not evaluated again: its
saved test scores are reused, and its threshold remains unchanged.

### 10.2 Protocol

- Only the classifier selected by the rule in section 8.3 is
  evaluated, once, on all 19,650 test images from 25 unseen cameras.
  The seed with the highest two-stage macro F1 on the validation
  split is used.
- The primary metric is macro F1 over the 12 species for the two-stage
  system. Frames that the filter rejects count as empty.
- The goal is a macro F1 of at least 0.60. The point estimate decides
  whether the goal is met.
- The 95% interval comes from 10,000 resamples of the test cameras.
- Secondary results are precision, recall and F1 per class, the
  confusion matrix, macro F1 with merged gazelle species, macro F1
  without the filter, and the share of animals with the correct
  species.
- The model, the threshold and the goal are not changed after the
  evaluation. The result is reported regardless of the outcome.

### 10.3 Limitations Known in Advance

- The species distribution of the test labels and the test result of
  the filter are already known from section 5. No species prediction
  on the test split has been made.
- Rare species have few test frames: buffalo 12, elephant 23,
  guineafowl 48. Their F1 values will be uncertain, and each species
  has the same weight in the macro F1.
- The validation value is optimistic, because three experiments, the
  epochs and the seed were selected on the validation split.

## 11. Latency and Selection of the Species Classifier

The latency was measured on 28 December 2026 with the device, runtime,
20 images and four rounds of section 2.5, using four threads. The
Raspberry Pi 5 had no heatsink and no fan. The species models had the
architectures of EXP-003 and EXP-005 with untrained weights.

### 11.1 Latency

All values are milliseconds.

| Model | Inference median | Inference p95 | Two-stage p95 |
|-------|-----------------:|--------------:|--------------:|
| EXP-003, MobileNetV3-Small | 16.3 | 20.8 | 110.8 |
| EXP-005, MobileNetV3-Large | 48.6 | 59.6 | 149.6 |

The two-stage value is the sum defined in section 8.3. The p95 of the
filter pipeline was 90.1 ms and stayed below its budget of 100 ms.

### 11.2 Decision

EXP-005 meets the budget of 200 ms. It also met the macro F1 condition
in section 9.1, so it is selected. Seed 43 has the highest two-stage
macro F1 on the validation split.

The exported float32 model reached 0.6572 on the validation split
(95% interval 0.5723 to 0.7390). The label of 17 of 17,251 images
changed compared with the FP16 evaluation, and macro F1 changed by
-0.0003. The settings are frozen in `configs/species_classifier.json`.

### 11.3 Thermal Limits

The temperature rose from 46.9 °C to 82.6 °C. The device reported
frequency capping and throttling from the third round on, but no low
voltage. The p95 of the EXP-005 inference rose from 48.3 ms in the first
round to 59.8 ms in the last round. The sum of the slowest rounds of
both stages is 158.1 ms, which also meets the budget.

The values therefore include thermal throttling under continuous load. A
camera trap has pauses between photos, but a closed housing removes less
heat. The effect of a cooler, sustained operation and energy use were
not measured.

## 12. Test Results of the Species Classifier

The test evaluation ran once on 28 December 2026 at commit `c64478b`.
The model, threshold and goal followed the protocol in section 10. The
goal was met.

| Metric | Validation | Test | 95% camera-level interval, test |
|--------|-----------:|-----:|--------------------------------:|
| Macro F1, two-stage system | 0.6572 | 0.6397 | 0.5694 to 0.7022 |

| Goal | Result | Status |
|------|-------:|--------|
| Macro F1 of at least 0.60 | 0.6397 | Met |

The lower limit of the interval lies below 0.60. The point estimate
meets the goal, but the data do not exclude a lower value for other
cameras.

| Secondary metric | Test |
|------------------|-----:|
| Macro F1 without the filter | 0.6370 |
| Macro F1 with merged gazelle species | 0.6611 |
| Animals with the correct species | 77.4% |
| Animals removed by the filter | 1.6% |
| Forwarded animals labelled as empty | 7.6% |

### 12.1 Results by Species

| Class | Frames | Cameras | Precision | Recall | F1 | Validation F1 |
|-------|-------:|--------:|----------:|-------:|---:|--------------:|
| Empty | 16,724 | 25 | 0.984 | 0.982 | 0.983 | 0.974 |
| Zebra | 644 | 15 | 0.983 | 0.797 | 0.880 | 0.908 |
| Thomson's gazelle | 1,408 | 19 | 0.817 | 0.849 | 0.833 | 0.815 |
| Lion | 118 | 11 | 0.719 | 0.780 | 0.748 | 0.808 |
| Warthog | 161 | 16 | 0.690 | 0.745 | 0.716 | 0.362 |
| Giraffe | 74 | 12 | 0.679 | 0.716 | 0.697 | 0.598 |
| Elephant | 23 | 5 | 0.607 | 0.739 | 0.667 | 0.866 |
| Spotted hyena | 128 | 21 | 0.643 | 0.648 | 0.646 | 0.750 |
| Hartebeest | 57 | 11 | 0.581 | 0.632 | 0.605 | 0.789 |
| Buffalo | 12 | 4 | 0.474 | 0.750 | 0.581 | 0.602 |
| Guineafowl | 48 | 7 | 0.410 | 0.896 | 0.562 | 0.169 |
| Grant's gazelle | 191 | 15 | 0.420 | 0.466 | 0.442 | 0.527 |
| Reedbuck | 62 | 10 | 0.395 | 0.242 | 0.300 | 0.690 |

### 12.2 Error Analysis

This analysis was performed after the evaluation and is exploratory.

- **Reedbuck:** Only 15 of 62 frames were correct. 33 were labelled as
  Thomson's gazelle and 8 as Grant's gazelle. One camera (E03) provides
  39 of the 62 frames.
- **Gazelles:** 65 of 191 Grant's gazelles were labelled as Thomson's
  gazelle, and 75 Thomson's gazelles as Grant's gazelle.
- **False labels on empty frames:** The species model labelled 5,274 of
  the 5,571 empty frames forwarded by the filter as empty. The other
  297 received a species, 144 of them Thomson's gazelle.
- **Single cameras:** Camera H01 provides 34 of 54 false warthog labels
  and 33 of 62 false guineafowl labels. No single camera decides the
  result: macro F1 stays between 0.621 and 0.655 when any one camera is
  left out.
- **Change from validation:** The F1 values of single species differ
  strongly between the splits in both directions. Results for one
  species depend on few cameras and should not be read as general
  properties of the model.

### 12.3 Conclusion

At unseen cameras the system gave 77.4% of the labelled animals the
correct species. Labels of common, distinctive species such as zebra
are more reliable than those of similar antelopes.

The species label remains additional information. If frames labelled as
empty were also deleted, the share of kept animals would fall from
98.4% to 90.9%. The filter alone therefore decides which frames are
removed.

### 12.4 Limitations

- The limitations of section 5.4 also apply here.
- Buffalo and elephant have 12 and 23 test frames. Their values are
  uncertain.
- The training used labels of whole sequences. Some errors may be
  frames without a clearly visible animal.
- The test split is no longer unseen for the species classifier. Any
  later change of the model needs new test data.

## 13. Demonstration on the Raspberry Pi 5

The demonstration ran on 28 and 29 December 2026 with
`scripts/run_camera_trap.py` and the frozen models. The device had no
heatsink and no fan. The demonstration checks the software on the
device. It does not measure accuracy.

### 13.1 Photo Folder

40 test photos were drawn at random with a fixed seed: 20 with an animal
and 20 without. The decision and label matched the saved test
predictions of the workstation for all 40 photos. The largest difference
of an animal score was 0.000006.

| Photos | Count | Mean time per photo |
|--------|------:|--------------------:|
| Removed by the filter | 17 | 81 ms |
| Kept and labelled | 23 | 150 ms |

### 13.2 Live Camera

Six photos were taken with an IMX219 camera module at 2048 × 1434
pixels and intervals of 10 seconds. All six were captured, classified
and reported without an error. The processing took 76 to 181 ms per
photo and does not include the capture.

The scenes were indoors and outside the training domain, so the labels
have no scientific value. Field operation, night photos with infrared
light and long runs were not tested.
