# Dataset Preparation

## 1. Dataset

WildSentinel uses Snapshot Serengeti Season 1,
provided through the LILA BC repository.

Source: https://lila.science/datasets/snapshot-serengeti

| Metric | Count |
|---|---:|
| Original images | 411,414 |
| Annotations | 412,858 |
| Categories | 61 |
| Camera locations | 168 |
| Unique sequences | 148,226 |

## 2. Representative Frame Selection

Camera traps produce sequences of temporally
related images.

To reduce redundancy, one representative frame
was selected from each sequence.

Frames were sorted by frame number and filename.
The middle frame was selected deterministically.

This reduced the candidate image count by 63.97%.

Sequence-level labels may introduce label noise
when animals are absent from the selected frame.

## 3. Label Normalization

The following categories were merged into lion:

- lionmale
- lionfemale
- lioncub

Human, fire, otherbird, rodents, reptiles and
insectspider categories were excluded.

Sequences containing multiple distinct normalized
categories were also excluded.

Remaining records: 144,950.

## 4. Camera-Based Splitting

Camera locations were partitioned using seed 42.

| Split | Locations | Records |
|---|---:|---:|
| Train | 118 | 107,290 |
| Validation | 25 | 17,560 |
| Test | 25 | 20,100 |

No camera location was shared between splits.

This protocol evaluates generalization to previously
unseen camera locations.

## 5. Species Selection

The 12 most frequent animal categories were selected
using training records exclusively.

After filtering, 142,492 records remained,
including 19,955 animal records.

## 6. Random Undersampling

The original training subset contained 105,591
records, of which 90,831 were empty.

Random undersampling without replacement was
applied exclusively to empty training records.

The training size was set to 42,000 to retain the
original training budget while preserving every
eligible animal record.

Validation and test records were retained in full
after species filtering.

The final dataset size follows directly from:

42,000 + 17,251 + 19,650 = 78,901

This approach aims to reduce class imbalance and
computational requirements while preserving rare
animal examples and evaluation distributions.

The effect on model performance remains to be
evaluated experimentally.

## 7. Final Dataset Distribution

| Split | Empty | Animal | Total |
|---|---:|---:|---:|
| Train | 27,240 | 14,760 | 42,000 |
| Validation | 14,982 | 2,269 | 17,251 |
| Test | 16,724 | 2,926 | 19,650 |
| Total | 58,946 | 19,955 | 78,901 |

## 8. Integrity Checks

- Unique sequence identifiers: 78,901
- Duplicate sequence identifiers: 0
- Lost eligible animal records: 0
- Shared camera locations: 0
- Random seed: 42

## 9. Limitations

The dataset covers a single season and a restricted
set of animal categories.

Some species have limited test support.

Sequence-level annotations do not guarantee that
the selected frame visibly contains the animal.

Undersampling changes the training class distribution.
Classification thresholds will be selected using
validation data.

All counts describe selected metadata records.
Image download and decoding verification are pending.

## 10. Camera Location Retention

The original dataset contained 168 camera locations.
After filtering and random undersampling, 167 locations
remained represented in the final manifest.

Camera I11 was assigned to the training partition and
originally contained 11 images:

- 6 empty images
- 5 human images
- 0 animal images

After sequence grouping and label filtering, two
eligible empty sequences remained.

Neither sequence was selected during random
undersampling with seed 42.

Consequently, I11 was absent from the final manifest.

No eligible animal records were lost during this
process. Validation and test partitions were unchanged.

| Partition | Assigned locations | Final locations |
|---|---:|---:|
| Train | 118 | 117 |
| Validation | 25 | 25 |
| Test | 25 | 25 |
| Total | 168 | 167 |

## Corrupted Image Handling

### Detection

During the full-resolution image download, 16 out of 78,901
selected images repeatedly failed JPEG validation.

All affected samples belonged to the training split and
were labeled as empty.

| Camera | Invalid images | Available candidates |
|--------|---------------:|---------------------:|
| I03    | 6              | 1,447                |
| N08    | 3              | 189                  |
| O05    | 7              | 1,422                |
| Total  | 16             | 3,058                |

### Replacement Strategy

Invalid images were replaced using a deterministic candidate
selection procedure with a random seed of 42.

Each replacement satisfied the following constraints.

- Same camera location as the original sample.
- Same empty class label.
- Training split membership.
- Previously unused sequence identifier.
- Previously unused image file.
- Successful JPEG decoding.

No validation or test samples were modified.
No animal samples were removed or replaced.

The replacement mapping is stored in
`configs/replacements.json`.

### Reproducibility

The original manifest was preserved before applying replacements.

Repeated execution of the replacement procedure produced
an identical final manifest, verified through SHA-256 checksums.

| Artifact | SHA-256 |
|----------|---------|
| Original manifest | `b59a01f62da120d36febb1501458f03acf52773d29481ef6eeb2fce2c05c64b6` |
| Final manifest | `2ed20f70fd9f97ac52e4ab1bbda9ccb80c3b0372e79ef336fa3a4caae33a804b` |
| Replacement mapping | `29507af5d9a589cad006c607f9cec123efba33b080a4bbecc423afa571e02f66` |

## Final Dataset Integrity

A complete image integrity check was performed after
applying all replacements.

| Metric | Result |
|--------|-------:|
| Total images | 78,901 |
| Valid images | 78,901 |
| Missing images | 0 |
| Corrupted images | 0 |
| Replaced images | 16 |
| Dataset size | 46.929 GiB |
| Verification time | 347.64 seconds |
| Image integrity rate | 100.00% |

The integrity check confirms file availability and JPEG
decodability. Annotation accuracy requires separate evaluation.

### Final Dataset Distribution

| Split | Empty | Animal | Total |
|-------|------:|-------:|------:|
| Train | 27,240 | 14,760 | 42,000 |
| Validation | 14,982 | 2,269 | 17,251 |
| Test | 16,724 | 2,926 | 19,650 |
| Total | 58,946 | 19,955 | 78,901 |

The replacement procedure preserved class frequencies,
camera frequencies and split sizes.

## End-to-End Manifest Reproducibility

### Experimental Setup

The dataset preparation pipeline was executed in an isolated
temporary directory using the original Snapshot Serengeti S01
metadata and the project configuration files.

The experiment regenerated the manifest without requiring
previously downloaded images or an existing manifest.

The pipeline automatically applied all 16 predefined replacements
before writing the final manifest.

### Experimental Results

| Metric | Result |
|--------|-------:|
| Input image metadata records | 411,414 |
| Training records | 42,000 |
| Validation records | 17,251 |
| Test records | 19,650 |
| Total output records | 78,901 |
| Animal species | 12 |
| Automatic replacements | 16 |
| Manifest generation time | 5.49 seconds |
| SHA-256 match | Passed |
| Byte-level equality | Passed |
| Existing manifest preserved | Passed |
| Temporary directory cleanup | Passed |

### Deterministic Processing

Reproducibility is supported by the following mechanisms.

- Fixed random seed of 42.
- Deterministic representative frame selection.
- Camera-based dataset partitioning.
- Training-only species selection.
- Deterministic empty-frame undersampling.
- Version-controlled replacement mapping.
- Stable manifest row ordering.
- Atomic manifest writing with read-back verification.

### Verification Scope

The regenerated manifest was byte-for-byte identical to the
previously validated manifest.

The experiment demonstrates manifest reproducibility in the
tested software environment. Image downloading, model training
and cross-platform reproducibility require separate verification.

The reported generation time excludes image downloading and
full-resolution JPEG integrity verification.
