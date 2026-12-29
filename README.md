# WildSentinel

WildSentinel is an edge AI system for camera traps. It runs on a
Raspberry Pi 5, removes empty photos and labels the remaining ones with
one of 12 animal species.

Camera traps take many photos without an animal, for example when grass
moves in the wind. WildSentinel sorts them on the device, without a GPU
or a network connection.

```mermaid
flowchart LR
    A[Photo] --> B[Crop and resize<br/>480 × 336]
    B --> C{Empty-frame filter<br/>MobileNetV3-Small}
    C -->|empty| D[Removed]
    C -->|animal| E[Species classifier<br/>MobileNetV3-Large]
    E --> F[Kept with label]
```

Only the filter decides whether a photo is removed. The species label is
additional information. In the program, "removed" is a mark in the
report: source photos are never deleted.

![Six camera-trap photos with the decisions of the system](docs/images/examples.jpg)

Photos processed on the Raspberry Pi 5. They were picked by hand to show
each kind of outcome, including errors, and do not measure accuracy.
Photos: Snapshot Serengeti, see [Data](#data).

## Results

Each model was evaluated once on 19,650 test photos from 25 cameras that
were not used for training or model selection. The goals were set before
the evaluation.

| Goal | Test result | 95% interval | Status |
|------|------------:|-------------:|--------|
| Filter keeps at least 95% of the animals | 98.4% | 97.6% to 98.9% | Met |
| Filter removes at least 60% of the photos | 57.0% | 41.5% to 69.5% | Not met |
| Species macro F1 of at least 0.60 | 0.640 | 0.569 to 0.702 | Met |

The system gave 77.4% of the animals the correct species.

| Species | Test photos | F1 | Species | Test photos | F1 |
|---------|------------:|---:|---------|------------:|---:|
| Zebra | 644 | 0.88 | Spotted hyena | 128 | 0.65 |
| Thomson's gazelle | 1,408 | 0.83 | Hartebeest | 57 | 0.61 |
| Lion | 118 | 0.75 | Buffalo | 12 | 0.58 |
| Warthog | 161 | 0.72 | Guineafowl | 48 | 0.56 |
| Giraffe | 74 | 0.70 | Grant's gazelle | 191 | 0.44 |
| Elephant | 23 | 0.67 | Reedbuck | 62 | 0.30 |

![Confusion matrix of the test evaluation](docs/images/confusion-matrix.png)

Each row shows how the photos of one true label were decided, in percent.
Photos removed by the filter count as "No animal". Blank cells are shares
that round to zero.

### Latency on the Raspberry Pi 5

| Stage | 95th percentile | Budget |
|-------|----------------:|-------:|
| Preprocessing and filter | 90 ms | 100 ms |
| Both stages | 150 ms | 200 ms |

The models run with ONNX Runtime on four CPU threads in float32. The
board had no heatsink or fan and reached 82.6 °C, so the values include
thermal throttling.

## Method

- **Separate cameras:** The 78,901 photos of the training, validation
  and test splits come from 117, 25 and 25 different cameras. The test
  result therefore describes locations the models have not seen.
- **Rules before results:** Hypotheses, decision rules, budgets and test
  goals were committed before the corresponding results.
- **Repeated training:** Models were compared with three random seeds
  each, not with a single run.
- **Uncertainty by camera:** Intervals resample whole cameras, because
  photos of one camera are not independent.
- **Single-use test:** The evaluation scripts refuse a second run and
  uncommitted changes.

[docs/experiments.md](docs/experiments.md) documents all five
experiments, including those that did not improve the system.

## Usage

The trained models are not part of the repository. The program expects
them in `models/` as `empty_filter` and `species_classifier`, each with
an `.onnx` and a `.json` file, and checks them against the frozen
settings in `configs/`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt onnxruntime==1.32.0

# Photos in a folder
PYTHONPATH=src .venv/bin/python scripts/run_camera_trap.py \
    --images photos --output results

# Raspberry Pi camera: 10 photos, one every 5 seconds
PYTHONPATH=src .venv/bin/python scripts/run_camera_trap.py \
    --camera --count 10 --interval 5 --output results-camera
```

The output folder contains `results.csv`, `summary.json` and
`report.html`. Use `--no-info-strip` for photos without an information
strip at the bottom.

## Development

| Step | Script |
|------|--------|
| Select and split the photos | `scripts/prepare_dataset.py` |
| Download the photos | `scripts/download_dataset.py` |
| Build the image cache | `scripts/build_image_cache.py` |
| Train the filter | `scripts/train.py` |
| Train the species classifier | `scripts/train_species.py` |
| Export and freeze the models | `scripts/export_onnx.py`, `scripts/freeze_operating_point.py`, `scripts/freeze_species_classifier.py` |
| Measure the latency | `scripts/benchmark_onnx.py` |
| Evaluate on the test split | `scripts/evaluate_test.py`, `scripts/evaluate_test_species.py` |
| Draw the figures above | `scripts/plot_readme_figures.py` |

The training environment is described in `requirements-training.txt` and
`requirements-export.txt`. Run the tests from the repository root:

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -q -b
```

Further documentation:

- [Dataset preparation](docs/dataset-preparation.md)
- [Image cache](docs/image-cache.md)
- [Experiments](docs/experiments.md)
- [Performance benchmarks](docs/performance-benchmarks.md)
- [Download performance](docs/download-performance.md)

## Limitations

- All photos come from one season of one project in the Serengeti.
  Performance in other regions is unknown.
- The share of removed photos depends strongly on the camera location.
- Similar antelopes are often confused, and rare species have few test
  photos.
- The data exclude people, rare species and photos with several species.
  A field installation would see all of them.
- Long runs, energy use and outdoor operation were not tested.

## Data

The photos come from Snapshot Serengeti, Season 1, provided by
[LILA BC](https://lila.science/datasets/snapshot-serengeti) under the
[Community Data License Agreement, Permissive, Version 1.0](https://cdla.dev/permissive-1-0/).
The dataset is not part of this repository. The six photos in
`docs/images/examples.jpg` come from it. They were reduced in size and
arranged with captions.

> Swanson AB, Kosmala M, Lintott CJ, Simpson RJ, Smith A, Packer C
> (2015). Snapshot Serengeti, high-frequency annotated camera trap
> images of 40 mammalian species in an African savanna. *Scientific
> Data* 2: 150026. https://doi.org/10.1038/sdata.2015.26

## License

The code is released under the [MIT License](LICENSE). The example
photos remain under the license of the dataset.
