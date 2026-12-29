"""Draw the figures of the README from saved results.

Example, run from the repository root:

    python scripts/plot_readme_figures.py \
        --demo data/demo/pi5/20261228-232947/photos

The script only reads saved results and runs no model. The example photos
were picked by hand from the demonstration to show each kind of outcome.
"""

import argparse
import csv
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from PIL import Image


# Similar species are neighbours, so their confusions lie close together.
NAMES = {
    "empty": "No animal",
    "zebra": "Zebra",
    "gazellethomsons": "Thomson's gazelle",
    "gazellegrants": "Grant's gazelle",
    "reedbuck": "Reedbuck",
    "hartebeest": "Hartebeest",
    "lion": "Lion",
    "hyenaspotted": "Spotted hyena",
    "warthog": "Warthog",
    "giraffe": "Giraffe",
    "elephant": "Elephant",
    "buffalo": "Buffalo",
    "guineafowl": "Guineafowl",
}

EXAMPLES = (
    ("S1_C05_R3_PICT2094.JPG", "Correct"),
    ("S1_E09_R2_PICT1326.JPG", "Correct"),
    ("S1_H07_R1_PICT0074.JPG", "Correct"),
    ("S1_T12_R1_PICT5928.JPG", "Correct"),
    ("S1_C06_R1_PICT0069.JPG", "False alarm of the filter"),
    ("S1_H07_R1_PICT0356.JPG", "Wrong, the animal is a warthog"),
)


def draw_confusion_matrix(summary: dict, path: Path) -> None:
    """Show the share of each decision within every true label."""

    classes = list(summary["by_class"])
    order = [classes.index(name) for name in NAMES]
    counts = np.array(summary["confusion_matrix"])[np.ix_(order, order)]
    totals = counts.sum(axis=1)
    shares = 100 * counts / totals[:, None]
    labels = list(NAMES.values())
    positions = range(len(labels))

    figure, axes = plt.subplots(figsize=(8.6, 7.4), layout="constrained")
    image = axes.imshow(shares, cmap="Blues", vmin=0, vmax=100)

    for row, column in np.argwhere(np.round(shares) >= 1):
        axes.text(
            column, row, f"{shares[row, column]:.0f}",
            ha="center", va="center", fontsize=9,
            color="white" if shares[row, column] > 68 else "black",
        )

    axes.set_xticks(
        positions, labels, rotation=45, ha="right", rotation_mode="anchor"
    )
    axes.set_yticks(positions, [
        f"{label} ({total:,})" for label, total in zip(labels, totals)
    ])
    axes.set_xlabel("Decision of the system")
    axes.set_ylabel("True label (test photos)")
    axes.set_title(
        "Reedbuck and Grant's gazelle are often labelled as "
        "Thomson's gazelle", loc="left",
    )
    bar = figure.colorbar(image, ax=axes, shrink=0.6, pad=0.02)
    bar.set_label("Share of the photos of a true label (%)")
    bar.outline.set_visible(False)
    figure.savefig(path)
    plt.close(figure)


def draw_examples(folder: Path, path: Path) -> None:
    """Show demonstration photos with the decision of the device."""

    with (folder / "results.csv").open(encoding="utf-8") as stream:
        records = {
            row["file"]: (index, row)
            for index, row in enumerate(csv.DictReader(stream))
        }

    figure, grid = plt.subplots(
        2, 3, figsize=(8.6, 5.4), layout="constrained"
    )

    for axes, (name, check) in zip(grid.flat, EXAMPLES):
        index, record = records[name]

        with Image.open(folder / "thumbnails" / f"{index:05}.jpg") as photo:
            axes.imshow(np.asarray(photo), interpolation="lanczos")

        if record["decision"] == "removed":
            title = "Removed as empty"
        else:
            label = (
                "no clear animal" if record["label"] == "empty"
                else NAMES[record["label"]]
            )
            title = f"Kept: {label} ({float(record['probability']):.0%})"

        axes.set_title(title, loc="left")
        axes.set_xlabel(check, loc="left")
        axes.set_xticks([])
        axes.set_yticks([])
        axes.spines[:].set_visible(False)

    figure.savefig(path, pil_kwargs={"quality": 88})
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--summary", type=Path,
        default=Path("data/experiments/test/species-classifier/"
                     "test_summary.json"))
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/images"))
    arguments = parser.parse_args()

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "savefig.dpi": 170,
    })
    arguments.output.mkdir(parents=True, exist_ok=True)
    summary = json.loads(arguments.summary.read_text(encoding="utf-8"))
    draw_confusion_matrix(summary, arguments.output / "confusion-matrix.png")
    draw_examples(arguments.demo, arguments.output / "examples.jpg")
    print(f"Saved: {arguments.output}")


if __name__ == "__main__":
    main()
