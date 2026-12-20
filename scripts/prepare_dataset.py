"""Prepare the WildSentinel dataset manifest."""

import json
from pathlib import Path

from wildsentinel.config import load_config
from wildsentinel.data.metadata import load_metadata
from wildsentinel.data.sequences import group_images_by_sequence
from wildsentinel.data.labels import (
    build_sequence_labels,
    filter_sequence_labels,
)
from wildsentinel.data.records import build_records
from wildsentinel.data.split import split_locations, split_records
from wildsentinel.data.species import (
    select_top_species,
    filter_selected_species,
)
from wildsentinel.data.sampling import undersample_empty
from wildsentinel.data.manifest import write_manifest_rows
from wildsentinel.data.replacement import apply_replacements


def main() -> None:
    """Run the complete dataset preparation pipeline."""

    config = load_config("configs/dataset.json")
    sampling = config["sampling"]

    if sampling["strategy"] != "random_undersampling":
        raise ValueError("Unsupported sampling strategy")

    if not all(
        sampling[key] is True
        for key in (
            "preserve_all_animals",
            "preserve_validation",
            "preserve_test",
        )
    ):
        raise ValueError("Unsupported preservation settings")

    print("Loading metadata...")
    data = load_metadata(config["metadata_path"])

    print("Grouping sequences...")
    sequences = group_images_by_sequence(data["images"])

    print("Normalizing labels...")
    labels = build_sequence_labels(
        data["annotations"],
        data["categories"],
    )

    filtered = filter_sequence_labels(labels)

    print("Building records...")
    records = build_records(sequences, filtered)

    print("Splitting camera locations...")
    locations = split_locations(
        records,
        config["split_ratios"],
        config["seed"],
    )

    splits = split_records(records, locations)

    print("Selecting species...")
    species = select_top_species(
        splits["train"],
        config["num_species"],
    )

    selected = {
        name: filter_selected_species(group, species)
        for name, group in splits.items()
    }

    print("Applying undersampling...")
    final = {
        "train": undersample_empty(
            selected["train"],
            sampling["train_size"],
            config["seed"],
        ),
        "val": selected["val"],
        "test": selected["test"],
    }

    total = sum(len(group) for group in final.values())

    if total != config["sample_size"]:
        raise ValueError(f"Unexpected dataset size: {total}")

    for key in ("sequence_id", "file_name"):
        unique = {
            record[key]
            for group in final.values()
            for record in group
        }

        if len(unique) != total:
            raise ValueError(f"Duplicate {key} detected")

    print("Preparing ordered manifest...")

    ordered = [
        {
            "split": split_name,
            "sequence_id": record["sequence_id"],
            "location": record["location"],
            "file_name": record["file_name"],
            "label": record["label"],
        }
        for split_name in ("train", "val", "test")
        for record in sorted(
            final[split_name],
            key=lambda item: item["sequence_id"],
        )
    ]

    print("Applying verified replacements...")

    replacement_path = Path("configs/replacements.json")

    replacements = json.loads(
        replacement_path.read_text(encoding="utf-8")
    )

    if len(replacements) != 16:
        raise ValueError("Unexpected replacement count")

    eligible = {
        (
            record["file_name"],
            record["sequence_id"],
            record["location"],
        )
        for record in selected["train"]
        if record["label"] == "empty"
    }

    for item in replacements:
        candidate = (
            item["new_file"],
            item["new_sequence"],
            item["location"],
        )

        if candidate not in eligible:
            raise ValueError("Invalid replacement candidate")

    updated = apply_replacements(ordered, replacements)

    if len(updated) != config["sample_size"]:
        raise ValueError("Unexpected final manifest size")

    output = Path(config["output_dir"]) / "manifest.csv"

    print("Writing manifest...")
    count = write_manifest_rows(updated, output)

    print(f"Replacements applied: {len(replacements)}")

    print("\nDataset preparation complete")

    for name, group in final.items():
        print(f"{name}: {len(group):,}")

    print(f"Species: {len(species)}")
    print(f"Total records: {count:,}")
    print(f"Manifest: {output}")


if __name__ == "__main__":
    main()
