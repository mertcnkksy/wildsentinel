"""Snapshot Serengeti metadata loading utilities."""

import json
from pathlib import Path
from typing import Any


def load_metadata(path: str | Path) -> dict[str, Any]:
    """Load and validate Snapshot Serengeti metadata."""

    metadata_path = Path(path)

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Metadata must be a JSON object")

    required_keys = {"images", "annotations", "categories"}
    missing_keys = required_keys - data.keys()

    if missing_keys:
        raise ValueError(
            f"Missing metadata keys: {sorted(missing_keys)}"
        )

    for key in required_keys:
        if not isinstance(data[key], list):
            raise ValueError(f"{key} must be a list")

    return data
