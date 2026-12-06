"""Loader for the geographically disjoint 59-region SpaceNet 7 benchmark split."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_SPLIT_FILE = Path(__file__).resolve().parents[2] / "splits" / "spacenet7_59regions_splits.json"


def load_spacenet7_splits(path: str | Path | None = None) -> dict:
    """Return the exact 59-region SpaceNet 7 geographic split dictionary.

    Split structure:
      - `train`:            14 tiles (14 regions, 334 frames)
      - `tuning`:            4 tiles ( 4 regions,  96 frames)
      - `test_main_33`:     33 tiles (33 regions, 781 frames)
      - `test_secondary_8`:  9 tiles ( 8 regions, 212 frames)
    """
    split_path = Path(path) if path is not None else DEFAULT_SPLIT_FILE
    return json.loads(split_path.read_text(encoding="utf-8"))
