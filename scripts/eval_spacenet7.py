#!/usr/bin/env python3
"""SpaceNet 7 split inspection and online budgeted evaluation CLI."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revisit_memory.data import load_spacenet7_splits


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect SpaceNet 7 geographic splits or validate dataset layout.")
    ap.add_argument("--data-root", type=Path, default=None, help="Path to SpaceNet 7 train/ directory.")
    ap.add_argument("--split", choices=("all", "train", "tuning", "test_main_33", "test_secondary_8"), default="all")
    args = ap.parse_args()

    payload = load_spacenet7_splits()
    print(f"Dataset: {payload['dataset']}")
    print(f"Split protocol: {payload['description']}\n")
    keys = list(payload["splits"]) if args.split == "all" else [args.split]
    for k in keys:
        meta = payload["summary"][k]
        print(f"  {k:18s}: {meta['tiles']:2d} tiles | {meta['regions']:2d} regions | {meta['frames']:3d} monthly frames")

    if args.data_root is not None:
        missing = []
        for k in keys:
            for item in payload["splits"][k]:
                tile_dir = args.data_root / item["tile_id"]
                if not tile_dir.exists():
                    missing.append(item["tile_id"])
        if missing:
            print(f"\n[WARN] {len(missing)} tiles not found under {args.data_root} (first 5: {missing[:5]})")
            sys.exit(1)
        print(f"\n[OK] All requested tiles verified under {args.data_root}.")


if __name__ == "__main__":
    main()
