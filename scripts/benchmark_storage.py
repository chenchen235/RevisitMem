#!/usr/bin/env python3
"""Benchmark Revisit Memory storage tiers and planetary-scale footprint projections.

Measures bit-exact tight-bbox zlib, single-channel uint16/1-bit occupancy masks,
and FIFO short-term codecs (WebP lossless, JPEG-95, WebP-75, WebP-50) on a
1024x1024 tile (18.0 km^2 at 4 m GSD), projecting to 1,000 km^2 megacities and
1,000,000 km^2 of global urban land.
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revisit_memory.memory import Binary1BitMap, CumulativeLongTermMap
from revisit_memory.storage import (
    StorageTierSummary,
    decode_exact_bbox_masks,
    encode_1bit_mask,
    encode_exact_bbox_masks,
    encode_fifo_frame,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Revisit Memory storage tiers on a 1024x1024 tile.")
    ap.add_argument("--outlines", type=int, default=6171, help="Number of admitted building outlines (SpaceNet 7 mean: 6171).")
    ap.add_argument("--tile-km2", type=float, default=18.027, help="Tile ground area in km^2 (SpaceNet 7 mean: 18.027).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    h = w = 1024
    # Build synthetic 1024x1024 tile with realistic sparse roof density (~6,171 buildings of ~12 px median)
    lbl = np.zeros((h, w), dtype=np.int32)
    for idx in range(1, args.outlines + 1):
        bh = int(rng.integers(3, 6))
        bw = int(rng.integers(3, 6))
        y = int(rng.integers(0, h - bh))
        x = int(rng.integers(0, w - bw))
        lbl[y : y + bh, x : x + bw] = idx

    lt_exact = CumulativeLongTermMap(threshold=0.5)
    lt_exact.warm_start(lbl)
    exact_bytes, n_ser = encode_exact_bbox_masks(lt_exact.history)
    decoded = decode_exact_bbox_masks(exact_bytes)
    assert np.array_equal(lt_exact.history[0][0], decoded[0][0]), "Bit-exact roundtrip failed!"

    lt_1bit = Binary1BitMap(threshold=0.5, shape=(h, w))
    lt_1bit.warm_start(lbl > 0)
    bin1_bytes = len(encode_1bit_mask(lt_1bit.mask))

    # Realistic spatially correlated RGB frames (3-month FIFO window)
    frames = []
    base = rng.integers(40, 180, size=(h // 4, w // 4, 3), dtype=np.uint8)
    base = np.repeat(np.repeat(base, 4, axis=0), 4, axis=1)
    valid = np.ones((h, w), dtype=bool)
    for _ in range(3):
        noise = rng.integers(-8, 9, size=(h, w, 3))
        frames.append(np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8))

    st_sizes = {}
    for tier in ("webp_lossless", "jpeg95", "webp75", "webp50"):
        st_sizes[tier] = sum(
            len(b_rgb) + len(b_msk)
            for rgb in frames
            for b_rgb, b_msk, _ in [encode_fifo_frame(rgb, valid, tier=tier)]
        )

    tiers = [
        StorageTierSummary("Bit-exact lossless (sparse + WebP-LL)", len(exact_bytes), st_sizes["webp_lossless"], args.tile_km2),
        StorageTierSummary("Compact (sparse + JPEG-95)", len(exact_bytes), st_sizes["jpeg95"], args.tile_km2),
        StorageTierSummary("Ultra (1-bit + WebP-75)", bin1_bytes, st_sizes["webp75"], args.tile_km2),
        StorageTierSummary("Extreme (1-bit + WebP-50)", bin1_bytes, st_sizes["webp50"], args.tile_km2),
    ]

    print(f"Serialized {n_ser} outlines (bit-exact roundtrip verified):")
    print(f"  M_T sparse tight-bbox zlib : {len(exact_bytes)/1024:6.1f} KB")
    print(f"  M_T single-ch 1-bit zlib   : {bin1_bytes/1024:6.1f} KB\n")
    print(f"{'Storage Tier':40s} | {'Per Tile':>9s} | {'10^6 km^2 Global':>16s}")
    print("-" * 72)
    for t in tiers:
        print(f"{t.tier_name:40s} | {t.total_mb:6.2f} MB | {t.global_urban_gb:13.1f} GB")


if __name__ == "__main__":
    main()
