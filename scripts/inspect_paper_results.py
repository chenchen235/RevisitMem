#!/usr/bin/env python3
"""Inspect verified headline benchmark tables directly from saved paper JSON summaries in results/."""
from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def main() -> None:
    pk = load("pk_summary.json")
    t33 = pk["tables"]["transfer33"]
    print("=== Table II: Main SpaceNet 7 Test Set (33 regions, 3-seed mean, %) ===")
    print(f"{'Method':24s} | {'R18 P@1':>7s} {'R18 P@5':>7s} {'R18 R@10':>8s} | {'DINOv3 P@1':>10s} {'P@5':>6s} {'R@10':>6s} {'R@100':>6s}")
    print("-" * 88)
    for key, label in (
        ("current", "Current image alone"),
        ("wrong", "Other-place (1 km)"),
        ("conturban", "ContUrbanCD"),
        ("catalogue", "Long-term map only"),
        ("short", "Short-term only (J=3)"),
        ("full", "Revisit Memory (ours)"),
    ):
        r = t33["small"]["methods"][key]
        d = t33["dinov3"]["methods"][key]
        print(
            f"{label:24s} | {100*r['1']['precision']['mean']:7.1f} {100*r['5']['precision']['mean']:7.1f} "
            f"{100*r['10']['rate']['mean']:8.1f} | {100*d['1']['precision']['mean']:10.1f} "
            f"{100*d['5']['precision']['mean']:6.1f} {100*d['10']['rate']['mean']:6.1f} {100*d['100']['rate']['mean']:6.1f}"
        )

    gp = load("geoprior_summary.json")["groups"]["dinov3"]["methods"]
    print("\n=== Table X: Static External Maps vs. FFT Warm-Start (DINOv3, 33 regions, %) ===")
    for key, label in (
        ("static_100_st", "100% static baseline map + ST"),
        ("cold_start", "Revisit Memory (cold-start)"),
        ("warm_100_s0", "+ 100% baseline prior (0 px)"),
        ("warm_100_s4_unaligned", "+ 100% prior shifted 16 m (raw)"),
        ("warm_100_s4_aligned", "+ 100% prior shifted 16 m (FFT)"),
    ):
        m = gp[key]
        print(
            f"  {label:34s} | P@1={100*m['1']['precision']['mean']:5.1f} "
            f"| P@5={100*m['5']['precision']['mean']:5.1f} | R@10={100*m['10']['rate']['mean']:5.1f}"
        )

    uc = load("ultra_compress_summary.json")
    s, m = uc["sizes_mb"], uc["metrics"]
    area = uc["mean_area_km2"]
    print("\n=== Table XII: Per-Place Storage Compression Tiers (18.0 km^2/tile -> 10^6 km^2 global) ===")
    tiers = [
        ("Bit-exact lossless (sparse+WebP-LL)", s["lt_exact_bbox_zlib_tile_mb"] + s["st_webp_lossless_tile_mb"], "full_lossless"),
        ("Compact (sparse+JPEG-95)", s["lt_exact_bbox_zlib_tile_mb"] + s["st_jpeg95_tile_mb"], "exact_jpeg95"),
        ("Ultra (1-bit+WebP-75)", s["lt_bin1bit_zlib_tile_mb"] + s["st_webp75_tile_mb"], "bin1bit_webp75"),
        ("Extreme (1-bit+WebP-50)", s["lt_bin1bit_zlib_tile_mb"] + s["st_webp50_tile_mb"], "bin1bit_webp50"),
    ]
    for label, mb, mkey in tiers:
        gb = (mb / area) * 1000.0
        print(
            f"  {label:36s} | {mb:5.2f} MB/tile | {gb:5.1f} GB global | "
            f"P@1={100*m[mkey]['1']['precision']:4.1f}% P@5={100*m[mkey]['5']['precision']:4.1f}%"
        )
    print(f"  Long-term map alone (1-bit binary)   | {1000*s['lt_bin1bit_zlib_tile_mb']:5.1f} KB/tile | "
          f"{(s['lt_bin1bit_zlib_tile_mb']/area)*1000.0:5.1f} GB global")


if __name__ == "__main__":
    main()
