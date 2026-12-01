#!/usr/bin/env python3
"""Evaluate cross-source geographic prior alignment (Eq. 5) and warm-start M_0.

Compares four policies from Section V-E & Table X using `RevisitMemoryPipeline`
and `RegionEvaluator`:
  1. cold_start       : Label-free Revisit Memory (M_0 = empty, online updates)
  2. static_prior     : Frozen external prior (no online updates) + short-term score
  3. warm_unaligned   : Warm-start M_0 with shifted external prior (no FFT alignment)
  4. warm_fft_aligned : Warm-start M_0 after label-free Eq. (5) FFT alignment (R=8 px)

Examples:
  # Self-contained synthetic cross-source 4-px (16 m) shift benchmark
  python scripts/eval_geoprior_fft.py --synthetic --shift-px 4

  # Align a single real pair of roof-quality .npy and binary prior .npy rasters
  python scripts/eval_geoprior_fft.py --roof-map S1.npy --prior-mask B_geo.npy --radius 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revisit_memory import (
    RevisitMemoryPipeline,
    RegionEvaluator,
    estimate_fft_shift,
    translate_array,
)
from revisit_memory.models.classic_detectors import cva_change_map
from scripts.demo_synthetic_revisit import build_synthetic_stream


def run_synthetic_geoprior_benchmark(shift_px: int = 4, radius: int = 8, seed: int = 42) -> None:
    frames = build_synthetic_stream(n_months=12, size=384, n_initial=120, new_per_month=12, seed=seed)
    _, _, _, gt0, cand0, q0 = frames[0]
    true_shift = (shift_px, -shift_px)
    shifted_prior = translate_array(gt0, true_shift)
    roof_map_t1 = q0[cand0]

    est_shift, elapsed_ms = estimate_fft_shift(roof_map_t1, shifted_prior > 0, radius=radius)
    residual = (true_shift[0] + est_shift[0], true_shift[1] + est_shift[1])
    print(f"FFT Cross-Source Alignment (Eq. 5, R={radius} px)")
    print(f"  Injected shift  : {true_shift} px")
    print(f"  Estimated shift : {est_shift} px (residual = {residual} px, runtime = {elapsed_ms:.2f} ms)\n")

    scorer = lambda cur, past: cva_change_map(cur, past, np.ones(cur.shape[:2], dtype=bool))

    configs = [
        ("cold_start (M0=empty)", None, False, True),
        ("static_prior (no write)", gt0, False, False),
        ("warm_unaligned (16 m shift)", shifted_prior, False, True),
        ("warm_fft_aligned (Eq. 5)", shifted_prior, True, True),
    ]

    print(f"{'Policy':28s} | {'P@1':>6s} | {'P@5':>6s} | {'R@10':>6s} | {'Repeat@10':>9s} | {'Old@10':>7s}")
    print("-" * 78)
    for label, prior, do_fft, write_back in configs:
        pipe = RevisitMemoryPipeline(admission_threshold=0.6, max_lags=3, map_mode="exact")
        if prior is not None:
            pipe.warm_start_with_prior(prior, roof_map_t1, align_fft=do_fft, search_radius=radius)
        ev = RegionEvaluator(budgets=(1, 5, 10))
        for t, rgb, valid, gt_id, cand_id, q in frames:
            out = pipe.step(
                t, rgb, valid, cand_id, q, budget_k=10, pair_scorer=scorer, write_back=write_back
            )
            ev.update(t, t == 0, t > 0, gt_id, valid, cand_id, out["ranked_ids"])
        s = ev.summarize()
        m = s["metrics"]
        comp = s["composition_at_10"]
        print(
            f"{label:28s} | {100*m['P@1']:5.1f}% | {100*m['P@5']:5.1f}% | "
            f"{100*m['R@10']:5.1f}% | {100*comp['repeat']:8.1f}% | {100*comp['old']:6.1f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate label-free FFT geographic prior alignment (Eq. 5).")
    ap.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic benchmark.")
    ap.add_argument("--shift-px", type=int, default=4, help="Synthetic cross-source shift in pixels (default 4 px = 16 m).")
    ap.add_argument("--radius", type=int, default=8, help="FFT search radius in pixels (default 8 px).")
    ap.add_argument("--roof-map", type=Path, default=None, help="Path to S_1 calibrated roof-quality raster (.npy).")
    ap.add_argument("--prior-mask", type=Path, default=None, help="Path to B_geo binary external building raster (.npy).")
    args = ap.parse_args()

    if args.roof_map is not None and args.prior_mask is not None:
        s1 = np.load(args.roof_map).astype(np.float32)
        b_geo = np.load(args.prior_mask) > 0
        shift, ms = estimate_fft_shift(s1, b_geo, radius=args.radius)
        print(f"Estimated shift (dy, dx) = {shift} px | runtime = {ms:.2f} ms")
        return

    run_synthetic_geoprior_benchmark(shift_px=args.shift_px, radius=args.radius)


if __name__ == "__main__":
    main()
