#!/usr/bin/env python3
"""Zero-shot cross-sensor transfer evaluation on Chengdu WorldView-2 (TSCD).

Implements the exact protocol of Section V-D & Table VII:
  - Given roof probability maps across 4 historical dates (e.g., 2016, 2018, 2020, 2022)
    produced zero-shot by a SpaceNet 7 building extractor (no retraining or tuning):
  - Same-place onset score: compares latest date (2022) against earlier same-place dates.
  - Other-place control: replaces earlier dates with another site from the split.
  - Reports top-1% positive rate, pixel average precision (AP), and 10,000-resample
    paired bootstrap 95% confidence interval.

Examples:
  # Fast synthetic verification
  python scripts/eval_tscd_zeroshot.py --synthetic

  # Evaluate saved per-site roof probability packs (.npz with `probs` (4,H,W) and `gt` (H,W))
  python scripts/eval_tscd_zeroshot.py --sites-dir /path/to/tscd_probs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revisit_memory.metrics import paired_bootstrap_ci


def pixel_average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact pixel-level Average Precision (area under precision-recall curve)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    tp = np.cumsum(y[order])
    prec = tp / np.arange(1, len(s) + 1, dtype=np.float64)
    return float(prec[y[order]].sum() / n_pos)


def onset_change_score(now_prob: np.ndarray, past_probs: np.ndarray) -> np.ndarray:
    """Pixel-wise building appearance score comparing latest date against earlier history."""
    # Maximum historical presence suppresses pre-existing roofs across earlier acquisitions
    past_max = np.max(past_probs, axis=0)
    return np.clip(now_prob - past_max, 0.0, 1.0)


def top_fraction_precision(score: np.ndarray, gt: np.ndarray, frac: float = 0.01) -> float:
    flat_s = score.ravel()
    flat_g = (gt.ravel() > 0).astype(np.float64)
    k = max(1, int(round(len(flat_s) * frac)))
    idx = np.argpartition(flat_s, -k)[-k:]
    return float(flat_g[idx].mean())


def evaluate_sites(probs_list: list[np.ndarray], gts_list: list[np.ndarray], draws: int = 10000, seed: int = 2026) -> None:
    n = len(probs_list)
    if n < 2:
        raise ValueError("Need at least 2 sites for other-place control.")

    same_top1, other_top1 = [], []
    same_scores_all, other_scores_all, gts_all = [], [], []
    for i in range(n):
        other_i = (i + 1) % n
        s_same = onset_change_score(probs_list[i][-1], probs_list[i][:-1])
        s_other = onset_change_score(probs_list[i][-1], probs_list[other_i][:-1])
        same_top1.append(top_fraction_precision(s_same, gts_list[i], frac=0.01))
        other_top1.append(top_fraction_precision(s_other, gts_list[i], frac=0.01))
        same_scores_all.append(s_same.ravel())
        other_scores_all.append(s_other.ravel())
        gts_all.append((gts_list[i] > 0).ravel())

    mean_same = float(np.mean(same_top1))
    mean_other = float(np.mean(other_top1))
    deltas = np.asarray(same_top1) - np.asarray(other_top1)
    gain = float(deltas.mean())
    ci_lo, ci_hi = paired_bootstrap_ci(deltas, n_draws=draws, seed=seed)
    ap_same = pixel_average_precision(np.concatenate(same_scores_all), np.concatenate(gts_all))
    ap_other = pixel_average_precision(np.concatenate(other_scores_all), np.concatenate(gts_all))

    print(f"Zero-Shot Cross-Sensor Transfer ({n} sites, {draws} bootstrap draws)")
    print(f"  Other-place Top-1% : {100*mean_other:5.1f}%  (AP = {ap_other:.3f})")
    print(f"  Same-place  Top-1% : {100*mean_same:5.1f}%  (AP = {ap_same:.3f})")
    print(f"  Paired gain        : +{100*gain:.1f} pts  (95% CI [{100*ci_lo:.1f}, {100*ci_hi:.1f}])")


def make_synthetic_tscd(n_sites: int = 16, size: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    probs_list, gts_list = [], []
    for _ in range(n_sites):
        probs = rng.uniform(0.02, 0.12, size=(4, size, size)).astype(np.float32)
        # Pre-existing buildings present in all 4 dates
        for _ in range(6):
            y, x = int(rng.integers(4, size - 14)), int(rng.integers(4, size - 14))
            probs[:, y : y + 10, x : x + 10] = rng.uniform(0.75, 0.95)
        # New construction appearing in 2022 only
        gt = np.zeros((size, size), dtype=np.uint8)
        for _ in range(2):
            y, x = int(rng.integers(4, size - 14)), int(rng.integers(4, size - 14))
            probs[3, y : y + 10, x : x + 10] = rng.uniform(0.80, 0.96)
            gt[y : y + 10, x : x + 10] = 1
        probs_list.append(probs)
        gts_list.append(gt)
    return probs_list, gts_list


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot WorldView-2 TSCD cross-sensor evaluation.")
    ap.add_argument("--sites-dir", type=Path, default=None, help="Directory of per-site .npz files (`probs` (4,H,W), `gt` (H,W)).")
    ap.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic 16-site transfer test.")
    ap.add_argument("--draws", type=int, default=10000, help="Bootstrap resamples (default 10000).")
    args = ap.parse_args()

    if args.sites_dir is not None:
        files = sorted(args.sites_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz site files in {args.sites_dir}")
        probs_list, gts_list = [], []
        for f in files:
            z = np.load(f)
            probs_list.append(z["probs"].astype(np.float32))
            gts_list.append(z["gt"].astype(np.uint8))
    else:
        probs_list, gts_list = make_synthetic_tscd()

    evaluate_sites(probs_list, gts_list, draws=args.draws)


if __name__ == "__main__":
    main()
