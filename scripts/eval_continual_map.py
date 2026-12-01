#!/usr/bin/env python3
"""12-month continual map-update simulation under fixed monthly report budget (Table VIII).

Simulates writing the top-K (default K=10) reported outlines per month back into a
persistent building map over 12 consecutive revisits, comparing:
  - Current image alone
  - Short-term evidence only (stateless J=3 look-back)
  - Revisit Memory (ours: cumulative long-term map + short-term evidence)

Reports cumulative new-building coverage (%) at months 1, 3, 6, and 12 and total added area.

Example:
  python scripts/eval_continual_map.py --budget 10 --months 12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revisit_memory import RevisitMemoryPipeline, lexicographic_rank
from revisit_memory.models.classic_detectors import cva_change_map
from scripts.demo_synthetic_revisit import build_synthetic_stream


def simulate_12month_map_update(budget: int = 10, months: int = 12, seed: int = 7) -> None:
    frames = build_synthetic_stream(
        n_months=months + 1, size=384, n_initial=120, new_per_month=10, seed=seed
    )
    px_area_ha = (4.0 * 4.0) / 10000.0  # 4 m PlanetScope pixel -> hectares
    scorer = lambda cur, past: cva_change_map(cur, past, np.ones(cur.shape[:2], dtype=bool))
    _, _, _, gt0, cand0, _ = frames[0]

    def eval_strategy(mode: str):
        pipe = RevisitMemoryPipeline(admission_threshold=0.6, max_lags=3, map_mode="exact")
        drawn_map = cand0 > 0
        init_px = int(drawn_map.sum())
        init_gt = gt0 > 0

        checkpoints = {}
        for t, rgb, valid, gt_id, cand_id, q in frames:
            out = pipe.step(t, rgb, valid, cand_id, q, budget_k=budget, pair_scorer=scorer)
            if t == 0:
                continue
            usable = np.flatnonzero(np.bincount(cand_id.ravel(), minlength=len(q)) >= 4)
            usable = usable[usable > 0]
            if mode == "current":
                ranked = usable[lexicographic_rank(np.zeros_like(usable), q[usable])]
            elif mode == "short":
                ranked = usable[lexicographic_rank(np.zeros_like(usable), out["ranking_score"][usable], q[usable])]
            else:
                ranked = out["ranked_ids"]

            top_ids = set(int(i) for i in ranked[:budget])
            if top_ids:
                drawn_map |= np.isin(cand_id, list(top_ids))

            if t in (1, 3, 6, 12):
                cum_new_gt = (gt_id > 0) & (~init_gt)
                cov = (drawn_map & cum_new_gt).sum() / max(int(cum_new_gt.sum()), 1)
                checkpoints[t] = 100.0 * float(cov)

        added_ha = (int(drawn_map.sum()) - init_px) * px_area_ha
        return checkpoints, added_ha

    print(f"12-Month Continual Map Update Simulation (K={budget} reports/month)")
    print(f"{'Strategy':24s} | {'1 mo':>6s} | {'3 mo':>6s} | {'6 mo':>6s} | {'12 mo':>6s} | {'Added (ha)':>10s}")
    print("-" * 72)
    for label, mode in (
        ("Current image alone", "current"),
        ("Short-term only (J=3)", "short"),
        ("Revisit Memory (ours)", "ours"),
    ):
        ck, ha = eval_strategy(mode)
        print(
            f"{label:24s} | {ck.get(1,0):5.1f}% | {ck.get(3,0):5.1f}% | "
            f"{ck.get(6,0):5.1f}% | {ck.get(12,0):5.1f}% | {ha:10.2f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate 12-month continual map updates under fixed budget K.")
    ap.add_argument("--budget", type=int, default=10, help="Monthly report budget K (default 10).")
    ap.add_argument("--months", type=int, default=12, help="Number of monthly revisits (default 12).")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    simulate_12month_map_update(budget=args.budget, months=args.months, seed=args.seed)


if __name__ == "__main__":
    main()
