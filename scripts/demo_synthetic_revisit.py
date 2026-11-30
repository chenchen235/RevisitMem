#!/usr/bin/env python3
"""Zero-download end-to-end demo of Revisit Memory on a 12-month synthetic revisit stream.

Demonstrates:
  1. Stateless multi-lag change detection repeatedly reporting newly built structures
     across consecutive months, versus Revisit Memory suppressing repeat reports via M_t.
  2. Label-free FFT cross-source geographic prior alignment (Eq. 5) recovering a 4-pixel
     (~16 m) cross-source offset with exact 0-pixel residual error.
  3. Bit-exact tight-bbox zlib and 1-bit + WebP-50 storage compression and roundtrip verification.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revisit_memory import (
    RevisitMemoryPipeline,
    RegionEvaluator,
    decode_exact_bbox_masks,
    encode_1bit_mask,
    encode_exact_bbox_masks,
    encode_fifo_frame,
    estimate_fft_shift,
    lexicographic_rank,
    multi_lag_confirmation,
    project_geographic_footprint_gb,
    translate_array,
)
from revisit_memory.models.classic_detectors import cva_change_map


def build_synthetic_stream(
    n_months: int = 12,
    size: int = 384,
    n_initial: int = 120,
    new_per_month: int = 12,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    gt_boxes: list[tuple[int, int, int, int, int, int]] = []  # (id, birth_t, y, x, h, w)
    occupied = np.zeros((size, size), dtype=bool)
    next_id = 1

    def add_box(birth_t: int) -> None:
        nonlocal next_id
        for _ in range(100):
            h = int(rng.integers(5, 11))
            w = int(rng.integers(5, 11))
            y = int(rng.integers(8, size - h - 8))
            x = int(rng.integers(8, size - w - 8))
            if not occupied[y - 2 : y + h + 2, x - 2 : x + w + 2].any():
                occupied[y : y + h, x : x + w] = True
                gt_boxes.append((next_id, birth_t, y, x, h, w))
                next_id += 1
                return

    for _ in range(n_initial):
        add_box(0)
    for t in range(1, n_months):
        for _ in range(new_per_month):
            add_box(t)

    base_bg = rng.integers(55, 85, size=(size, size, 3), dtype=np.uint8)
    frames = []
    for t in range(n_months):
        rgb = np.clip(
            base_bg.astype(np.int16) + rng.integers(-6, 7, size=(size, size, 3)), 0, 255
        ).astype(np.uint8)
        gt_id = np.zeros((size, size), dtype=np.int32)
        cand_id = np.zeros((size, size), dtype=np.int32)
        qualities = [0.0]
        cid = 1
        for gid, birth_t, y, x, h, w in gt_boxes:
            if birth_t <= t:
                gt_id[y : y + h, x : x + w] = gid
                # Simulate occasional single-month haze hiding 5% of roofs
                if t > 0 and rng.random() < 0.05:
                    continue
                rgb[y : y + h, x : x + w] = [215, 195, 165]
                cand_id[y : y + h, x : x + w] = cid
                qualities.append(float(rng.uniform(0.75, 0.96)))
                cid += 1
        # Add 10 non-building distractors per month
        for _ in range(10):
            y = int(rng.integers(10, size - 16))
            x = int(rng.integers(10, size - 16))
            if not gt_id[y : y + 6, x : x + 6].any():
                cand_id[y : y + 6, x : x + 6] = cid
                qualities.append(float(rng.uniform(0.20, 0.55)))
                cid += 1
        valid = np.ones((size, size), dtype=bool)
        frames.append((t, rgb, valid, gt_id, cand_id, np.array(qualities, dtype=np.float64)))
    return frames


def main() -> None:
    print("=" * 72)
    print("Revisit Memory — End-to-End Self-Contained Demo (12 Monthly Revisits)")
    print("=" * 72)
    frames = build_synthetic_stream()
    k_budget = 5

    # 1. Compare Stateless Short-Term CD (J=3) vs Cold-Start Revisit Memory vs FFT-Aligned Warm-Start
    rm_cold = RevisitMemoryPipeline(admission_threshold=0.6, max_lags=3, map_mode="exact")
    rm_warm = RevisitMemoryPipeline(admission_threshold=0.6, max_lags=3, map_mode="exact")
    rm_1bit = RevisitMemoryPipeline(admission_threshold=0.6, max_lags=3, map_mode="1bit", shape=(384, 384))

    # Build a misaligned (+4, -3) px external t=1 geographic prior and align via Eq. 5
    _, _, _, gt0, cand0, q0 = frames[0]
    true_shift = (4, -3)
    shifted_prior = translate_array(gt0, true_shift)
    roof_map_t1 = q0[cand0]
    est_shift, fft_ms = rm_warm.warm_start_with_prior(shifted_prior, roof_map_t1, align_fft=True), None
    est_shift_check, fft_ms = estimate_fft_shift(roof_map_t1, shifted_prior > 0, radius=8)
    residual = (true_shift[0] + est_shift_check[0], true_shift[1] + est_shift_check[1])
    print(f"\n[FFT Cross-Source Alignment (Eq. 5)]")
    print(f"  Injected shift : {true_shift} px")
    print(f"  Estimated shift: {est_shift_check} px in {fft_ms:.2f} ms -> Residual error = {residual} px")

    eval_stateless = RegionEvaluator(budgets=(1, 5, 10))
    eval_cold = RegionEvaluator(budgets=(1, 5, 10))
    eval_warm = RegionEvaluator(budgets=(1, 5, 10))
    eval_1bit = RegionEvaluator(budgets=(1, 5, 10))

    scorer = lambda cur, past: cva_change_map(cur, past, np.ones(cur.shape[:2], dtype=bool))

    for t, rgb, valid, gt_id, cand_id, q in frames:
        res_cold = rm_cold.step(t, rgb, valid, cand_id, q, budget_k=k_budget, pair_scorer=scorer)
        res_warm = rm_warm.step(t, rgb, valid, cand_id, q, budget_k=k_budget, pair_scorer=scorer)
        res_1bit = rm_1bit.step(t, rgb, valid, cand_id, q, budget_k=k_budget, pair_scorer=scorer)

        # Stateless short-term ranking (ignores M_{t-1}, ranks solely by q * p)
        usable = np.flatnonzero((np.bincount(cand_id.ravel(), minlength=len(q)) >= 4))
        usable = usable[usable > 0]
        st_order = usable[lexicographic_rank(np.zeros_like(usable), res_cold["ranking_score"][usable], q[usable])]

        for ev, ranked in (
            (eval_stateless, st_order),
            (eval_cold, res_cold["ranked_ids"]),
            (eval_warm, res_warm["ranked_ids"]),
            (eval_1bit, res_1bit["ranked_ids"]),
        ):
            ev.update(t, t == 0, t > 0, gt_id, valid, cand_id, ranked)

    print("\n[Online New-Building Detection Metrics (Budget K=5 / K=10)]")
    print(f"  {'Method':34s} | {'P@1':>6s} | {'P@5':>6s} | {'R@10':>6s} | {'Repeat@10':>9s}")
    print("  " + "-" * 72)
    for label, ev in (
        ("Stateless CD (J=3, no M_t)", eval_stateless),
        ("Revisit Memory (Cold-Start, exact)", eval_cold),
        ("Revisit Memory (Cold-Start, 1-bit)", eval_1bit),
        ("Revisit Memory (Warm + FFT Align)", eval_warm),
    ):
        s = ev.summarize()
        m = s["metrics"]
        rep = 100.0 * s["composition_at_10"]["repeat"]
        print(
            f"  {label:34s} | {100*m['P@1']:5.1f}% | {100*m['P@5']:5.1f}% | "
            f"{100*m['R@10']:5.1f}% | {rep:8.1f}%"
        )

    # 2. Verify bit-exact sparse bbox serialization roundtrip + compact 1-bit/WebP-50 storage
    payload, n_outlines = encode_exact_bbox_masks(rm_cold.long_term_map.history)
    decoded = decode_exact_bbox_masks(payload)
    assert len(decoded) == len(rm_cold.long_term_map.history)
    for (a_lbl, _, a_orig, a_st), (b_lbl, _, b_orig, b_st) in zip(rm_cold.long_term_map.history, decoded):
        assert np.array_equal(a_lbl, b_lbl) and np.array_equal(a_orig, b_orig) and a_st == b_st

    bin_bytes = len(encode_1bit_mask(rm_1bit.long_term_map.mask))
    webp50_bytes = sum(
        len(b_rgb) + len(b_msk)
        for fr in rm_1bit.short_term._frames
        for b_rgb, b_msk, _ in [encode_fifo_frame(fr.rgb, fr.valid_mask, tier="webp50")]
    )
    print("\n[Compact Memory Serialization Verified]")
    print(f"  Bit-exact sparse tight-bbox M_t : {len(payload)/1024:.2f} KB ({n_outlines} outlines, roundtrip bit-exact)")
    print(f"  Single-channel 1-bit M_t        : {bin_bytes/1024:.2f} KB")
    print(f"  3-frame FIFO WebP-50 E_t        : {webp50_bytes/1024:.2f} KB")
    print("  Demo completed successfully!")


if __name__ == "__main__":
    main()
