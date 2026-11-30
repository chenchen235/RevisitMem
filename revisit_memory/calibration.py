"""Monotone isotonic calibration for candidate roof-quality scores q(c)."""
from __future__ import annotations

import numpy as np


def fit_isotonic_curve(
    raw_scores: np.ndarray,
    is_real_building: np.ndarray,
    bins: int = 50,
) -> dict[str, list[float]]:
    """Fit a monotone Pool-Adjacent-Violators calibration curve on tuning regions.

    Maps raw candidate confidence scores to calibrated empirical roof-quality
    probabilities q(c) in [0, 1].
    """
    raw = np.asarray(raw_scores, dtype=np.float64)
    real = np.asarray(is_real_building, dtype=np.float64)
    if len(raw) == 0:
        raise ValueError("Cannot fit calibration curve on empty inputs.")

    order = np.argsort(raw, kind="stable")
    parts = np.array_split(order, min(bins, len(order)))
    x = np.array([raw[p].mean() for p in parts], dtype=np.float64)
    hits = np.array([real[p].sum() for p in parts], dtype=np.float64)
    count = np.array([len(p) for p in parts], dtype=np.float64)

    first = np.r_[True, np.diff(x) > 0]
    group = np.cumsum(first) - 1
    x = x[first]
    hits = np.bincount(group, weights=hits)
    count = np.bincount(group, weights=count)
    share = hits / np.maximum(count, 1.0)

    # Pool Adjacent Violators (PAV) for non-decreasing probability
    blocks: list[list[float]] = []
    for value, weight in zip(share.tolist(), count.tolist()):
        blocks.append([value, weight, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])

    fitted = np.concatenate([np.full(int(n), v, dtype=np.float64) for v, _, n in blocks])
    return {
        "x": x.tolist(),
        "y": fitted.tolist(),
        "empirical_share": share.tolist(),
        "bin_count": count.tolist(),
    }


def apply_calibration(curve: dict[str, list[float]], raw_scores: np.ndarray) -> np.ndarray:
    """Evaluate a fitted monotone calibration curve on raw candidate scores."""
    return np.interp(np.asarray(raw_scores, dtype=np.float64), curve["x"], curve["y"])
