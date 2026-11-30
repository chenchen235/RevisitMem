"""Training-free per-pixel temporal change detectors (CVA, CCDC-style, BFAST-Monitor-style).

All three operate directly on co-registered monthly RGB imagery and can be run
standalone or placed behind Revisit Memory's external cumulative long-term map.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.special import erf

from ..geo_align import translate_array


def _chi2_cdf_3df(x: np.ndarray) -> np.ndarray:
    """Cumulative distribution function of chi-square with 3 degrees of freedom."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return np.clip(erf(np.sqrt(x / 2.0)) - np.sqrt(2.0 * x / math.pi) * np.exp(-x / 2.0), 0.0, 1.0)


def cva_change_map(
    current_rgb: np.ndarray,
    past_rgb: np.ndarray,
    valid_mask: np.ndarray,
    balanced: bool = False,
) -> np.ndarray:
    """RGB Change Vector Analysis (CVA) magnitude normalized to [0, 1]."""
    diff = current_rgb.astype(np.float64) - past_rgb.astype(np.float64)
    if balanced and valid_mask.any():
        for ch in range(3):
            diff[..., ch] -= diff[..., ch][valid_mask].mean()
    rms = np.sqrt((diff ** 2).mean(axis=-1))
    return np.clip(rms / 255.0, 0.0, 1.0)


class PixelTemporalHistory:
    """Sufficient statistics for per-pixel mean/harmonic baselines (CCDC & BFAST-Monitor)."""

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape
        self.count = np.zeros(shape, dtype=np.float64)
        self.sum_rgb = np.zeros((3, *shape), dtype=np.float64)
        self.sum_sq = np.zeros((3, *shape), dtype=np.float64)

    def shift(self, offset_yx: tuple[int, int]) -> None:
        self.count = translate_array(self.count, offset_yx)
        self.sum_rgb = translate_array(self.sum_rgb, offset_yx)
        self.sum_sq = translate_array(self.sum_sq, offset_yx)

    def update(self, rgb: np.ndarray, valid_mask: np.ndarray) -> None:
        v = valid_mask.astype(np.float64)
        y = rgb.transpose(2, 0, 1).astype(np.float64) * v[None]
        self.count += v
        self.sum_rgb += y
        self.sum_sq += y * rgb.transpose(2, 0, 1).astype(np.float64)

    def standardized_deviation(
        self,
        rgb: np.ndarray,
        valid_mask: np.ndarray,
        min_history: int = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-band standardized residual z = (y - mean) / spread."""
        ok = (self.count >= min_history) & valid_mask
        mean = self.sum_rgb / np.maximum(self.count[None], 1.0)
        var = np.maximum(self.sum_sq - self.count[None] * (mean ** 2), 0.0) / np.maximum(
            self.count[None] - 1.0, 1.0
        )
        spread = np.sqrt(var)
        # Floor per-band spread at the tile median to suppress near-zero variance noise
        for ch in range(3):
            med = float(np.median(spread[ch][ok])) if ok.any() else 1.0
            spread[ch] = np.maximum(spread[ch], max(med, 1e-3))
        z = (rgb.transpose(2, 0, 1).astype(np.float64) - mean) / spread
        return z, ok

    def ccdc_change_prob(self, z_recent: list[np.ndarray], ok_mask: np.ndarray) -> np.ndarray:
        """CCDC-style score: minimum chi-square change probability over k consecutive months."""
        probs = [_chi2_cdf_3df((z ** 2).sum(axis=0)) for z in z_recent]
        out = np.min(np.stack(probs, axis=0), axis=0)
        return np.where(ok_mask, out, 0.0)

    def bfast_mosum_prob(self, z_recent: list[np.ndarray], ok_mask: np.ndarray) -> np.ndarray:
        """BFAST-Monitor-style MOSUM score over h recent standardized deviations."""
        h = len(z_recent)
        z_sum = np.sum(np.stack(z_recent, axis=0), axis=0) / math.sqrt(max(h, 1))
        out = _chi2_cdf_3df((z_sum ** 2).sum(axis=0))
        return np.where(ok_mask, out, 0.0)
