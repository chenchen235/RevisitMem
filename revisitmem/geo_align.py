"""Label-free FFT cross-source geographic prior alignment (Equation 5).

When a pre-existing external building-footprint map P_geo (such as historical
OpenStreetMap or a municipal cadastre prior to t=1) is available, independent
georeferencing pipelines routinely introduce multi-pixel offsets relative to
4 m satellite mosaics. This module estimates a one-time translation Delta_geo
at t=1 by maximizing normalized 2D cross-correlation between the model's own
calibrated roof-quality map S_1 and the rasterized binary prior B_geo via FFT.
"""
from __future__ import annotations

import time
import numpy as np


def translate_array(array: np.ndarray, offset_yx: tuple[int, int]) -> np.ndarray:
    """Shift an array along its last two spatial axes (y, x) with zero fill."""
    dy, dx = int(offset_yx[0]), int(offset_yx[1])
    if dy == 0 and dx == 0:
        return array
    out = np.roll(array, (dy, dx), axis=(-2, -1))
    if dy > 0:
        out[..., :dy, :] = 0
    elif dy < 0:
        out[..., dy:, :] = 0
    if dx > 0:
        out[..., :, :dx] = 0
    elif dx < 0:
        out[..., :, dx:] = 0
    return out


def estimate_fft_shift(
    roof_quality_map: np.ndarray,
    prior_binary: np.ndarray,
    radius: int = 8,
) -> tuple[tuple[int, int], float]:
    """Estimate cross-source translation (dy, dx) via normalized 2D FFT correlation (Eq. 5).

    Args:
        roof_quality_map: Calibrated t=1 roof-quality raster S_1 in [0, 1], shape (H, W).
        prior_binary: Rasterized binary external building map B_geo in {0, 1}, shape (H, W).
        radius: Maximum L-inf search radius in pixels (default 8 px ~= 32 m at 4 m GSD).

    Returns:
        best_shift: Integer translation (dy, dx) such that `translate_array(prior_binary, best_shift)`
            aligns onto `roof_quality_map`.
        elapsed_ms: Wall-clock runtime in milliseconds.
    """
    t0 = time.perf_counter()
    a = np.asarray(roof_quality_map, dtype=np.float32)
    b = np.asarray(prior_binary, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: roof_quality_map {a.shape} vs prior_binary {b.shape}")
    if a.std() < 1e-6 or b.std() < 1e-6:
        return (0, 0), (time.perf_counter() - t0) * 1000.0

    a = a - a.mean()
    b = b - b.mean()
    cc = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)

    h, w = a.shape
    best_val = -float("inf")
    best_shift = (0, 0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            val = float(cc[dy % h, dx % w])
            if val > best_val:
                best_val = val
                best_shift = (dy, dx)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_shift, elapsed_ms


def align_prior_to_roof_map(
    prior_labels: np.ndarray,
    roof_quality_map: np.ndarray,
    radius: int = 8,
) -> tuple[np.ndarray, tuple[int, int], float]:
    """Align an external building-footprint label raster to t=1 using Eq. 5."""
    shift, ms = estimate_fft_shift(roof_quality_map, prior_labels > 0, radius=radius)
    aligned = translate_array(prior_labels, shift)
    return aligned, shift, ms
