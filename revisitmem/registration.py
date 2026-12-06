"""Confidence-gated global translation registration for temporal TTA pairs.

The input arrays are expected to share a nominal map grid. This module only
estimates a small residual x/y translation and returns an overlap mask; it does
not claim to correct rotation, parallax, or non-rigid seasonal change.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RegistrationResult:
    aligned: torch.Tensor
    overlap_mask: torch.Tensor
    shift_yx: torch.Tensor
    peak_ratio: torch.Tensor
    ncc_before: torch.Tensor
    ncc_after: torch.Tensor
    overlap_fraction: torch.Tensor
    accepted: torch.Tensor


def _as_bchw(x: torch.Tensor, name: str) -> tuple[torch.Tensor, bool]:
    if x.ndim == 3:
        return x.unsqueeze(0), True
    if x.ndim != 4:
        raise ValueError(f"{name} must have shape CxHxW or BxCxHxW")
    return x, False


def _feature(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Normalize bands independently and blend intensity with edge magnitude."""
    x = image.float()
    m = mask.float()
    count = m.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    mean = (x * m).sum(dim=(-2, -1), keepdim=True) / count
    var = ((x - mean).square() * m).sum(dim=(-2, -1), keepdim=True) / count
    x = ((x - mean) / var.sqrt().clamp_min(1e-4)).clamp(-4.0, 4.0)
    mono = x.mean(dim=1, keepdim=True)
    kx = mono.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3) / 8
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(mono, kx, padding=1)
    gy = F.conv2d(mono, ky, padding=1)
    edge = torch.sqrt(gx.square() + gy.square() + 1e-8)
    edge = edge / edge.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
    return (mono + 0.5 * edge) * mask


def _sample_translation(image: torch.Tensor, shift_yx: torch.Tensor,
                        mode: str = "bilinear") -> tuple[torch.Tensor, torch.Tensor]:
    """Sample moving at (output coordinate + measured moving displacement)."""
    b, _, h, w = image.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=image.device, dtype=image.dtype),
                            torch.arange(w, device=image.device, dtype=image.dtype), indexing="ij")
    grids = []
    inside = []
    for i in range(b):
        sy, sx = shift_yx[i]
        src_y, src_x = yy + sy, xx + sx
        inside.append((src_y >= 0) & (src_y <= h - 1) & (src_x >= 0) & (src_x <= w - 1))
        gx = 2 * src_x / max(w - 1, 1) - 1
        gy = 2 * src_y / max(h - 1, 1) - 1
        grids.append(torch.stack((gx, gy), dim=-1))
    grid = torch.stack(grids)
    valid = torch.stack(inside).unsqueeze(1)
    return F.grid_sample(image, grid, mode=mode, padding_mode="zeros", align_corners=True), valid


def _ncc(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.float()
    count = m.sum(dim=(-2, -1)).clamp_min(1.0)
    am = (a * m).sum(dim=(-2, -1)) / count
    bm = (b * m).sum(dim=(-2, -1)) / count
    ac = (a - am[:, :, None, None]) * m
    bc = (b - bm[:, :, None, None]) * m
    numerator = (ac * bc).sum(dim=(-2, -1))
    denominator = (ac.square().sum(dim=(-2, -1)) * bc.square().sum(dim=(-2, -1))).sqrt().clamp_min(1e-8)
    return (numerator / denominator).mean(dim=1)


def register_translation(reference: torch.Tensor, moving: torch.Tensor,
                         reference_mask: torch.Tensor, moving_mask: torch.Tensor,
                         *, max_shift: int = 4, min_overlap: float = 0.5,
                         min_peak_ratio: float = 1.05, min_ncc: float = 0.25,
                         min_improvement: float = 0.01) -> RegistrationResult:
    """Align a moving multispectral image to a reference using masked phase correlation.

    Args:
        reference, moving: CxHxW or BxCxHxW tensors, same shape and grid.
        *_mask: HxW, 1xHxW, BxHxW, or Bx1xHxW; nonzero means clear/valid.
        max_shift: search radius in pixels. Large estimated shifts are rejected.

    `shift_yx` is the displacement of moving relative to reference. The aligned
    tensor samples the moving image at output coordinates plus this displacement.
    Callers should apply `overlap_mask` to all temporal consistency losses.
    """
    ref, ref_squeezed = _as_bchw(reference, "reference")
    mov, mov_squeezed = _as_bchw(moving, "moving")
    if ref.shape != mov.shape or ref_squeezed != mov_squeezed:
        raise ValueError("reference and moving shapes must match")
    b, _, h, w = ref.shape
    if min(h, w) <= 2 * max_shift + 4:
        raise ValueError("image is too small for the requested shift radius")

    def norm_mask(mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim == 2:
            mask = mask[None, None]
        elif mask.ndim == 3:
            mask = mask[:, None] if mask.shape[0] == b else mask[None]
        if mask.ndim != 4 or mask.shape[0] not in (1, b) or mask.shape[-2:] != (h, w):
            raise ValueError("mask must broadcast to Bx1xHxW")
        return (mask > 0).to(device=ref.device).expand(b, 1, h, w)

    rmask, mmask = norm_mask(reference_mask), norm_mask(moving_mask)
    common = rmask & mmask
    ref_f, mov_f = _feature(ref, rmask), _feature(mov, mmask)
    window = torch.hann_window(h, periodic=False, device=ref.device, dtype=torch.float32)[:, None]
    window = window * torch.hann_window(w, periodic=False, device=ref.device, dtype=torch.float32)[None, :]
    window = window[None, None] * common.float()
    pad = (2 * h, 2 * w)
    fr = torch.fft.fft2(ref_f * window, s=pad)
    fm = torch.fft.fft2(mov_f * window, s=pad)
    cross = fr * fm.conj()
    cross = cross / cross.abs().clamp_min(1e-8)
    corr = torch.fft.ifft2(cross).real

    candidates = []
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            candidates.append(corr[:, 0, dy % pad[0], dx % pad[1]])
    scores = torch.stack(candidates, dim=1)
    best_index = scores.argmax(dim=1)
    dy_values = torch.arange(-max_shift, max_shift + 1, device=ref.device)
    dx_values = torch.arange(-max_shift, max_shift + 1, device=ref.device)
    best_dy = dy_values[best_index // len(dx_values)].float()
    best_dx = dx_values[best_index % len(dx_values)].float()
    frac_y = torch.zeros_like(best_dy)
    frac_x = torch.zeros_like(best_dx)
    for i in range(b):
        iy, ix = int(best_index[i] // len(dx_values)), int(best_index[i] % len(dx_values))
        if 0 < iy < len(dy_values) - 1:
            left, center, right = (scores[i, (iy-1)*len(dx_values)+ix],
                                   scores[i, iy*len(dx_values)+ix],
                                   scores[i, (iy+1)*len(dx_values)+ix])
            denom = left - 2 * center + right
            if denom.abs() > 1e-8:
                frac_y[i] = (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
        if 0 < ix < len(dx_values) - 1:
            left, center, right = (scores[i, iy*len(dx_values)+ix-1],
                                   scores[i, iy*len(dx_values)+ix],
                                   scores[i, iy*len(dx_values)+ix+1])
            denom = left - 2 * center + right
            if denom.abs() > 1e-8:
                frac_x[i] = (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
    # With F(reference) * conj(F(moving)), the correlation peak is the
    # translation to apply to the moving coordinates' sign-opposite.
    shifts = -torch.stack((best_dy + frac_y, best_dx + frac_x), dim=1)
    peak = scores.gather(1, best_index[:, None]).squeeze(1)
    sidelobes = scores.clone()
    for i in range(b):
        iy, ix = int(best_index[i] // len(dx_values)), int(best_index[i] % len(dx_values))
        y0, y1 = max(0, iy - 1), min(len(dy_values), iy + 2)
        x0, x1 = max(0, ix - 1), min(len(dx_values), ix + 2)
        for yy_i in range(y0, y1):
            for xx_i in range(x0, x1):
                sidelobes[i, yy_i * len(dx_values) + xx_i] = -torch.inf
    second = sidelobes.max(dim=1).values.clamp_min(1e-8)
    peak_ratio = peak / second

    aligned, inside = _sample_translation(mov.float(), shifts)
    aligned_mask, _ = _sample_translation(mmask.float(), shifts, mode="nearest")
    overlap = rmask & (aligned_mask > 0.5) & inside
    overlap_fraction = overlap.float().mean(dim=(1, 2, 3))
    ref_feature = _feature(ref, rmask)
    moving_feature = _feature(mov, mmask)
    aligned_feature, _ = _sample_translation(moving_feature, shifts)
    ncc_before = _ncc(ref_feature, moving_feature, common)
    ncc_after = _ncc(ref_feature, aligned_feature, overlap)
    accepted = ((overlap_fraction >= min_overlap) & (peak_ratio >= min_peak_ratio)
                & (ncc_after >= min_ncc)
                & ((ncc_after - ncc_before >= min_improvement) | (shifts.abs().amax(dim=1) < 0.5))
                & (shifts.abs().amax(dim=1) < max_shift - 0.5))

    if ref_squeezed:
        return RegistrationResult(aligned[0], overlap[0], shifts[0], peak_ratio[0],
                                  ncc_before[0], ncc_after[0], overlap_fraction[0], accepted[0])
    return RegistrationResult(aligned, overlap, shifts, peak_ratio, ncc_before,
                              ncc_after, overlap_fraction, accepted)
