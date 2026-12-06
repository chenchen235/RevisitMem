"""Compact storage codecs and geographic-scale footprint projection (Section III-F).

Implements:
  - Bit-exact sparse tight-bounding-box 1-bit + zlib encoding/decoding for M_t
    (~48.2 KB/tile across 23.7 months; verified bit-for-bit over 203,642 outlines).
  - Single-channel 1-bit binary occupancy encoding (~31.7 KB/tile).
  - Short-term FIFO frame codecs (lossless WebP, JPEG-95, WebP-75, WebP-50) +
    zlib-packed 1-bit validity masks, compressing total per-place state down to
    0.23 MB per 18.0 km^2 tile (12.9 GB for 10^6 km^2 global urban land).
"""
from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image


def encode_exact_bbox_masks(
    history: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    zlib_level: int = 6,
) -> tuple[bytes, int]:
    """Losslessly serialize `CumulativeLongTermMap.history` as tight-bbox 1-bit bitmasks + zlib.

    Returns:
        payload: Compressed byte stream.
        n_outlines: Total number of serialized building outlines.
    """
    buf = bytearray()
    n_outlines = 0
    if not history:
        buf.extend(struct.pack("<HHH", 0, 0, 0))
        return zlib.compress(bytes(buf), level=zlib_level), 0

    h, w = history[0][0].shape
    buf.extend(struct.pack("<HHH", h, w, len(history)))
    for layer_labels, _areas, origin, start_id in history:
        ys, xs = np.nonzero(layer_labels)
        if len(ys) == 0:
            buf.extend(struct.pack("<iiii", int(origin[0]), int(origin[1]), int(start_id), 0))
            continue
        vals = layer_labels[ys, xs]
        order = np.argsort(vals, kind="stable")
        vals_s, ys_s, xs_s = vals[order], ys[order], xs[order]
        uniq, first_idx, counts = np.unique(vals_s, return_index=True, return_counts=True)
        buf.extend(struct.pack("<iiii", int(origin[0]), int(origin[1]), int(start_id), int(len(uniq))))
        for uid, fidx, cnt in zip(uniq.tolist(), first_idx.tolist(), counts.tolist()):
            ly = ys_s[fidx : fidx + cnt]
            lx = xs_s[fidx : fidx + cnt]
            y0, y1 = int(ly.min()), int(ly.max()) + 1
            x0, x1 = int(lx.min()), int(lx.max()) + 1
            bh, bw = y1 - y0, x1 - x0
            sub = np.zeros((bh, bw), dtype=np.uint8)
            sub[ly - y0, lx - x0] = 1
            packed = np.packbits(sub).tobytes()
            buf.extend(struct.pack("<IHHHH", int(uid), y0, x0, bh, bw))
            buf.extend(packed)
            n_outlines += 1
    return zlib.compress(bytes(buf), level=zlib_level), n_outlines


def decode_exact_bbox_masks(
    payload: bytes,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Bit-exact inverse of `encode_exact_bbox_masks`."""
    raw = zlib.decompress(payload)
    pos = 0
    h, w, n_layers = struct.unpack_from("<HHH", raw, pos)
    pos += 6
    history: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    for _ in range(n_layers):
        oy, ox, start_id, n_inst = struct.unpack_from("<iiii", raw, pos)
        pos += 16
        canvas = np.zeros((h, w), dtype=np.int32)
        max_uid = 0
        for _ in range(n_inst):
            uid, y0, x0, bh, bw = struct.unpack_from("<IHHHH", raw, pos)
            pos += 12
            nbytes = (bh * bw + 7) // 8
            bits = np.unpackbits(np.frombuffer(raw[pos : pos + nbytes], dtype=np.uint8))[: bh * bw]
            pos += nbytes
            sub = bits.reshape(bh, bw).astype(bool)
            canvas[y0 : y0 + bh, x0 : x0 + bw][sub] = uid
            if uid > max_uid:
                max_uid = uid
        areas = np.bincount(canvas.ravel(), minlength=max_uid + 1).astype(np.int32)
        areas[0] = 0
        history.append((canvas, areas, np.array([oy, ox], dtype=np.int64), start_id))
    return history


def encode_1bit_mask(binary_mask: np.ndarray, zlib_level: int = 6) -> bytes:
    """Serialize a 2D boolean occupancy map as packed 1-bit + zlib."""
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    h, w = mask_u8.shape
    header = struct.pack("<HH", h, w)
    return header + zlib.compress(np.packbits(mask_u8).tobytes(), level=zlib_level)


def decode_1bit_mask(payload: bytes) -> np.ndarray:
    """Inverse of `encode_1bit_mask`."""
    h, w = struct.unpack_from("<HH", payload, 0)
    raw = zlib.decompress(payload[4:])
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: h * w]
    return bits.reshape(h, w).astype(bool)


def encode_fifo_frame(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    tier: str = "webp_lossless",
) -> tuple[bytes, bytes, np.ndarray]:
    """Compress one RGB + 1-bit validity frame of E_t and return (rgb_bytes, mask_bytes, decoded_rgb).

    Supported tiers:
      - `webp_lossless`: Bit-exact lossless WebP
      - `jpeg95`: Compact JPEG Q=95 (4:4:4 chroma)
      - `webp75`: Ultra-compact WebP Q=75
      - `webp50`: Extreme WebP Q=50 (0.23 MB/tile total with 1-bit M_t)
    """
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    if tier == "webp_lossless":
        im.save(buf, format="WEBP", lossless=True, quality=80)
    elif tier == "jpeg95":
        im.save(buf, format="JPEG", quality=95, subsampling=0)
    elif tier == "webp75":
        im.save(buf, format="WEBP", quality=75, method=4)
    elif tier == "webp50":
        im.save(buf, format="WEBP", quality=50, method=4)
    else:
        raise ValueError(f"Unknown storage tier: {tier!r}")
    rgb_bytes = buf.getvalue()
    buf.seek(0)
    decoded_rgb = np.asarray(Image.open(buf).convert("RGB"))
    mask_bytes = encode_1bit_mask(valid_mask)
    return rgb_bytes, mask_bytes, decoded_rgb


@dataclass
class StorageTierSummary:
    tier_name: str
    map_bytes: int
    evidence_bytes: int
    tile_area_km2: float

    @property
    def total_mb(self) -> float:
        return (self.map_bytes + self.evidence_bytes) / 1e6

    @property
    def global_urban_gb(self) -> float:
        return project_geographic_footprint_gb(self.total_mb, self.tile_area_km2, area_km2=1_000_000.0)


def project_geographic_footprint_gb(
    per_tile_mb: float,
    tile_area_km2: float = 18.027,
    area_km2: float = 1_000_000.0,
) -> float:
    """Project per-tile MB footprint to a target geographic area in GB (default 10^6 km^2 global urban)."""
    mb_per_km2 = per_tile_mb / tile_area_km2
    return (mb_per_km2 * area_km2) / 1000.0
