"""Core RevisitMem framework (Equations 1--4 and Algorithm 1).

Decouples per-place temporal state from fixed neural networks through two
label-free external stores:
  1. Cumulative Long-Term Map (M_t): retains all previously admitted building
     outlines across revisits (bit-exact multi-layer, single-channel uint16,
     or single-channel 1-bit binary occupancy modes).
  2. Short-Term Evidence (E_t): constant FIFO window of up to J=3 directly
     preceding co-registered images for multi-lag construction confirmation.

Because the memory interface exchanges only candidate outlines and scalar
scores, any building extractor or change detector can be attached without
modifying network weights.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

from .geo_align import estimate_fft_shift, translate_array


def multi_lag_confirmation(lag_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate lag-1..J change scores into one confirmation score p(c) (Eq. 2).

    A building absent j months ago was absent in all earlier months l >= j.
    The inner mean pools look-backs expected to agree to suppress single-image
    noise, while the outer maximum allows construction in any recent month:

        p(c) = max_{1 <= j <= J} (1 / (J - j + 1)) * sum_{l=j}^{J} r_l(c)

    Args:
        lag_scores: Float array of shape (N, J) containing per-candidate lag-j
            change scores in [0, 1], with negative entries (< 0) indicating an
            unavailable or occluded look-back.

    Returns:
        p: Array of shape (N,) with confirmation scores (-1 where no lag is valid).
        has_valid: Boolean array of shape (N,) indicating at least one valid lag.
    """
    r = np.asarray(lag_scores, dtype=np.float64)
    if r.ndim == 1:
        r = r[:, None]
    good = r >= 0.0
    count = np.flip(np.cumsum(good[:, ::-1], axis=1), axis=1)
    total = np.flip(np.cumsum(np.where(good, r, 0.0)[:, ::-1], axis=1), axis=1)
    means = np.divide(total, count, out=np.full(total.shape, -1.0), where=count > 0)
    return means.max(axis=1), good.any(axis=1)


def lexicographic_rank(
    is_new: np.ndarray,
    joint_score: np.ndarray,
    *tie_breakers: np.ndarray,
) -> np.ndarray:
    """Sort candidate indices in descending lexicographic order (Eq. 3).

    Outlines new to the long-term map (n_t(c) = 1) strictly precede known
    structures, ordered within each tier by joint roof quality and visual
    confirmation q(c) * p(c) (with deterministic tie-breaking).

    Args:
        is_new: Binary/boolean indicator n_t(c) of shape (N,).
        joint_score: Continuous score q(c) * p(c) (or plug-in score s(c)) of shape (N,).
        *tie_breakers: Optional secondary descending keys (e.g., q(c), raw score).

    Returns:
        Sorted index array of shape (N,) ordered highest-priority first.
    """
    keys = (is_new, joint_score, *tie_breakers)
    n = len(keys[0])
    if n == 0:
        return np.empty(0, dtype=np.int64)
    return np.lexsort(
        (np.arange(n), *[-np.asarray(k, dtype=np.float64) for k in reversed(keys)])
    )


def _match_overlaps(
    label_map: np.ndarray,
    areas: np.ndarray,
    history: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    origin: np.ndarray,
    iou_threshold: float = 0.25,
) -> dict[int, list[tuple[float, int]]]:
    """Find stored map entries overlapping each current outline with IoU >= threshold."""
    found: dict[int, list[tuple[float, int]]] = {}
    for prev_labels, old_areas, prev_origin, start_id in history:
        delta = tuple(int(v) for v in (origin - prev_origin))
        aligned = translate_array(prev_labels, delta)
        shared = (label_map > 0) & (aligned > 0)
        if not shared.any():
            continue
        stride = len(old_areas)
        keys, inter = np.unique(
            label_map[shared].astype(np.int64) * stride + aligned[shared],
            return_counts=True,
        )
        new_id, old_id = np.divmod(keys, stride)
        iou = inter / (areas[new_id] + old_areas[old_id] - inter)
        keep = iou >= iou_threshold
        for j, p, v in zip(
            new_id[keep].tolist(), old_id[keep].tolist(), iou[keep].tolist()
        ):
            found.setdefault(j, []).append((-v, start_id + p))
    return found


class CumulativeLongTermMap:
    """Bit-exact cumulative long-term map M_t (Eqs. 1 and 4).

    Maintains previously admitted building outlines on the place reference grid.
    Eligible candidates (q(c) >= tau) are visited in descending pixel area so
    large standing roofs claim their stored matches before small noisy fragments;
    each stored entry explains at most one candidate outline per revisit.
    """

    def __init__(self, threshold: float = 0.6, iou_threshold: float = 0.25):
        self.threshold = float(threshold)
        self.iou_threshold = float(iou_threshold)
        self.origin = np.zeros(2, dtype=np.int64)
        self.history: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        self.next_id: int = 0

    def warm_start(self, prior_labels: np.ndarray) -> int:
        """Optionally initialize M_0 from an aligned external building label map."""
        lbl = np.asarray(prior_labels, dtype=np.int32)
        if lbl.max() <= 0:
            return 0
        areas = np.bincount(lbl.ravel()).astype(np.int32)
        areas[0] = 0
        keep = areas > 0
        q_ones = np.ones(len(areas), dtype=np.float64)
        q_ones[0] = 0.0
        entered = self.step((0, 0), [(lbl, areas, q_ones, keep)])
        return int(entered[0].sum())

    def step(
        self,
        shift_yx: tuple[int, int],
        layers: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        write_back: bool = True,
    ) -> list[np.ndarray]:
        """Execute one Read (+ optional Write) step against M_{t-1}.

        Args:
            shift_yx: Whole-pixel translation (dy, dx) mapping frame t-1 onto frame t.
            layers: Sequence of candidate route tuples `(labels, areas, quality, eligible)`
                where `labels` is HxW int32 (0=bg, 1..M=candidate IDs), `areas` is length M+1,
                `quality` is calibrated roof quality q(c) in [0, 1], and `eligible` is bool.
            write_back: If True, admit all unexplained eligible candidates into M_t (Eq. 4).
                Set False to evaluate a frozen static prior map.

        Returns:
            List of boolean arrays `n_t` (one per route, length M+1) where True means
            the candidate is eligible and new to the map (Eq. 1).
        """
        new_origin = self.origin + np.asarray(shift_yx, dtype=np.int64)
        starts: list[int] = []
        links: list[dict[int, list[tuple[float, int]]]] = []
        active: list[np.ndarray] = []
        entered: list[np.ndarray] = []
        start = self.next_id

        for labels, areas, quality, eligible in layers:
            ok = np.asarray(eligible, dtype=bool) & (np.asarray(quality) >= self.threshold)
            ok[0] = False
            masked = np.where(ok[labels], labels, 0)
            links.append(_match_overlaps(masked, areas, self.history, new_origin, self.iou_threshold))
            active.append(np.flatnonzero(ok))
            entered.append(np.zeros(len(areas), dtype=bool))
            starts.append(start)
            start += len(areas)

        # Visit eligible candidates in descending area; one-to-one explanation per revisit.
        order = [(r, int(j)) for r, subset in enumerate(active) for j in subset]
        order.sort(key=lambda item: (-int(layers[item[0]][1][item[1]]), item[0], item[1]))
        taken: set[int] = set()

        for r, j in order:
            explained = False
            for _, old_id in sorted(links[r].get(j, ())):
                if old_id not in taken:
                    taken.add(old_id)
                    explained = True
                    break
            if not explained:
                entered[r][j] = True

        if write_back:
            self.origin = new_origin
            for r, (labels, areas, _, _) in enumerate(layers):
                if entered[r].any():
                    admitted = np.where(entered[r][labels], labels, 0).astype(np.int32)
                    self.history.append((admitted, np.asarray(areas, dtype=np.int32), self.origin.copy(), starts[r]))
            self.next_id = start

        return entered


class SingleChannelU16Map:
    """Constant-size O(1) single-channel uint16 raster long-term map."""

    def __init__(self, threshold: float = 0.6, shape: tuple[int, int] = (1024, 1024), iou_threshold: float = 0.25):
        self.threshold = float(threshold)
        self.iou_threshold = float(iou_threshold)
        self.canvas = np.zeros(shape, dtype=np.uint16)
        self.areas = np.zeros(65536, dtype=np.int32)
        self.next_id = 1

    def step(
        self,
        shift_yx: tuple[int, int],
        layers: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        write_back: bool = True,
    ) -> list[np.ndarray]:
        canvas = (
            translate_array(self.canvas, shift_yx)
            if (shift_yx != (0, 0) and self.next_id > 1)
            else self.canvas
        )
        entered: list[np.ndarray] = []
        links: list[dict[int, list[tuple[float, int]]]] = []
        order: list[tuple[int, int]] = []

        for r, (labels, areas, quality, eligible) in enumerate(layers):
            ok = np.asarray(eligible, dtype=bool) & (np.asarray(quality) >= self.threshold)
            ok[0] = False
            entered.append(np.zeros(len(areas), dtype=bool))
            masked = np.where(ok[labels], labels, 0)
            shared = (masked > 0) & (canvas > 0)
            found: dict[int, list[tuple[float, int]]] = {}
            if shared.any():
                stride = int(canvas.max()) + 1
                keys, inter = np.unique(
                    masked[shared].astype(np.int64) * stride + canvas[shared],
                    return_counts=True,
                )
                new_id, old_id = np.divmod(keys, stride)
                iou = inter / (areas[new_id] + self.areas[old_id] - inter)
                good = iou >= self.iou_threshold
                for j, p, v in zip(new_id[good].tolist(), old_id[good].tolist(), iou[good].tolist()):
                    found.setdefault(j, []).append((-v, p))
            links.append(found)
            for j in np.flatnonzero(ok).tolist():
                order.append((r, j))

        order.sort(key=lambda v: (-int(layers[v[0]][1][v[1]]), v[0], v[1]))
        taken: set[int] = set()
        for r, j in order:
            explained = False
            for _, old_id in sorted(links[r].get(j, ())):
                if old_id not in taken:
                    taken.add(old_id)
                    explained = True
                    break
            if not explained:
                entered[r][j] = True

        if write_back:
            self.canvas = canvas.copy()
            for r, (labels, areas, _, _) in enumerate(layers):
                admit_ids = np.flatnonzero(entered[r])
                if len(admit_ids) == 0:
                    continue
                lut = np.zeros(len(areas), dtype=np.uint16)
                for j in admit_ids.tolist():
                    uid = min(self.next_id, 65535)
                    lut[j] = uid
                    self.areas[uid] = int(areas[j])
                    if self.next_id < 65535:
                        self.next_id += 1
                painted = lut[labels]
                nz = painted > 0
                self.canvas[nz] = painted[nz]
        return entered


class Binary1BitMap:
    """Ultra-compact O(1) single-channel 1-bit occupancy long-term map (~31.7 KB/tile zlib)."""

    def __init__(self, threshold: float = 0.6, overlap_frac: float = 0.35, shape: tuple[int, int] = (1024, 1024)):
        self.threshold = float(threshold)
        self.overlap_frac = float(overlap_frac)
        self.mask = np.zeros(shape, dtype=bool)

    def warm_start(self, prior_binary: np.ndarray) -> None:
        self.mask |= np.asarray(prior_binary, dtype=bool)

    def step(
        self,
        shift_yx: tuple[int, int],
        layers: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        write_back: bool = True,
    ) -> list[np.ndarray]:
        mask = (
            translate_array(self.mask.astype(np.uint8), shift_yx) > 0
            if (shift_yx != (0, 0) and self.mask.any())
            else self.mask
        )
        entered: list[np.ndarray] = []
        add_mask = np.zeros_like(mask)
        for labels, areas, quality, eligible in layers:
            ok = np.asarray(eligible, dtype=bool) & (np.asarray(quality) >= self.threshold)
            ok[0] = False
            ov = np.bincount(labels.ravel(), weights=mask.ravel(), minlength=len(areas))
            is_new = ok & ((ov / np.maximum(areas, 1)) < self.overlap_frac)
            is_new[0] = False
            entered.append(is_new)
            if is_new.any():
                add_mask |= is_new[labels]
        if write_back:
            self.mask = mask | add_mask
        return entered


@dataclass
class StoredFrame:
    month_id: int
    rgb: np.ndarray            # H x W x 3 uint8
    valid_mask: np.ndarray     # H x W bool
    shift_from_prev: tuple[int, int] = (0, 0)


class ShortTermEvidence:
    """Constant FIFO short-term evidence store E_t holding at most J recent frames."""

    def __init__(self, max_lags: int = 3):
        self.max_lags = int(max_lags)
        self._frames: deque[StoredFrame] = deque(maxlen=self.max_lags)

    def __len__(self) -> int:
        return len(self._frames)

    def aligned_references(
        self,
        current_month_id: int,
        shift_from_prev: tuple[int, int],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return up to J directly preceding frames aligned onto the current frame grid."""
        refs: list[tuple[np.ndarray, np.ndarray]] = []
        dy, dx = int(shift_from_prev[0]), int(shift_from_prev[1])
        expected_month = current_month_id - 1
        for frame in reversed(self._frames):
            if frame.month_id != expected_month:
                break
            aligned_rgb = translate_array(frame.rgb.transpose(2, 0, 1), (dy, dx)).transpose(1, 2, 0)
            aligned_valid = translate_array(frame.valid_mask.astype(np.uint8), (dy, dx)) > 0
            refs.append((aligned_rgb, aligned_valid))
            dy += frame.shift_from_prev[0]
            dx += frame.shift_from_prev[1]
            expected_month -= 1
            if len(refs) >= self.max_lags:
                break
        return refs

    def push(
        self,
        month_id: int,
        rgb: np.ndarray,
        valid_mask: np.ndarray,
        shift_from_prev: tuple[int, int] = (0, 0),
    ) -> None:
        self._frames.append(
            StoredFrame(
                month_id=int(month_id),
                rgb=np.asarray(rgb, dtype=np.uint8),
                valid_mask=np.asarray(valid_mask, dtype=bool),
                shift_from_prev=(int(shift_from_prev[0]), int(shift_from_prev[1])),
            )
        )


class RevisitMemPipeline:
    """End-to-end Read-Judge-Write online cycle for one geographic place (Algorithm 1).

    Supports:
      - Cold-start (M_0 = empty) or optional FFT-aligned geographic prior warm-start (Eq. 5).
      - Bit-exact multi-layer (`exact`), single-channel `uint16`, or `1bit` map storage modes.
      - Any plug-in bi-temporal change scorer `pair_scorer(current_rgb, past_rgb) -> HxW prob`.
    """

    def __init__(
        self,
        admission_threshold: float = 0.6,
        max_lags: int = 3,
        map_mode: str = "exact",
        shape: tuple[int, int] = (1024, 1024),
        overlap_frac: float = 0.35,
    ):
        if map_mode == "exact":
            self.long_term_map = CumulativeLongTermMap(threshold=admission_threshold)
        elif map_mode == "uint16":
            self.long_term_map = SingleChannelU16Map(threshold=admission_threshold, shape=shape)
        elif map_mode == "1bit":
            self.long_term_map = Binary1BitMap(
                threshold=admission_threshold, overlap_frac=overlap_frac, shape=shape
            )
        else:
            raise ValueError(f"Unsupported map_mode={map_mode!r}; choose 'exact', 'uint16', or '1bit'.")
        self.map_mode = map_mode
        self.short_term = ShortTermEvidence(max_lags=max_lags)
        self._initialized = False

    def warm_start_with_prior(
        self,
        prior_labels: np.ndarray,
        first_roof_quality_map: np.ndarray | None = None,
        align_fft: bool = True,
        search_radius: int = 8,
    ) -> tuple[int, int]:
        """Optionally align (Eq. 5) and load a pre-existing external map P_geo into M_0."""
        shift = (0, 0)
        lbl = np.asarray(prior_labels, dtype=np.int32)
        if align_fft and first_roof_quality_map is not None and lbl.max() > 0:
            shift, _ = estimate_fft_shift(first_roof_quality_map, lbl > 0, radius=search_radius)
            lbl = translate_array(lbl, shift)
        if self.map_mode == "exact":
            self.long_term_map.warm_start(lbl)
        elif self.map_mode == "1bit":
            self.long_term_map.warm_start(lbl > 0)
        elif self.map_mode == "uint16":
            areas = np.bincount(lbl.ravel()).astype(np.int32)
            areas[0] = 0
            q_ones = np.ones(len(areas), dtype=np.float64)
            q_ones[0] = 0.0
            self.long_term_map.step((0, 0), [(lbl, areas, q_ones, areas > 0)])
        return shift

    def step(
        self,
        month_id: int,
        rgb: np.ndarray,
        valid_mask: np.ndarray,
        candidate_labels: np.ndarray,
        roof_quality: np.ndarray,
        budget_k: int = 10,
        shift_from_prev: tuple[int, int] = (0, 0),
        pair_scorer: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        external_scores: np.ndarray | None = None,
        min_area: int = 4,
        min_visibility: float = 0.9,
        write_back: bool = True,
    ) -> dict[str, np.ndarray]:
        """Run one online revisit cycle (Read -> Judge -> Write).

        Args:
            month_id: Monotonic integer month index (e.g., 12 * year + month).
            rgb: Current image HxWx3 uint8.
            valid_mask: Current cloud-free validity mask HxW bool.
            candidate_labels: HxW int32 candidate label map (0=background, 1..M=outlines).
            roof_quality: Calibrated roof-quality score q(c) of shape (M+1,).
            budget_k: Report budget K emitted per revisit.
            shift_from_prev: Whole-pixel translation (dy, dx) aligning frame t-1 to frame t.
            pair_scorer: Optional callable `(rgb_t, rgb_past) -> HxW change probability in [0, 1]`.
            external_scores: Optional precomputed scalar score s(c) of shape (M+1,) for plug-in
                use behind the long-term map (bypassing `pair_scorer`).
            min_area: Minimum candidate pixel area (default 4 px at 4 m GSD).
            min_visibility: Minimum valid pixel fraction for candidate eligibility (default 0.9).

        Returns:
            Dictionary containing `top_k_ids`, `ranked_ids`, `is_new`, `confirmation_score`,
            and `ranking_score`.
        """
        labels = np.asarray(candidate_labels, dtype=np.int32)
        q = np.asarray(roof_quality, dtype=np.float64)
        areas = np.bincount(labels.ravel(), minlength=len(q)).astype(np.int32)
        vis_px = np.bincount(labels.ravel(), weights=valid_mask.ravel(), minlength=len(q))
        eligible = (areas >= min_area) & (vis_px >= min_visibility * areas)
        eligible[0] = False

        # 1. Read + optional Write Long-Term Map M_{t-1} -> M_t (Eqs. 1 & 4)
        is_new = self.long_term_map.step(
            shift_from_prev, [(labels, areas, q, eligible)], write_back=write_back
        )[0]

        # 2. Read Short-Term Evidence E_{t-1} -> confirmation score p(c) (Eq. 2)
        n_cands = len(q)
        p_conf = np.ones(n_cands, dtype=np.float64)
        has_valid_lag = np.zeros(n_cands, dtype=bool)

        if external_scores is not None:
            joint = np.asarray(external_scores, dtype=np.float64)
        else:
            refs = self.short_term.aligned_references(month_id, shift_from_prev)
            if pair_scorer is not None and refs:
                lag_matrix = np.full((n_cands, len(refs)), -1.0, dtype=np.float64)
                for lag_idx, (past_rgb, past_valid) in enumerate(refs):
                    prob_map = np.asarray(pair_scorer(rgb, past_rgb), dtype=np.float64)
                    both_valid = valid_mask & past_valid
                    seen = np.bincount(labels.ravel(), weights=both_valid.ravel(), minlength=n_cands)
                    total = np.bincount(
                        labels.ravel(),
                        weights=(prob_map * both_valid).ravel(),
                        minlength=n_cands,
                    )
                    good = eligible & (seen >= min_visibility * areas)
                    lag_matrix[good, lag_idx] = total[good] / np.maximum(seen[good], 1.0)
                p_conf, has_valid_lag = multi_lag_confirmation(lag_matrix)
                joint = np.where(has_valid_lag, q * p_conf, q)
            else:
                joint = q.copy()

        # 3. Judge: Lexicographic ranking over eligible candidate IDs 1..M (Eq. 3)
        usable_ids = np.flatnonzero(eligible)
        order = lexicographic_rank(is_new[usable_ids], joint[usable_ids], q[usable_ids])
        ranked_ids = usable_ids[order]
        top_k = ranked_ids[:budget_k] if self._initialized else np.empty(0, dtype=np.int64)

        # 4. Write Short-Term Evidence E_{t-1} -> E_t (FIFO push)
        self.short_term.push(month_id, rgb, valid_mask, shift_from_prev)
        self._initialized = True

        return {
            "top_k_ids": top_k,
            "ranked_ids": ranked_ids,
            "is_new": is_new,
            "confirmation_score": p_conf,
            "ranking_score": joint,
        }


# Backward-compatible alias
RevisitMemoryPipeline = RevisitMemPipeline
