"""Evaluation metrics for fixed-budget online new-building detection (Section IV-C).

Implements:
  - Maximum-cardinality, maximum-IoU-sum bipartite one-to-one matching (IoU > 0.25)
  - Report Precision (P@K) and Three-Month Detection Rate (R@K) (Eqs. 6--7)
  - Five-way top-K report error decomposition (on_time, repeat, old, non_building, other)
  - Budget-free object-level Average Precision (AP)
  - Paired regional bootstrap 95% confidence intervals (10,000 draws)
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import networkx as nx
import numpy as np


def observable_building_ids(
    id_raster: np.ndarray,
    valid_mask: np.ndarray,
    min_area: int = 4,
    min_visibility: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean eligibility mask and pixel areas for ground-truth building IDs.

    An official building footprint is scorable when it covers >= 4 pixels,
    is >= 90% cloud-free/visible, and does not touch the tile border.
    """
    spans = np.bincount(id_raster.ravel())
    lit = np.bincount(id_raster[valid_mask], minlength=len(spans))
    allowed = (spans >= min_area) & (lit >= min_visibility * spans)
    border_ids = np.unique(
        np.r_[id_raster[0], id_raster[-1], id_raster[:, 0], id_raster[:, -1]]
    )
    allowed[border_ids] = False
    allowed[0] = False
    return allowed, spans


def candidate_gt_pairs(
    id_raster: np.ndarray,
    allowed_gt: np.ndarray,
    gt_areas: np.ndarray,
    cand_labels: np.ndarray,
    cand_areas: np.ndarray,
    iou_threshold: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute all (candidate_id, gt_id, iou) pairs strictly exceeding `iou_threshold`."""
    both = allowed_gt[id_raster] & (cand_labels > 0)
    if not both.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    stride = len(cand_areas)
    keys, inter = np.unique(
        id_raster[both].astype(np.int64) * stride + cand_labels[both],
        return_counts=True,
    )
    gt_ids, cand_ids = np.divmod(keys, stride)
    union = gt_areas[gt_ids] + cand_areas[cand_ids] - inter
    iou = inter / union
    keep = iou > iou_threshold
    return cand_ids[keep], gt_ids[keep], iou[keep]


def bipartite_match_one_to_one(
    edges: Iterable[tuple[int, int, float]],
) -> dict[int, int]:
    """Maximum-cardinality bipartite matching breaking ties by maximum IoU sum.

    Convention: candidate keys are negative integers (`-(cand_idx + 1)`),
    ground-truth building IDs are positive integers (`gt_id >= 1`).

    Returns:
        Mapping `{candidate_key: matched_gt_id}`.
    """
    neighbors: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for cand_key, gt_id, iou in edges:
        neighbors[cand_key].append((gt_id, float(iou)))
        neighbors[gt_id].append((cand_key, float(iou)))

    result: dict[int, int] = {}
    while neighbors:
        start = next(iter(neighbors))
        pending = [start]
        component: dict[int, list[tuple[int, float]]] = {}
        while pending:
            v = pending.pop()
            if v not in neighbors:
                continue
            adj = neighbors.pop(v)
            component[v] = adj
            pending.extend(n for n, _ in adj)

        buildings = [v for v in component if v > 0]
        candidates = [v for v in component if v < 0]
        if len(buildings) == 1:
            b = buildings[0]
            best_c = max(component[b], key=lambda x: (x[1], x[0]))[0]
            result[best_c] = b
        elif len(candidates) == 1:
            c = candidates[0]
            best_b = max(component[c], key=lambda x: (x[1], -x[0]))[0]
            result[c] = best_b
        else:
            g = nx.Graph()
            g.add_weighted_edges_from(
                (c, b, w)
                for c, adj in sorted(component.items())
                if c < 0
                for b, w in sorted(adj)
            )
            for u, v in nx.max_weight_matching(g, maxcardinality=True):
                result[min(u, v)] = max(u, v)
    return result


def average_precision(
    ranked_positions: np.ndarray,
    edge_pos: np.ndarray,
    edge_gt: np.ndarray,
    edge_iou: np.ndarray,
    iou_threshold: float,
    num_targets: int,
) -> float:
    """Budget-free object-level Average Precision over a full candidate ranking."""
    if num_targets <= 0:
        return 0.0
    rank_of = np.empty(len(ranked_positions), dtype=np.int64)
    rank_of[ranked_positions] = np.arange(len(ranked_positions))

    ok = edge_iou > iou_threshold
    options: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for pos, gt_id, iou in zip(edge_pos[ok].tolist(), edge_gt[ok].tolist(), edge_iou[ok].tolist()):
        options[pos].append((-iou, gt_id))

    claimed: set[int] = set()
    hit_ranks: list[int] = []
    for pos in sorted(options, key=lambda p: rank_of[p]):
        for _, gt_id in sorted(options[pos]):
            if gt_id not in claimed:
                claimed.add(gt_id)
                hit_ranks.append(int(rank_of[pos]))
                break
    if not hit_ranks:
        return 0.0
    hit_ranks.sort()
    prec = np.arange(1, len(hit_ranks) + 1, dtype=np.float64) / (np.asarray(hit_ranks) + 1.0)
    return float(prec.sum() / num_targets)


def paired_bootstrap_ci(
    deltas: Sequence[float],
    n_draws: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261127,
) -> tuple[float, float]:
    """Two-sided paired bootstrap confidence interval over region-level score differences."""
    arr = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_draws, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


@dataclass
class RegionEvaluator:
    """Online evaluator for one geographic region across monthly revisits (Eqs. 6--7)."""

    budgets: tuple[int, ...] = (1, 5, 10, 20, 100)
    timeliness_months: int = 3
    iou_threshold: float = 0.25
    _seen_gt: set[int] = field(default_factory=set)
    _first_seen: dict[int, tuple[int, bool]] = field(default_factory=dict)
    _born_month: dict[int, int] = field(default_factory=dict)
    _reported_gt: dict[int, set[int]] = field(default_factory=dict)
    _found_gt: dict[int, set[int]] = field(default_factory=dict)
    _total_reports: dict[int, int] = field(default_factory=dict)
    _kinds_at_10: dict[str, int] = field(
        default_factory=lambda: {k: 0 for k in ("on_time", "repeat", "old", "non_building", "other")}
    )
    _scored_images: int = 0
    _cohort_size: int = 0

    def __post_init__(self) -> None:
        for k in self.budgets:
            self._reported_gt[k] = set()
            self._found_gt[k] = set()
            self._total_reports[k] = 0

    def update(
        self,
        month_id: int,
        is_first_frame: bool,
        eligible_month: bool,
        gt_id_raster: np.ndarray,
        valid_mask: np.ndarray,
        cand_labels: np.ndarray,
        ranked_cand_ids: np.ndarray,
        non_building_mask: np.ndarray | None = None,
    ) -> None:
        """Score one revisit month against official ground-truth building IDs."""
        annotated = set(np.unique(gt_id_raster).tolist()) - {0}
        for b in annotated:
            self._first_seen.setdefault(b, (month_id, is_first_frame))

        if eligible_month and not is_first_frame:
            allowed, gt_areas = observable_building_ids(gt_id_raster, valid_mask)
            observable = set(np.flatnonzero(allowed).tolist())
            new_this_month = observable - self._seen_gt
            for b in new_this_month:
                self._born_month[b] = month_id
            in_time = {
                b for b, m in self._born_month.items() if (month_id - m) < self.timeliness_months
            }

            cand_areas = np.bincount(cand_labels.ravel()).astype(np.int32)
            e_cid, e_gt, e_iou = candidate_gt_pairs(
                gt_id_raster, allowed, gt_areas, cand_labels, cand_areas, self.iou_threshold
            )

            for k in self.budgets:
                picks = ranked_cand_ids[:k]
                self._total_reports[k] += len(picks)
                pick_set = set(picks.tolist())
                edges = [
                    (-(int(cid) + 1), int(gid), float(iou))
                    for cid, gid, iou in zip(e_cid.tolist(), e_gt.tolist(), e_iou.tolist())
                    if cid in pick_set
                ]
                match = bipartite_match_one_to_one(edges)
                hit_ids = set(match.values())
                self._found_gt[k].update(hit_ids & in_time)

                if k == 10:
                    earlier = self._reported_gt[10]
                    for cid in picks.tolist():
                        gt_id = match.get(-(int(cid) + 1))
                        if gt_id is None:
                            if non_building_mask is not None and bool(non_building_mask[cid]):
                                kind = "non_building"
                            else:
                                kind = "other"
                        elif gt_id in earlier:
                            kind = "repeat"
                        elif gt_id in in_time:
                            kind = "on_time"
                        elif self._first_seen[gt_id][1] or (month_id - self._first_seen[gt_id][0]) >= self.timeliness_months:
                            kind = "old"
                        else:
                            kind = "other"
                        self._kinds_at_10[kind] += 1
                    self._reported_gt[10].update(hit_ids)

            self._cohort_size += len(new_this_month)
            self._scored_images += 1

        self._seen_gt |= annotated

    def summarize(self) -> dict[str, object]:
        """Compute P@K, R@K, and top-10 composition fractions for this region."""
        out: dict[str, object] = {
            "scored_images": self._scored_images,
            "new_buildings": self._cohort_size,
            "metrics": {},
            "composition_at_10": {},
        }
        for k in self.budgets:
            p_at_k = len(self._found_gt[k]) / max(self._total_reports[k], 1)
            r_at_k = len(self._found_gt[k]) / max(self._cohort_size, 1)
            out["metrics"][f"P@{k}"] = p_at_k
            out["metrics"][f"R@{k}"] = r_at_k
        denom = max(self._total_reports.get(10, 0), 1)
        out["composition_at_10"] = {k: v / denom for k, v in self._kinds_at_10.items()}
        return out
