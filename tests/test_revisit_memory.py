"""Unit tests verifying Revisit Memory algorithms, codecs, metrics, splits, and PyTorch models."""
from __future__ import annotations

import unittest
import numpy as np
import torch

from revisit_memory import (
    Binary1BitMap,
    CumulativeLongTermMap,
    RegionEvaluator,
    RevisitMemoryPipeline,
    SingleChannelU16Map,
    apply_calibration,
    average_precision,
    bipartite_match_one_to_one,
    decode_exact_bbox_masks,
    encode_1bit_mask,
    encode_exact_bbox_masks,
    encode_fifo_frame,
    estimate_fft_shift,
    fit_isotonic_curve,
    lexicographic_rank,
    multi_lag_confirmation,
    paired_bootstrap_ci,
    project_geographic_footprint_gb,
    translate_array,
)
from revisit_memory.data import load_spacenet7_splits
from revisit_memory.models import (
    DETECTOR_NAMES,
    DOFAEncoder,
    FoundationDecoderBase,
    PairChangeNet,
    PixelTemporalHistory,
    ResNet18UNet,
    RoofOutlineExtractor,
    build_detector,
    cva_change_map,
)


class TestRevisitMemoryCore(unittest.TestCase):
    def test_multi_lag_confirmation_eq2(self):
        # Lag-1=0.2, Lag-2=0.8, Lag-3=0.9 -> means: j=1:(0.2+0.8+0.9)/3=0.633, j=2:(0.8+0.9)/2=0.85, j=3:0.9 -> max=0.9
        r = np.array([[0.2, 0.8, 0.9], [0.7, -1.0, -1.0], [-1.0, -1.0, -1.0]])
        p, seen = multi_lag_confirmation(r)
        self.assertTrue(np.allclose(p[:2], [0.9, 0.7]))
        self.assertEqual(seen.tolist(), [True, True, False])

    def test_lexicographic_ranking_eq3(self):
        is_new = np.array([0, 1, 0, 1])
        score = np.array([0.99, 0.20, 0.95, 0.80])
        order = lexicographic_rank(is_new, score)
        # New outlines (3 then 1) must strictly precede known outlines (0 then 2)
        self.assertEqual(order.tolist(), [3, 1, 0, 2])

    def test_cumulative_map_occlusion_retention_and_exact_codec(self):
        h = w = 64
        lt = CumulativeLongTermMap(threshold=0.5)
        lbl1 = np.zeros((h, w), dtype=np.int32)
        lbl1[10:20, 10:20] = 1  # Building A
        lbl1[30:40, 30:40] = 2  # Building B
        areas = np.bincount(lbl1.ravel()).astype(np.int32)
        q = np.array([0.0, 0.9, 0.9])
        keep = np.array([False, True, True])

        # t=1: both admitted
        e1 = lt.step((0, 0), [(lbl1, areas, q, keep)])[0]
        self.assertEqual(e1[1:].tolist(), [True, True])

        # t=2: Building B temporarily hidden by haze -> only A observed
        lbl2 = np.where(lbl1 == 1, 1, 0)
        a2 = np.bincount(lbl2.ravel(), minlength=2).astype(np.int32)
        e2 = lt.step((0, 0), [(lbl2, a2, np.array([0.0, 0.9]), np.array([False, True]))])[0]
        self.assertEqual(e2[1:].tolist(), [False])

        # t=3: Haze clears, Building B reappears -> MUST still be recognized as known!
        e3 = lt.step((0, 0), [(lbl1, areas, q, keep)])[0]
        self.assertEqual(e3[1:].tolist(), [False, False])

        # Bit-exact tight-bbox zlib roundtrip
        blob, n_out = encode_exact_bbox_masks(lt.history)
        self.assertEqual(n_out, 2)
        decoded = decode_exact_bbox_masks(blob)
        self.assertEqual(len(decoded), len(lt.history))
        self.assertTrue(np.array_equal(lt.history[0][0], decoded[0][0]))

    def test_single_channel_maps(self):
        h = w = 64
        lbl = np.zeros((h, w), dtype=np.int32)
        lbl[12:20, 12:20] = 1
        areas = np.bincount(lbl.ravel()).astype(np.int32)
        q = np.array([0.0, 0.85])
        keep = np.array([False, True])
        for cls in (SingleChannelU16Map, Binary1BitMap):
            m = cls(threshold=0.5, shape=(h, w))
            self.assertTrue(m.step((0, 0), [(lbl, areas, q, keep)])[0][1])
            self.assertFalse(m.step((0, 0), [(lbl, areas, q, keep)])[0][1])

    def test_fft_cross_source_alignment_eq5(self):
        rng = np.random.default_rng(7)
        base = np.zeros((128, 128), dtype=np.float32)
        for _ in range(35):
            y, x = int(rng.integers(14, 110)), int(rng.integers(14, 110))
            base[y : y + 5, x : x + 6] = 0.9
        for shift in ((4, -3), (-4, 4), (0, -2), (3, 0)):
            misaligned = translate_array(base, shift)
            est, _ = estimate_fft_shift(base, misaligned > 0.5, radius=8)
            self.assertEqual(est, (-shift[0], -shift[1]))

    def test_isotonic_calibration_monotone(self):
        rng = np.random.default_rng(0)
        raw = rng.uniform(0, 1, size=500)
        real = (rng.uniform(0, 1, size=500) < raw).astype(float)
        curve = fit_isotonic_curve(raw, real, bins=25)
        ys = np.array(curve["y"])
        self.assertTrue(np.all(np.diff(ys) >= -1e-12))
        cal = apply_calibration(curve, np.array([0.1, 0.5, 0.9]))
        self.assertTrue(cal[0] <= cal[1] <= cal[2])

    def test_metrics_and_splits(self):
        match = bipartite_match_one_to_one([(-1, 10, 0.8), (-1, 20, 0.4), (-2, 10, 0.5)])
        self.assertEqual(match, {-1: 20, -2: 10})  # max cardinality = 2
        ap = average_precision(np.array([0, 1, 2]), np.array([0, 2]), np.array([10, 20]), np.array([0.6, 0.7]), 0.25, 2)
        self.assertAlmostEqual(ap, (1.0 / 1.0 + 2.0 / 3.0) / 2.0, places=5)
        lo, hi = paired_bootstrap_ci([0.1, 0.2, 0.15, 0.12, 0.18], n_draws=1000)
        self.assertTrue(0.0 < lo < hi)

        splits = load_spacenet7_splits()["summary"]
        self.assertEqual(splits["train"]["regions"], 14)
        self.assertEqual(splits["tuning"]["regions"], 4)
        self.assertEqual(splits["test_main_33"]["regions"], 33)
        self.assertEqual(splits["test_secondary_8"]["regions"], 8)

    def test_storage_codecs_and_projection(self):
        rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
        valid = np.ones((64, 64), dtype=bool)
        for tier in ("webp_lossless", "jpeg95", "webp75", "webp50"):
            rb, mb, dec = encode_fifo_frame(rgb, valid, tier=tier)
            self.assertGreater(len(rb), 0)
            self.assertGreater(len(mb), 0)
            self.assertEqual(dec.shape, rgb.shape)
        self.assertAlmostEqual(project_geographic_footprint_gb(0.233, 18.027), 12.925, places=1)

    def test_pytorch_models_forward(self):
        x = torch.randint(0, 256, (1, 3, 128, 128), dtype=torch.uint8)
        pair_net = PairChangeNet().eval()
        with torch.no_grad():
            logits = pair_net(x, x)
        self.assertEqual(tuple(logits.shape), (1, 1, 128, 128))

        ext_r18 = RoofOutlineExtractor(ResNet18UNet()).eval()
        with torch.no_grad():
            roof, edge = ext_r18(x)
        self.assertEqual(tuple(roof.shape), (1, 1, 128, 128))
        self.assertEqual(tuple(edge.shape), (1, 1, 128, 128))

        for name in ("siamdiff", "snunet", "scratchformer"):
            det = build_detector(name).eval()
            with torch.no_grad():
                out = det(x, x)
            self.assertEqual(tuple(out.shape), (1, 1, 128, 128))


if __name__ == "__main__":
    unittest.main()
