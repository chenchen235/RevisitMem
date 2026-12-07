<div align="center">

# RevisitMem: External Spatial Memory for Continuous Building Monitoring in Satellite Time Series

[![Project Page](https://img.shields.io/badge/Project-Website-2B5B8C?style=for-the-badge&logo=googlechrome&logoColor=white)](https://chenchen235.github.io/RevisitMem/)
[![Paper](https://img.shields.io/badge/Paper-Preprint-8B1A22?style=for-the-badge&logo=arxiv&logoColor=white)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E8B57?style=for-the-badge)](LICENSE)

*Persistent, model-agnostic external long- and short-term spatial memory decoupled from fixed neural weights for continuous satellite building monitoring.*

<p align="center">
  <img src="assets/teaser.png" alt="RevisitMem new task formulation, online top-K protocol, and paradigm shift on real SpaceNet 7 scenes" width="100%">
</p>

</div>

---

## Highlights

> **Why a new task & paradigm?** Regular low-Earth-orbit satellite time series shift urban remote sensing toward continuous building monitoring for incremental map updating and land-use inspection, where analysts can verify only a finite shortlist per cycle. Single-date segmentation buries ~26 new buildings among ~6,300 standing roofs (0.4% base rate), stateless change detectors waste **16.4%–39.3%** of human review slots on repeat false alarms, static GIS maps age after compilation, test-time adaptation (TTA) cannot store per-building history, and dense feature caches impose heavy storage and encoder lock-in.

| Dimension | Key Result |
| :--- | :--- |
| **Accuracy (SpaceNet 7, 33 Regions)** | **45.2% P@1** & **35.5% P@5** with DINOv3 (**4.3×** single-image ranking; +27.1 pts over single-image, **+10.7 P@5** over ContUrbanCD, **+6.9 P@5** over SNUNet; online TTA shifts ResNet-18 R@10 by at most **0.15 pts** vs. **+10.97 pts** from external memory, with all four TTA 95% CIs spanning zero) |
| **Repeat-Alert Elimination & Cloud Recovery** | Cuts repeat false alarms by **>90%** (16.4%–39.3% → **1.1%**); on pure $x_t$-only cloud-recovery streams, cuts post-cloud standing-roof amnesia from **99.4%–99.7%** down to **8.7%–11.3%** |
| **Plug-In Generality** | Attaching the cumulative long-term map lifts **8 / 8** unchanged detectors on both ResNet-18 (+5.5 P@5) and DINOv3 (**+8.5 P@5** mean gain) without retraining |
| **Evidence-Guided Online Updating** | **Three-state buffered confirmation (1,2,3)** protects unreviewed new roofs from premature background marking (up to **47.8% P@1 / 36.9% P@5** on ContUrbanCD); **forgetting building grid** traces a smooth common-denominator clearing frontier (**31.4%→64.9%→78.5%→85.4%** across $\lambda_{\text{abs}}\in[0.20,1.0]$ on DINOv3) with **0.0%** cloud forgetting |
| **Legacy-Map Reuse (0.18 s FFT) & Jitter** | Cold-start beats static 2017 OSM (+7.1 P@5) and static 100% maps (+3.8 P@5); label-free **0.18 s Fourier registration** snaps 16 m shifted maps to **0.03 px** error (Dhaka 18.0 m OSM to 0 px), lifting DINOv3 to **47.9% P@1 / 37.6% P@5**; under coupled raw-image $\pm 1$–$2$ px jitter, +1 px dilated 1-bit lookup cuts repeats **2.2–4.0×** and leads every metric on both encoders |
| **Cross-Sensor Transfer & Map Updating** | Zero-shot 4-date pixel roof-history probing on **0.5 m WorldView-2** (128 Chengdu TSCD sites) reaches **92.5% top-1% precision / 0.682 AP / 64.9% F1 / 48.1% IoU** (+52.5 top-1% / +27.4 F1 over fixed-$1\times$ 0.5 m DINOv3-Siamese-CD); **2.0×** higher 12-month automated map-updating coverage (**26.9%** vs. 13.2%) |
| **Wide-Area Deployment Efficiency** | Decoupled operating tiers (ResNet-18): **5.3 ms/image** in-memory RAM state overhead (**14.7 MB/tile**), recommended near-lossless JPEG-95 at **1.46 MB/tile** (**81.1 GB** per $10^6\text{ km}^2$ urban land, 39.5 ms I/O), or extreme archival **0.23 MB/tile** (**12.9 GB** per $10^6\text{ km}^2$ — **810× smaller** than ResNet-18 FP16 caches and **432× smaller** than full-tile $1\times$ DINOv3 FP16 caches) |

---

## Framework Overview

<p align="center">
  <img src="assets/framework.png" alt="RevisitMem External Long- and Short-Term Spatial Memory Architecture" width="100%">
</p>

For every geographic location, **RevisitMem** keeps all neural weights fixed and integrates three mechanisms addressing three progressive challenges:

1. **External Long- and Short-Term Spatial Memory** — pairs a cumulative **long-term building map** ($\mathcal{M}_t$, retaining standing roofs across clouds) with a **fixed-window short-term image buffer** ($\mathcal{E}_t$, at most $J=3$ co-registered recent revisits) behind a clean **polygon-and-score interface**, enabling any unchanged extractor or change detector to plug in directly via multi-revisit pooling and two-tier priority ranking.
2. **Evidence-Guided Online Memory Updating** — combines **three-state buffered confirmation** (`Unoccupied ⇄ Tentative -> Confirmed`, locking reported alerts immediately while buffering unreviewed high-change outlines across three revisits) with a constant-size **forgetting building grid** ($L_t$) that clears demolished roofs while ignoring cloud cover.
3. **Legacy-Map Registration & Compact 1-Bit Encoding** — safely reuses shifted existing external maps (e.g., OSM or municipal cadastres) via label-free **0.18 s Fourier registration**, and compresses footprints into an undilated **1-bit binary map** with optional **+1 px lookup dilation** (**31.7 KB/tile**; **0.23 MB/tile** with WebP-50 short-term buffer).

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/chenchen235/RevisitMem.git
cd RevisitMem
pip install -e .
```

### 2. Zero-Download End-to-End Demo

Run our self-contained 12-month revisit demo verifying repeat suppression, label-free 4-pixel FFT legacy-map registration (0 px residual error), and lossless sparse + 1-bit + WebP-50 serialization:

```bash
python scripts/demo_synthetic_revisit.py
```

### 3. Run Unit Tests, Benchmarks & Verification Scripts

```bash
python -m unittest discover -s tests -v
python scripts/benchmark_storage.py
python scripts/eval_spacenet7.py                       # inspect exact 59-region SpaceNet 7 splits
python scripts/inspect_paper_results.py                # verify headline metrics from saved JSONs
python scripts/eval_geoprior_fft.py --synthetic        # label-free FFT legacy-map registration
python scripts/eval_tscd_zeroshot.py --synthetic       # zero-shot cross-sensor transfer & bootstrap CI
python scripts/eval_continual_map.py --budget 10       # 12-month automated map-updating simulation
python scripts/train_pair_scorer.py --synthetic-smoke  # PairChangeNet training & tuning-AP smoke test
```

### 4. Minimal Python API

```python
from revisitmem import RevisitMemPipeline

# Initialize external spatial memory for one geographic tile (from scratch or legacy-map warm-start)
memory = RevisitMemPipeline(
    admission_threshold=0.60,   # tau selected on tuning regions
    max_lags=3,                 # fixed-window J=3 short-term image buffer
    map_mode="exact",           # "exact" | "uint16" | "1bit"
)

# Optional: align and reuse a shifted existing external map (e.g., OSM) via label-free 0.18 s FFT
# shift_yx = memory.warm_start_with_prior(prior_labels, first_roof_quality_map, align_fft=True)

# Online revisit cycle (Algorithm 1: Read -> Judge -> Write)
result = memory.step(
    month_id=2019 * 12 + 11,
    rgb=current_rgb,                  # HxWx3 uint8
    valid_mask=cloud_free_mask,       # HxW bool
    candidate_labels=cand_id_map,     # HxW int32 from any building extractor (ResNet-18 / DOFA / DINOv3)
    roof_quality=calibrated_q,        # (M+1,) float in [0, 1]
    budget_k=10,                      # finite analyst review quota K
    shift_from_prev=(dy, dx),         # phase-correlation translation from frame t-1
    pair_scorer=my_change_scorer,     # any bi-temporal scorer (or pass external_scores=s_c directly)
)
top_k_outlines = result["top_k_ids"]
```

---

## Main Quantitative Results

### 1. SpaceNet 7 Main Test Set (33 Regions, 712 Scored Images, 18,787 New Buildings; 3-Seed Mean, %)

| Method | R18 P@1 | R18 P@5 | R18 P@10 | R18 R@10 | DINOv3 P@1 | DINOv3 P@5 | DINOv3 P@10 | DINOv3 R@10 | DINOv3 R@100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Current-image baseline | 9.8 | 8.2 | 7.7 | 4.7 | 10.6 | 8.3 | 7.7 | 4.8 | 20.3 |
| Mismatched-location history (1 km shift) | 5.1 | 4.5 | 4.5 | 2.3 | 4.2 | 3.9 | 3.9 | 2.0 | 13.0 |
| ContUrbanCD (TGRS 2025) | 34.5 | 24.5 | 19.6 | 11.7 | 34.3 | 24.8 | 19.8 | 11.8 | 36.2 |
| Long-term map only | 28.5 | 22.6 | 19.2 | 11.0 | 27.9 | 24.5 | 21.3 | 12.0 | 33.4 |
| Short-term evidence only ($J=3$) | 37.1 | 26.6 | 21.7 | 13.6 | 35.9 | 27.1 | 21.9 | 13.9 | 39.0 |
| **RevisitMem (ours, from scratch)** | **41.5** | **31.6** | **25.3** | **14.9** | **45.2** | **35.5** | **28.8** | **17.3** | **41.4** |
| **RevisitMem (+ FFT-aligned prior)** | **43.3** | **32.9** | — | **15.5** | **47.8** | **37.6** | — | **18.2** | **43.9** |

### 2. Plug-In Gains Across Eight Unchanged Detectors (DINOv3 Candidates, %)

| Detector Family | Base Detector | Standalone P@5 | **+ Our Long-Term Map P@5** | Gain ($\Delta$P@5) | Gain ($\Delta$R@10) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Per-pixel statistical | Image diff. (CVA) | 19.0 | **29.3** | +10.2 | +4.6 |
| Per-pixel statistical | CCDC-style test | 14.7 | **25.1** | +10.4 | +4.8 |
| Per-pixel statistical | BFAST-Monitor-style | 11.7 | **21.6** | +9.8 | +5.4 |
| Bi-temporal deep | FC-Siam-diff | 27.5 | **36.0** | +8.5 | +2.3 |
| Bi-temporal deep | SNUNet-CD | 28.6 | **35.8** | +7.2 | +2.2 |
| Bi-temporal deep | BIT | 27.0 | **34.0** | +7.0 | +3.0 |
| Bi-temporal deep | ScratchFormer | 27.0 | **33.9** | +6.8 | +2.4 |
| Multi-temporal SITS | ContUrbanCD | 24.8 | **32.8** | +8.1 | +4.4 |
| *Mean across 8 detectors* | *Weights unchanged (8/8 lifted)* | — | — | **+8.5** | **+3.6** |

### 3. Per-Place Memory Storage & Wide-Area Projections (18.0 km²/tile, 23.7 Months)

| Memory Representation | Per Tile (18.0 km²) | Global Urban ($10^6\text{ km}^2$) | vs. CNN Features | SpaceNet 7 P@1 / P@5 |
| :--- | :---: | :---: | :---: | :---: |
| ResNet-18 FP16 feature cache ($J=3$) | 188.7 MB | 10.5 TB | 1× | — |
| Per-place adapted weights (full copy) | 106.4 MB | 5.9 TB | 1.8× | — |
| DINOv3 FP16 feature cache ($J=3$, full $1\times$ tile) | 100.7 MB | 5.6 TB | 1.9× | — |
| RevisitMem — Lossless archive (sparse + WebP-LL) | 3.64 MB | 201.8 GB | 52× smaller | 40.8% / 32.8% |
| RevisitMem — Compact (sparse + JPEG-95) | 1.46 MB | 81.1 GB | 129× smaller | 40.8% / 32.7% |
| **RevisitMem — Extreme (1-bit + WebP-50)** | **0.23 MB** | **12.9 GB** | **810× smaller** | **42.7% / 31.2%** |
| Long-term map $B_T$ alone (1-bit binary) | **31.7 KB** | **1.8 GB** | — | — |

---

## Visual Highlights

### Qualitative Comparison on SpaceNet 7 (4 Consecutive Monthly Acquisitions)
<p align="center">
  <img src="assets/qualitative_sn7.png" alt="Four-method qualitative comparison on SpaceNet 7" width="100%">
</p>

### Label-Free FFT Legacy-Map Registration (Las Vegas 16 m Shift & Real 2017 Dhaka OSM 18.0 m Shift)
<p align="center">
  <img src="assets/geoalign.png" alt="FFT cross-source legacy-map registration" width="100%">
</p>

### Zero-Shot Transfer to 0.5 m WorldView-2 (Chengdu TSCD) & Storage Scalability
<p align="center">
  <img src="assets/qualitative_tscd.png" alt="Zero-shot WorldView-2 TSCD transfer" width="100%">
</p>
<p align="center">
  <img src="assets/storage.png" alt="Storage scalability and precision-storage trade-off" width="100%">
</p>

---

## Datasets & Geographic Splits

To prevent spatial data leakage, we partition the 60 public scenes (59 geographically disjoint regions) of **SpaceNet 7 (MUDS)** strictly by location. The exact tile lists are provided in [`splits/spacenet7_59regions_splits.json`](splits/spacenet7_59regions_splits.json):

| Split | Tiles | Disjoint Regions | Monthly Frames | Role |
| :--- | :---: | :---: | :---: | :--- |
| `train` | 14 | 14 | 334 | Training all extractors & change detectors |
| `tuning` | 4 | 4 | 96 | Calibration curve $q(c)$, threshold $\tau$, fusion selection |
| `test_main_33` | 33 | 33 | 781 (712 scored) | Main benchmark (18,787 new buildings) |
| `test_secondary_8` | 9 | 8 | 212 (193 scored) | Secondary benchmark (3,727 new buildings) |

- **SpaceNet 7**: Download from [AWS Open Data Registry (`spacenet-dataset`)](https://registry.opendata.aws/spacenet/) and verify paths with `python scripts/eval_spacenet7.py --data-root /path/to/SN7/train`.
- **TSCD (WorldView-2, 0.5 m)**: Official 128-site Chengdu test split from [COUD / TSCD](https://github.com/ZhengJianwei2/TSCD).
- **Pretrained Backbones**: Official [DOFA ViT-B/16](https://github.com/zhu-xlab/DOFA) and [DINOv3 ViT-L/16 SAT-493M](https://github.com/facebookresearch/dinov3) weights load directly into `revisitmem.models.DOFAEncoder` and `DINOv3SatelliteEncoder`.

---

## Repository Structure

```text
RevisitMem/
├── revisitmem/
│   ├── memory.py              # CumulativeLongTermMap (exact/uint16/1bit), ShortTermEvidence, RevisitMemPipeline
│   ├── geo_align.py           # Label-free 0.18 s FFT legacy-map registration
│   ├── calibration.py         # Monotone isotonic roof-quality calibration (PAV)
│   ├── storage.py             # Lossless tight-bbox zlib, 1-bit & WebP/JPEG FIFO codecs, wide-area projections
│   ├── registration.py        # Masked phase-correlation translation registration
│   ├── metrics.py             # P@K, R@K, bipartite 1-to-1 matching, 5-way error decomposition, AP & bootstrap CI
│   ├── data/splits.py         # Loader for the 59-region SpaceNet 7 benchmark splits
│   └── models/                # ResNet-18 U-Net, DOFA, DINOv3, PairChangeNet, CVA/CCDC/BFAST, FC-Siam-diff/SNUNet/BIT/ScratchFormer
├── splits/
│   └── spacenet7_59regions_splits.json
├── results/                   # Saved SpaceNet 7, TSCD, GeoPrior, timing & storage summary JSONs
├── scripts/
│   ├── demo_synthetic_revisit.py
│   ├── benchmark_storage.py
│   ├── eval_spacenet7.py
│   ├── train_pair_scorer.py   # Train PairChangeNet or vendored bi-temporal detectors (BCE + Dice, AP early stop)
│   ├── eval_geoprior_fft.py   # Static external maps vs. label-free FFT registration & M_0 warm-start
│   ├── eval_tscd_zeroshot.py  # Zero-shot Chengdu WorldView-2 TSCD transfer & paired bootstrap CI
│   ├── eval_continual_map.py  # 12-month automated map-updating simulation (K=10/month)
│   └── inspect_paper_results.py
├── tests/
│   └── test_revisitmem.py
├── assets/                    # Figures for README
└── docs/                      # Ready-to-deploy GitHub Pages project website
```

---

## Citation

If you find **RevisitMem** useful in your research, please consider citing:

```bibtex
@article{chen2026revisitmem,
  title   = {RevisitMem: External Spatial Memory for Continuous Building Monitoring in Satellite Time Series},
  author  = {Chen, Chen},
  journal = {Preprint},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE). See `LICENSE` and `revisitmem/models/detectors/SOURCES.json` for upstream baseline attributions.
