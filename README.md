<div align="center">

# Revisit Memory: External Spatial State for New-Building Detection in Satellite Time Series

[![Project Page](https://img.shields.io/badge/Project-Website-2B5B8C?style=for-the-badge&logo=googlechrome&logoColor=white)](https://chenchen235.github.io/revisit-memory/)
[![Paper](https://img.shields.io/badge/Paper-Preprint-8B1A22?style=for-the-badge&logo=arxiv&logoColor=white)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E8B57?style=for-the-badge)](LICENSE)

*Decoupling per-place spatial state from fixed neural weights for continuous monthly satellite monitoring.*

<p align="center">
  <img src="assets/teaser.png" alt="Revisit Memory paradigm comparison and SpaceNet 7 precision across extractors" width="100%">
</p>

</div>

---

## Highlights

> **Why a new task & paradigm?** Monthly satellite constellations shift urban remote sensing from **single-date segmentation** (which buries ~26 new roofs among ~6,300 standing buildings, 0.4% base rate) and **one-shot bi-temporal change detection** (which forgets prior detections and wastes **16.4%–39.3%** of analyst budgets on repeat reports) to **budgeted online revisit monitoring**—flagging each newly built structure *once*, within 3 months, under a fixed monthly inspection budget $K$.

| Dimension | Key Result |
| :--- | :--- |
| **Accuracy (SpaceNet 7, 33 Regions)** | **45.2% P@1** & **35.5% P@5** with DINOv3 (+27.1 pts over single-image ranking, **+10.7 pts** over ContUrbanCD, **>70×** larger gain than test-time adaptation) |
| **Repeat-Report Elimination** | Cuts repeat reports by **>90%** (39.3% current-only / 16.4% ContUrbanCD → **1.1%**) |
| **Plug-In Generality** | Attaching the cumulative long-term map improves **8 / 8** existing detectors on both ResNet-18 (+5.5 P@5) and DINOv3 (**+8.5 P@5** mean gain) without modifying weights |
| **External Map Warm-Start (Eq. 5)** | Cold-start already beats static 2017 OSM (+7.2 P@5) and static 100% maps (+3.8 P@5); label-free **0.18 s FFT alignment** recovers 16 m shifts to **0.03 px** error, lifting DINOv3 to **47.8% P@1 / 37.6% P@5** |
| **Cross-Sensor & Map Utility** | Zero-shot transfer to **0.5 m WorldView-2** (Chengdu TSCD, +16.3 to +47.8 top-1% precision) and **2.0×** higher 12-month continual map coverage |
| **Planetary-Scale Efficiency** | Only **5.3 ms/image** memory latency (RTX 4090) and down to **0.23 MB per 18.0 km² tile** (**12.9 GB** for $10^6\text{ km}^2$ of global urban land — **810× smaller** than dense CNN feature caches) |

---

## Framework Overview

<p align="center">
  <img src="assets/framework.png" alt="Revisit Memory Read-Judge-Write Framework" width="100%">
</p>

For every geographic place, **Revisit Memory** keeps network weights fixed and maintains two lightweight, label-free external stores:

1. **Cumulative Long-Term Map ($\mathcal{M}_t$)** — records previously admitted building outlines (`q(c) >= τ`) on the place reference grid, retaining standing structures across clouds and shadows while compressing down to **31.7 KB/tile** (1-bit occupancy) or **48.2 KB/tile** (bit-exact tight-bbox zlib). Operates **cold-start** ($\mathcal{M}_0 = \emptyset$) or optionally **warm-started** via one-time label-free FFT alignment of pre-existing vector maps (Eq. 5).
2. **Short-Term Evidence ($\mathcal{E}_t$)** — a constant FIFO window of at most $J = 3$ co-registered recent images read by any lightweight bi-temporal change scorer to produce a noise-resistant multi-lag confirmation score $p(c)$ (Eq. 2).

At every monthly revisit $t$, candidates are ranked lexicographically by `(n_t(c), q(c) * p(c))` (Eq. 3), the top-$K$ alerts are emitted, and all credible new outlines plus $x_t$ update $(\mathcal{M}_t, \mathcal{E}_t)$ online without ground-truth labels.

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/chenchen235/revisit-memory.git
cd revisit-memory
pip install -e .
```

### 2. Zero-Download End-to-End Demo

Run our self-contained 12-month revisit demo verifying repeat suppression, FFT 4-pixel cross-source prior alignment (0 px residual error), and bit-exact sparse + 1-bit + WebP-50 serialization:

```bash
python scripts/demo_synthetic_revisit.py
```

### 3. Run Unit Tests, Benchmarks & Verification Scripts

```bash
python -m unittest discover -s tests -v
python scripts/benchmark_storage.py
python scripts/eval_spacenet7.py                       # inspect exact 59-region SpaceNet 7 splits
python scripts/inspect_paper_results.py                # verify headline Tables II, X, XII from saved JSONs
python scripts/eval_geoprior_fft.py --synthetic        # FFT cross-source prior alignment (Eq. 5)
python scripts/eval_tscd_zeroshot.py --synthetic       # zero-shot cross-sensor transfer & bootstrap CI
python scripts/eval_continual_map.py --budget 10       # 12-month continual map-update simulation
python scripts/train_pair_scorer.py --synthetic-smoke  # PairChangeNet training & tuning-AP smoke test
```

### 4. Minimal Python API

```python
from revisit_memory import RevisitMemoryPipeline

# Initialize external spatial memory for one geographic tile (cold-start or warm-start)
memory = RevisitMemoryPipeline(
    admission_threshold=0.60,   # tau selected on tuning regions
    max_lags=3,                 # constant J=3 short-term FIFO window
    map_mode="exact",           # "exact" | "uint16" | "1bit"
)

# Optional: warm-start M_0 from a shifted external map (e.g., OSM) via label-free FFT (Eq. 5)
# shift_yx = memory.warm_start_with_prior(prior_labels, first_roof_quality_map, align_fft=True)

# Online monthly revisit cycle (Algorithm 1: Read -> Judge -> Write)
result = memory.step(
    month_id=2019 * 12 + 11,
    rgb=current_rgb,                  # HxWx3 uint8
    valid_mask=cloud_free_mask,       # HxW bool
    candidate_labels=cand_id_map,     # HxW int32 from any building extractor (ResNet-18 / DOFA / DINOv3)
    roof_quality=calibrated_q,        # (M+1,) float in [0, 1]
    budget_k=10,                      # fixed analyst verification budget K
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
| Current image alone | 9.8 | 8.2 | 7.7 | 4.7 | 10.6 | 8.3 | 7.7 | 4.8 | 20.3 |
| Other-place evidence (1 km shift) | 5.1 | 4.5 | 4.5 | 2.3 | 4.2 | 3.9 | 3.9 | 2.0 | 13.0 |
| ContUrbanCD (TGRS 2025) | 34.5 | 24.5 | 19.6 | 11.7 | 34.3 | 24.8 | 19.8 | 11.8 | 36.2 |
| Long-term map only | 28.5 | 22.6 | 19.2 | 11.0 | 27.9 | 24.5 | 21.3 | 12.0 | 33.4 |
| Short-term evidence only | 37.1 | 26.6 | 21.7 | 13.6 | 35.9 | 27.1 | 21.9 | 13.9 | 39.0 |
| **Revisit Memory (ours, cold-start)** | **41.5** | **31.6** | **25.3** | **14.9** | **45.2** | **35.5** | **28.8** | **17.3** | **41.4** |
| **Revisit Memory (+ aligned prior)** | **43.3** | **32.9** | — | **15.5** | **47.8** | **37.6** | — | **18.2** | **43.9** |

### 2. Plug-In Gains Across Eight Existing Change Detectors (DINOv3 Candidates, %)

| Detector Family | Base Detector | Standalone P@5 | **+ Our Long-Term Map P@5** | Gain (ΔP@5) | Gain (ΔR@10) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Per-pixel statistical | Image diff. (CVA) | 19.0 | **29.3** | +10.2 | +4.6 |
| Per-pixel statistical | CCDC-style test | 14.7 | **25.1** | +10.4 | +4.8 |
| Per-pixel statistical | BFAST-Monitor-style | 11.7 | **21.6** | +9.8 | +5.4 |
| Bi-temporal deep | FC-Siam-diff | 27.5 | **36.0** | +8.5 | +2.3 |
| Bi-temporal deep | SNUNet-CD | 28.6 | **35.8** | +7.2 | +2.2 |
| Bi-temporal deep | BIT | 27.0 | **34.0** | +7.0 | +3.0 |
| Bi-temporal deep | ScratchFormer | 27.0 | **33.9** | +6.8 | +2.4 |
| Multi-temporal SITS | ContUrbanCD | 24.8 | **32.8** | +8.1 | +4.4 |
| *Mean across 8 detectors* | *Weights unchanged (8/8 improved)* | — | — | **+8.5** | **+3.6** |

### 3. Per-Place Memory Storage & Planetary-Scale Projections (18.0 km²/tile, 23.7 Months)

| Memory Representation | Per Tile (18.0 km²) | Global Urban ($10^6\text{ km}^2$) | vs. CNN Features | SpaceNet 7 P@1 / P@5 |
| :--- | :---: | :---: | :---: | :---: |
| ResNet-18 fp16 feature cache ($J=3$) | 188.7 MB | 10.5 TB | 1× | — |
| Per-place adapted weights (full copy) | 106.4 MB | 5.9 TB | 1.8× | — |
| DINOv3 fp16 feature cache ($J=3$) | 56.6 MB | 3.1 TB | 3.3× | — |
| Revisit Memory — Bit-exact lossless (sparse + WebP-LL) | 3.64 MB | 201.8 GB | 52× smaller | 40.8% / 32.8% |
| Revisit Memory — Compact (sparse + JPEG-95) | 1.46 MB | 81.1 GB | 129× smaller | 40.8% / 32.7% |
| **Revisit Memory — Extreme (1-bit + WebP-50)** | **0.23 MB** | **12.9 GB** | **810× smaller** | **42.7% / 31.2%** |
| Long-term map $\mathcal{M}_T$ alone (1-bit binary) | **31.7 KB** | **1.8 GB** | — | — |

---

## Visual Highlights

### Qualitative Comparison on SpaceNet 7 (4 Consecutive Monthly Acquisitions)
<p align="center">
  <img src="assets/qualitative_sn7.png" alt="Four-method qualitative comparison on SpaceNet 7" width="100%">
</p>

### Label-Free FFT Cross-Source Prior Alignment (Las Vegas 16 m Shift & Real 2017 Dhaka OSM 16.5 m Shift)
<p align="center">
  <img src="assets/geoalign.png" alt="FFT cross-source geographic prior alignment" width="100%">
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
- **Pretrained Backbones**: Official [DOFA ViT-B/16](https://github.com/zhu-xlab/DOFA) and [DINOv3 ViT-L/16 SAT-493M](https://github.com/facebookresearch/dinov3) weights load directly into `revisit_memory.models.DOFAEncoder` and `DINOv3SatelliteEncoder`.

---

## Repository Structure

```text
revisit-memory/
├── revisit_memory/
│   ├── memory.py              # CumulativeLongTermMap (exact/uint16/1bit), ShortTermEvidence, RevisitMemoryPipeline (Eqs. 1–4, Alg. 1)
│   ├── geo_align.py           # Label-free FFT cross-source geographic prior alignment (Eq. 5)
│   ├── calibration.py         # Monotone isotonic roof-quality calibration (PAV)
│   ├── storage.py             # Bit-exact tight-bbox zlib, 1-bit & WebP/JPEG FIFO codecs, global projections
│   ├── registration.py        # Masked phase-correlation translation registration
│   ├── metrics.py             # P@K, R@K, bipartite 1-to-1 matching, 5-way error decomposition, AP & bootstrap CI
│   ├── data/splits.py         # Loader for the 59-region SpaceNet 7 benchmark splits
│   └── models/                # ResNet-18 U-Net, DOFA, DINOv3, PairChangeNet, CVA/CCDC/BFAST, FC-Siam-diff/SNUNet/BIT/ScratchFormer
├── splits/
│   └── spacenet7_59regions_splits.json
├── results/                   # Saved SpaceNet 7, TSCD, GeoPrior, timing & storage summary JSONs (Tables II–XII)
├── scripts/
│   ├── demo_synthetic_revisit.py
│   ├── benchmark_storage.py
│   ├── eval_spacenet7.py
│   ├── train_pair_scorer.py   # Train PairChangeNet or vendored bi-temporal detectors (BCE + Dice, AP early stop)
│   ├── eval_geoprior_fft.py   # Static external prior vs. Eq. (5) FFT alignment & M_0 warm-start
│   ├── eval_tscd_zeroshot.py  # Zero-shot Chengdu WorldView-2 TSCD transfer & paired bootstrap CI
│   ├── eval_continual_map.py  # 12-month continual map-update coverage simulation (K=10/month)
│   └── inspect_paper_results.py
├── tests/
│   └── test_revisit_memory.py
├── assets/                    # Figures for README
└── docs/                      # Ready-to-deploy GitHub Pages project website
```

---

## Citation

If you find **Revisit Memory** useful in your research, please consider citing:

```bibtex
@article{revisitmemory2026,
  title   = {Revisit Memory: External Spatial State for New-Building Detection in Satellite Time Series},
  author  = {Author Names},
  journal = {Preprint},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE). See `LICENSE` and `revisit_memory/models/detectors/SOURCES.json` for upstream baseline attributions.
