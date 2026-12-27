# GeoMode-FM: Physics-Guided Multi-Scale Cortical Manifold Representation Learning for Cross-Montage EEG Decoding and Source Imaging

Official PyTorch implementation for the *IEEE Transactions on Medical Imaging (IEEE TMI)* submission:

> **GeoMode-FM: Physics-Guided Multi-Scale Cortical Manifold Representation Learning for Cross-Montage EEG Decoding and Source Imaging**  
> Shengpeng Yu\*, Jipeng Luan, Shuo Li, and Wei Gao  
> (\*Corresponding author: `ysp@sdwu.edu.cn`)

---

## Overview

**GeoMode-FM** anchors EEG foundation modeling on canonical `fsaverage5` Laplace–Beltrami cortical geometric eigenmodes and a 4-shell Berg–Scherg Maxwell head model, resolving three central bottlenecks in sensor-space and biophysical EEG modeling:
1. **Exact Orthogonal Physics Decomposition**: Separates global cortical eigenmode trajectories ($S=64$, constant $O(S)$ hardware complexity) from 32-parcel Maxwell-beamformed focal cortical waveforms and a 20-parcel montage-invariant orthogonal physics residual.
2. **Virtual-Montage Forward-Projection Self-Supervision (VM-SSL)**: Embeds the physical Maxwell leadfield directly inside the pretraining loss for zero-shot dynamic super-resolution (36/36 unseen subjects) and zero-shot cortical dipole source imaging.
3. **Decoupled Three-View Adaptation (`GeoMode-FM v4`)**: Combines 32-parcel focal cortical convolutions, 20-parcel multi-band cortical Riemannian tangent-space connectivity ($\mathcal{T}_{\bar{\mathbf{C}}}\mathcal{S}_{++}^{20}$, 100% montage-invariant), and fine-band/aperiodic $1/f$ residual spectra under zero-degradation stacking.

---

## Main Benchmark Results ($n=5$ Fixed Seeds, Strictly Subject-Disjoint CV)

| Method | AD65 (19-ch) | AD/FTD/CN (19-ch) | PD60 (60-ch) | PD60 ($60\!\rightarrow\!19$ ZS) | MI (64-ch) | MI ($64\!\rightarrow\!19$ ZS) | 4-Bench. Mean | 128-ch VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GeoMode-FM v4 (Ours)** | **0.895** | **0.785** | **0.763** | **0.707** | **0.875** | **0.865** | **0.829** | **154.9 MB** |
| EEGNet (montage-bound) | 0.860 | 0.715 | 0.690 | N/A | **0.875** | N/A | 0.785 | — |
| REVE-Style (4D-PE MAE) | 0.822 | 0.693 | 0.723 | 0.683 | 0.860 | 0.846 | 0.774 | 670.6 MB |
| Scalp-PSD + SVM | 0.839 | 0.724 | 0.751 | N/A | 0.694 | N/A | 0.752 | — |
| CBraMod-Style | 0.842 | 0.698 | 0.692 | 0.652 | 0.599 | 0.594 | 0.708 | 670.6 MB |
| sLORETA-ROI | 0.857 | 0.733 | 0.685 | 0.667 | 0.545 | 0.546 | 0.705 | — |
| LUNA-Style | 0.808 | 0.723 | 0.614 | 0.627 | 0.511 | 0.490 | 0.664 | 670.6 MB |

- **Zero-Shot Dynamic Super-Resolution ($N=36$ unseen subjects)**: `19->64ch` PCC **0.709** vs `Static-GBF` 0.677 (**36/36** subjects win, $p = 9.999 \times 10^{-5}$, Cohen's $d = 2.34$).
- **Zero-Shot Cortical Source Imaging ($N=600$ single + $400$ dual `fsaverage5` sources)**: Up to **0.934** Time-PCC, **0.905** spatial ROC-AUC, and **18.66 mm** DLE (vs. 24.43 mm for `sLORETA`, $p < 10^{-11}$ vs. `Static-GBF`).
- **Clinical Robustness (Zero-Shot)**: Retains **98.8%** AUROC under **50% random electrode dropout** (beating `EEGNet` 0.858 vs. 0.846) and **99.3%** AUROC under **5 mm 3D electrode misregistration**.

---

## Installation

Tested on Linux with Python 3.10, PyTorch 2.0.1+cu117, MNE 1.12.1, and NVIDIA RTX 3080 (10 GB) GPUs.

```bash
conda create -n geomode python=3.10 -y
conda activate geomode
pip install -r requirements_frozen.txt
```

---

## 100% Reproducibility

### Option A — Instant Verification of All Tables & Supplementary Figures (< 15 seconds)
All exact aggregated experimental outputs (`results/summary/*.json`) are included so reviewers can immediately verify every number and regenerate tables/figures:
```bash
bash reproduce_all.sh --figs-only
```

### Option B — Full End-to-End Reproduction From Raw Public Datasets
Downloads all three open-access datasets (`PhysioNet eegmmidb`, `OpenNeuro ds004504`, `OpenNeuro ds004584`), solves canonical `fsaverage5` Laplace–Beltrami eigenmodes, runs anti-leakage unit tests, pretrains all 4 foundation models on the identical $N=69$ corpus, executes all 390 subject-disjoint 5-seed downstream runs, runs zero-shot super-resolution, 1,000 cortical source-imaging simulations, and clinical robustness stress tests, and regenerates every figure and LaTeX table:
```bash
GPU=0 bash reproduce_all.sh --full
```

---

## Repository Structure

```text
.
├── reproduce_all.sh                      # One-command full reproduction pipeline
├── requirements_frozen.txt               # Exact frozen Python environment
├── results/summary/                      # Published raw JSON summary ledgers (390 runs + 1000 source sims)
└── src/
    ├── data/prepare_datasets.py          # Automated download & leak-free preprocessing (PhysioNet, OpenNeuro)
    ├── physics/cortical_eigenmodes.py    # fsaverage5 Laplace-Beltrami solver & 4-shell Maxwell operators
    ├── models/
    │   ├── geomode_fm.py                 # Factorized Eigenmode Transformer & VM-SSL backbone
    │   └── baselines.py                  # EEGNet, REVE-Style, CBraMod-Style, LUNA-Style
    ├── train_pretrain.py                 # Controlled 35-epoch SSL pretraining (VM-SSL & sensor-space MAEs)
    ├── train_downstream.py               # 5-fold subject-stratified baseline evaluation
    ├── train_geomode_v2.py               # Decoupled S=64 cortical mode + 20-parcel orthogonal residual
    ├── train_geomode_v4.py               # GeoMode-FM v4 (32P Focal + 20P Cortical Riemannian + Spectral Res.)
    ├── train_geomode_v4_1.py             # GeoMode-FM v4 fine-band + aperiodic 1/f cortical residual (PD60)
    ├── eval_mechanistic.py               # Zero-shot dynamic super-resolution & O(S) hardware profiling
    ├── eval/
    │   ├── eval_source_imaging_tmi.py    # 600-source single-dipole cortical imaging benchmark
    │   ├── eval_dual_source_imaging_tmi.py # 400-source dual-dipole cortical imaging & fsaverage5 map export
    │   ├── eval_robustness_tmi.py        # Zero-shot dropout, noise, and 3D electrode jitter stress tests
    │   ├── aggregate_stats.py            # Automated multi-seed statistical aggregation
    │   └── compute_supp_analytics.py     # v4 3-view ablation, clinical calibration/ROC, Holm/FDR ledger
    ├── tests/sanity_check.py             # Automated anti-leakage & physics orthogonality unit tests
    └── viz/                              # Publication figure & LaTeX table generation scripts
```

---

## Citation

```bibtex
@article{yu2026geomodefm,
  title={GeoMode-FM: Physics-Guided Multi-Scale Cortical Manifold Representation Learning for Cross-Montage EEG Decoding and Source Imaging},
  author={Yu, Shengpeng and Luan, Jipeng and Li, Shuo and Gao, Wei},
  journal={IEEE Transactions on Medical Imaging},
  year={2026},
  note={Under Review}
}
```

## License

Released under the [MIT License](LICENSE).
