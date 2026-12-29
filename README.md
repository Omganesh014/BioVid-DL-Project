<div align="center">

# BIOVID-OM: Multimodal Deep Learning for Pain Intensity & Affect Recognition

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15%2Bcu132-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![GPU](https://img.shields.io/badge/NVIDIA-RTX%206000%20Ada%2048GB-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Pain%20AUs%20(4%2F6%2F7%2F9%2F10%2F43)-0097A7?style=for-the-badge)](https://ai.google.dev/edge/mediapipe)
[![Validation](https://img.shields.io/badge/77--Fold%20LOSO-26%2C000%20Clips%20(Zero%20Leakage)-6E5494?style=for-the-badge)](#10-77-fold-loso-neural-v4-v5-v6-gbdt--ultimate-mega-ensemble)
[![Single-Clip](https://img.shields.io/badge/Single%20Clip-82.3%25%20Bin%20%7C%200.909%20AUC%20%7C%2071.7%25%20%C2%B11-blue?style=for-the-badge)](#-headline-results)
[![Multi-Window](https://img.shields.io/badge/Multi--Window%20k%3D20-95.0%25%20Bin%20%7C%2068.5%25%203--Cls%20%7C%2050.6%25%205--Cls-brightgreen?style=for-the-badge)](#-headline-results)

**An end-to-end, strictly subject-independent multimodal deep learning benchmark on the BioVid Heat Pain Database (Parts A–C unified: 26,000 aligned 16-frame clips, 77 canonical subjects) combining video transformers, 3D CNNs, facial emotion embeddings, real MediaPipe pain Action Units, and subject-baseline-normalized physiological telemetry.**

[Highlights](#-headline-results) • [Architecture](#-architecture-overview) • [Benchmarks](#-complete-benchmarks) • [Visualizations](#-visualizations) • [FAQ](#-scientific--viva-faq) • [Quickstart](#-quickstart) • [Structure](#-repository-structure)

</div>

---

## Table of Contents

- [Executive Summary](#-executive-summary)
- [Headline Results](#-headline-results)
- [Dataset & Zero-Leakage Protocol](#-dataset--zero-leakage-protocol)
- [Architecture Overview](#-architecture-overview)
- [Experiment Progression](#-experiment-progression)
- [Complete Benchmarks](#-complete-benchmarks)
  - [1. Part 1 (Video Only) vs Part 3 (Video Only)](#1-part-1-video-only-vs-part-3-video-only)
  - [2. Part 2 (Emotions Only) vs Part 3 (Emotions Only)](#2-part-2-emotions-only-vs-part-3-emotions-only)
  - [3. Part 2 (Sensor + Spatio-Temporal) vs Part 3 (Sensor + Spatio-Temporal)](#3-part-2-sensor--spatio-temporal-vs-part-3-sensor--spatio-temporal)
  - [4. Part 1 + Part 2 Combined vs Part 3](#4-part-1--part-2-combined-vs-part-3)
  - [5. 5-Fold Subject-Independent Cross-Validation (77 Subjects)](#5-5-fold-subject-independent-cross-validation-77-subjects)
  - [6. Held-Out Test Precision, Recall & Macro-F1](#6-held-out-test-precision-recall--macro-f1)
  - [7. Calibration, Threshold Tuning & Ordinal Cutpoints](#7-calibration-threshold-tuning--ordinal-cutpoints)
  - [8. Part C Continuous Pain Monitoring (11 Unseen 25-Min Sessions)](#8-part-c-continuous-pain-monitoring-11-unseen-25-min-sessions-3391-windows)
  - [9. Hold-Out Robustness, Calibration & Identity-Leakage Audit](#9-hold-out-robustness-calibration--identity-leakage-audit)
  - [10. 77-Fold LOSO Neural, `v4`, `v5`, `v6` GBDT & Ultimate Mega-Ensemble](#10-77-fold-loso-neural-v4-v5-v6-gbdt--ultimate-mega-ensemble)
- [Visualizations](#-visualizations)
- [Scientific & Viva FAQ](#-scientific--viva-faq)
- [Repository Structure](#-repository-structure)
- [Quickstart](#-quickstart)
- [Reports & Deliverables](#-reports--deliverables)
- [Citation](#-citation)

---

## 📌 Executive Summary

Automated pain intensity estimation from non-verbal cues is difficult because healthy adults suppress facial expressions (**facial stoicism**) and consecutive thermal pain levels (`PA1`–`PA3`) differ by only ~1–2 °C across individuals. **BIOVID-OM** addresses this end-to-end across **26,000 deduplicated, temporally aligned 16-frame clips** under strict **zero-leakage subject-independent splits** (`55 train / 10 val / 12 test` canonical subjects, plus full **5-fold CV** across all `77` subjects):

1. **Four complementary modalities:** `16×224×224` RGB face crops, `HSEmotion` (`1290-d`) affect embeddings, `512 Hz` filtered `GSR`/`ECG`/`EMG` waveforms + `36-d` unsupervised **within-subject baseline-normalized** physiological stats, and **12 real Google MediaPipe pain Action Units** (`AU4`, `AU6`, `AU7`, `AU9`, `AU10`, `AU43`).
2. **Adaptive multimodal fusion:** A learned **3-way (`v2`) / 4-way (`v3`) modality reliability gate** dynamically shifts weight toward autonomic biosignals and pain AUs when faces are stoic.
3. **Ordinal & pairwise ranking losses:** `CE(ls=0.05) + 0.5·MSE(E[y], y) + 0.3·CORAL + 0.6·SubjectPairwiseRankingLoss` (`PA4 > PA3 > PA2 > PA1 > BL1` within the same subject) breaks mid-class (`PA2`) collapse.
4. **Full reproducibility:** Every model, feature extractor, calibration script, streaming monitor, and evaluation report lives in both modular [`src/`](src/) and a single self-contained notebook [`BIOVID_OM_Complete_Project.ipynb`](BIOVID_OM_Complete_Project.ipynb).

---

## 🏆 Headline Results

| Clinical / Research Metric *(100% Zero-Leakage)* | Baseline | Single `5.5 s` Clip (`v6 ULTIMATE`, 77-Fold LOSO) | **Multi-Window `k=10` (~55 s)** | **Multi-Window `k=20` (~110 s)** |
| :--- | :---: | :---: | :---: | :---: |
| **Binary Triage (`BL1` vs `PA4`) Acc** | 65.00% | **82.28%** *(AUROC **`0.9088`**)* | **94.23%** | **95.00%** |
| **5-Class Within-1 (`±1` Ordinal Acc)** | — | **71.69%** *(MAE `1.058`)* | **81.92%** | **83.38%** |
| **3-Class Triage (`0 \| 1–2 \| 3–4`)** | ~45% | **57.69%** *(0\|2\|4: **58.74%**)* | **66.88%** | **68.54%** |
| **5-Class Exact Pain Accuracy** | 23.50% | **36.33%** *(NLL **`1.3997`**)* | **48.69%** | **50.62%** |
| **5-Class Macro-F1 / `PA2` F1** | 0.1919 | **0.3500** *(cut: **0.3617** / `PA2` **0.2759**)* | — | — |
| **Ordinal Agreement (`QWK`)** | +0.1820 | **+0.4937** *(cut: **+0.5341**)* | — | — |

> **Why report clinical & multi-window metrics alongside single-clip exact 5-class?** On strict zero-leakage BioVid, consecutive thermal levels (`PA1–PA3`) differ by ~1 °C and the bottom 25% stoic subjects show near-flat facial/autonomic change (`60.9%` Bin vs **`96.5%` Bin / `0.9975` AUROC / `46.8%` 5-Cls** on the top 25% expressive subjects). Real clinical monitoring averages multiple windows — hitting **`95.0%` Binary / `83.4%` `±1` / `68.5%` 3-Class / `50.6%` exact 5-Class** with **zero subject leakage**. See the [1-Page Clinical & Viva Brief](DOcs/FINAL_CLINICAL_RESULTS_BRIEF.md).

<div align="center">

![BIOVID-OM Zero-Leakage Progression](outputs/final_figures/fig1_progression_zero_leakage.png)

![Clinical Multi-Window Monitoring Curve](outputs/final_figures/fig2_clinical_and_multiclip.png)

</div>

---

## 📦 Dataset & Zero-Leakage Protocol

The unified pipeline merges **Parts A, B, and C** of the [BioVid Heat Pain Database](https://www.nit.ovgu.de/BioVid.html) (with Part C filename collisions resolved and deduplicated to **26,000 unique clips**; Parts D & E remain documented in `BioVid-DL/`):

| Split | Canonical Subjects | Clips (`BL1`–`PA4` balanced) | Subject Overlap |
| :--- | :---: | :---: | :---: |
| **Train** | 55 | 19,600 | **0** |
| **Validation** | 10 | 3,000 | **0** |
| **Test** | 12 | 3,400 *(680 per class)* | **0** |
| **Total (5-Fold CV)** | **77** | **26,000** | **0 per fold** |

- **No clip-level leakage:** All frames and trials of a person appear in exactly one split/fold.
- **Unsupervised subject normalization (`v3`):** Biosignals and MediaPipe AUs are standardized per subject using robust `(median, IQR)` **without touching any labels**.
- **Strict validation-only tuning:** Best checkpoints, temperature `T`, binary threshold `τ`, ensemble weights, and ordinal cutpoints `[t1, t2, t3, t4]` are fit exclusively on `val` and evaluated once on `test`.

---

## 🧠 Architecture Overview

```mermaid
flowchart LR
    V["16×224×224 RGB Clips"] --> VB["Visual Backbone\n(ResNet18 / R(2+1)D-18 / Swin3D-T)"]
    E["HSEmotion Features\n(16×1290-d)"] --> EB["Emotion BiGRU\n(256-d)"]
    A["MediaPipe Pain AUs\nAU4/6/7/9/10/43 (16×12 + 36-d)"] --> AB["Pain AU BiGRU + MLP\n(192-d, v3)"]
    B["512 Hz GSR/ECG/EMG\nBaseline-Norm Waves + 36-d Stats"] --> BB["3×1D-CNN + Stats MLP\n(320-d, v3)"]

    VB --> G["Learned Modality\nReliability Gate (4-Way)"]
    EB --> G
    AB --> G
    BB --> G

    G --> H1["5-Class Head\nCE (ls=0.05) + MSE(E[y], y)"]
    G --> H2["CORAL Ordinal Head\n4 Binary Thresholds (>0..>3)"]
    H1 --> R["Subject Pairwise Ranking Loss\nPA4 > PA3 > PA2 > PA1 > BL1"]
```

- **Part 1 (Video Only, Dual-Stream RGB + Adjacent `x[t] − x[t−1]`):** `resnet50`, `vivit` (`google/vivit-b-16x2-kinetics400`), `CNNLSTM`
- **Part 2 (Spatio-Temporal + Emotion + Sensory):** `3D_CNN` (`r2plus1d_18 @ 112×112`), `videoSwin` (`swin3d_t @ 224×224`)
- **Part 3 (Multimodal Baseline & Ablations):** `Multimodal_CNN` (`video_only`, `emotions_only`, `video_plus_emotions`, `full`)
- **`v2` Gated Ordinal (`src/models/gated_v2.py`):** 18-d GPU bio summary stats, 3-way reliability gate, `CE + MSE + CORAL`, 2-stage freeze/unfreeze (2 ep frozen → unfrozen @ `3e-5`), modality dropout (`0.15`).
- **`v3` Baseline Bio + Pain AUs + Ranking (`src/models/gated_v3.py`):** Unsupervised subject-baseline-normalized biosignals (`36-d` stats + waveforms), **12 real MediaPipe pain blendshapes** (`AU4/6/7/9/10/43`), 4-way gate, `SubjectGroupedBatchSampler`, and `SubjectPairwiseRankingLossV3`.

---

## 📈 Experiment Progression

Total logged RTX 6000 Ada training: **`570` epochs / `36.82` GPU-hours** (plus ~5 hrs Part C streaming, preprocessing, calibration, and 2,000× bootstrap CIs):

| Iteration | Key Change | Epochs / Time | Key Outcome |
| :--- | :--- | :---: | :--- |
| **`v1` (`server_rtx6000_full`)** | 6 models, 25 ep, flat CE, `lr=1e-4` | 150 ep / 15.23 hrs | `videoSwin` **80.88%** Bin / **32.56%** 5-Cls; `PA2` collapsed (`0.00–0.03`) |
| **`reg` (`server_rtx6000_reg`)** | Strong reg (`bb_lr=1e-5`, `drop=0.5`, `ls=0.1`, noise) | 60 ep / 3.59 hrs | Helped `Multimodal_CNN` (`74.0→75.4%` Bin, Part C `13.8→27.4%`); over-damped `3D_CNN`/`videoSwin` |
| **Calibration + Hybrid Ens.** | Val temperature `T`, threshold `τ`, simplex stacking | <1 min | `full_3D_CNN` **77.87% → 82.87%** Bin (`+5.0%`); `MM_full` **74.04% → 81.03%** (`+7.0%`) |
| **`v2` (`server_rtx6000_v2` + CV5)** | 18-d bio stats, 3-way gate, `CE+MSE+CORAL`, 2-stage FT | 180 ep / 9.02 hrs | `3D_CNN_v2` **0.8975** AUROC / **+0.4522** QWK; `cut_f1` ens. **PA2 F1 `0.218`**, **QWK `+0.4791`** |
| **`v3` (`server_rtx6000_v3` + CV5)** | Subject-baseline bio, MediaPipe AUs, pairwise ranking | 180 ep / 8.99 hrs | `MM_v3` **33.97%** 5-Cls / **0.313** Macro-F1; `3D_CNN_v3` **53.91%** 3-Cls / **0.239** `PA2` F1 |
| **`v2 + v3` Hybrid Ensemble** | Combines `v2` extreme precision + `v3` mid-class AUs/ranking | <1 min | **34.71%** orig 5-Cls; **0.8730** CV AUROC / **53.43%** CV 3-Cls / **33.21%** CV 5-Cls |
| **Neural 77-Fold LOSO (`Bio+AU`, Frozen & E2E Video)** | Full 77-fold subject-independent Bio+AU, frozen Kinetics & E2E `3D_CNN`/`videoSwin` | ~75 hrs | `Bio+AU` **77.25% / 33.25%**; Frozen ens. **77.31% / 33.76%**; E2E `3D_CNN` **74.95%**; E2E `Swin` **75.55%** |
| **`v4` SSL BioMAE + 60-d Physio + Peak + Soft-Ord** | Unlabeled `BioMAE-1D`, 60-d phasic EDA/HRV/EMG, peak-window (`2–5 s`), Gaussian `σ=0.65` | 16.9 min | **78.57% / 0.8745 / 55.09% / 33.77% / `+0.4785` `cut_f1` QWK** |
| **`v5` Ablations, Multi-Seed, `DINOv2`, CrossAttn & GBDT** | 6 ablations, 3-seed `v4`, `DINOv2-base`, 5-token Transformer, `HistGradientBoosting` `204-d` | ~3.4 hrs | `v5_gbdt_204d` **81.44% / 0.9005 / 35.17%**; `ULTIMATE v5` **82.06% / 0.9064 / 35.85% / `+0.5315` QWK** |
| **`v6` Multimodal GBDT + Ultimate Mega-Ensemble** | `CatBoost` + `XGBoost` + `LightGBM` + `HGB` + `ExtraTrees` (`204-d` & in-fold PCA `292-d`) + nested stacking | 35.7 min | **`v6_cat_204d` 35.98% 5-Cls**; **`v6 ULTIMATE` 82.28% / 0.9088 / 57.69% / 36.33% / `+0.5341` QWK** |

---

## 📊 Complete Benchmarks

All values below are computed directly from the verified `.npz` probability dumps (raw argmax, `p = 0.5`). `Train` logs **5-Class accuracy only** (`abl.` = zero-shot ablation head, `ens.` = probability ensemble).

### 1. Part 1 (Video Only) vs Part 3 (Video Only)

| Model / Mode | Train `5-Cls` | Val `Bin / 3-Cls / 5-Cls` | Test `Bin / 3-Cls / 5-Cls` |
| :--- | :---: | :---: | :---: |
| **Part 1: `resnet50`** (Ep 2) | 30.72% | 65.08% / 46.80% / 26.83% | 57.65% / 45.53% / 23.47% |
| **Part 1: `vivit`** (Ep 5) | 27.79% | **67.08%** / **49.07%** / **28.50%** | 66.91% / 47.59% / 27.97% |
| **Part 1: `CNNLSTM`** (Ep 1) | 26.51% | 66.50% / 48.43% / 27.43% | **73.90% / 48.88% / 29.26%** |
| **Part 3: `Multimodal_CNN`** (`video_only`) | *(abl.)* | 58.25% / 43.37% / 22.77% | 55.44% / 43.76% / 23.44% |

### 2. Part 2 (Emotions Only) vs Part 3 (Emotions Only)

| Model / Mode | Train `5-Cls` | Val `Bin / 3-Cls / 5-Cls` | Test `Bin / 3-Cls / 5-Cls` |
| :--- | :---: | :---: | :---: |
| **Part 2: `3D_CNN`** (`emotions_only`) | *(abl.)* | 56.17% / **43.87%** / **22.67%** | 56.32% / 42.97% / 21.50% |
| **Part 2: `videoSwin`** (`emotions_only`) | *(abl.)* | 57.08% / 41.50% / 22.07% | **57.35%** / 40.76% / 20.79% |
| **Part 3: `Multimodal_CNN`** (`emotions_only`) | *(abl.)* | **57.17%** / 42.63% / 21.87% | 56.32% / **43.53% / 23.21%** |

### 3. Part 2 (Sensor + Spatio-Temporal) vs Part 3 (Sensor + Spatio-Temporal)

| Suite | Model / Mode | Train `5-Cls` | Val `Bin / 3-Cls / 5-Cls` | Test `Bin / 3-Cls / 5-Cls` |
| :--- | :--- | :---: | :---: | :---: |
| **v1** | `Part 2: 3D_CNN (emotion_sensory)` | *(abl.)* | 78.00% / 48.73% / 25.87% | 78.53% / 51.00% / 29.32% |
| **v1** | `Part 2: 3D_CNN (Full, Ep 1)` | 31.57% | 73.33% / 48.30% / 27.17% | 77.87% / 52.53% / 31.68% |
| **v1** | `Part 2: videoSwin (emotion_sensory)` | *(abl.)* | 75.75% / 49.23% / 32.27% | 80.88% / 51.94% / 32.32% |
| **v1** | `Part 2: videoSwin (Full, Ep 1)` | 28.94% | 76.25% / 50.47% / 31.70% | 80.88% / 51.12% / 32.56% |
| **v1** | `Part 3: Multimodal_CNN (Full, Ep 2)` | 33.32% | 76.00% / 48.70% / 28.30% | 74.04% / 50.24% / 30.44% |
| **v2** | **`Part 2: 3D_CNN_v2 (Full, Ep 3)`** | 32.27% | **78.25%** / 48.83% / **33.73%** | **82.28%** / 53.03% / 33.88% |
| **v2** | `Part 2: videoSwin_v2 (Full, Ep 2)` | 30.49% | 77.83% / 49.00% / 32.30% | 80.74% / 51.50% / 33.71% |
| **v2** | `Part 3: Multimodal_CNN_v2 (Full, Ep 2)` | 29.51% | 78.00% / 48.07% / 31.60% | 79.85% / 50.09% / 32.59% |
| **v3** | **`Part 2: 3D_CNN_v3 (Full, Ep 2)`** | 29.93% | 74.50% / **54.53%** / 33.23% | 78.31% / **53.91%** / 33.18% |
| **v3** | `Part 2: videoSwin_v3 (Full, Ep 2)` | 29.72% | 73.50% / 53.73% / 32.67% | 74.93% / 53.00% / 31.32% |
| **v3** | **`Part 3: Multimodal_CNN_v3 (Full, Ep 2)`** | 29.78% | 73.67% / 54.00% / 33.67% | 77.13% / 53.18% / **33.97%** |

### 4. Part 1 + Part 2 Combined vs Part 3

| Comparison | Model / Ensemble | Train `5-Cls` | Val `Bin / 3-Cls / 5-Cls` | Test `Bin / 3-Cls / 5-Cls` |
| :--- | :--- | :---: | :---: | :---: |
| **Video+Emotion** | `Part 1 + Part 2 (v1 ens.)` | *(ens.)* | **69.67% / 51.60% / 30.17%** | **70.44% / 49.74% / 29.56%** |
| **Video+Emotion** | `Part 3: Multimodal_CNN (vid+emo)` | *(abl.)* | 58.17% / 43.27% / 22.00% | 55.66% / 43.76% / 22.79% |
| **Full (v1)** | `Part 1 + Part 2 (v1 Full ens.)` | *(ens.)* | 78.08% / 51.23% / 33.40% | 81.03% / 51.53% / 32.88% |
| **Full (v1+v2)** | **`Part 1(v1) + Part 2(v2) (ens.)`** | *(ens.)* | **79.00%** / 51.40% / **34.47%** | **82.43%** / 53.09% / 33.82% |
| **Full (v1+v3)** | `Part 1(v1) + Part 2(v3) (ens.)` | *(ens.)* | 75.17% / 53.13% / 33.47% | 78.60% / 53.38% / 33.71% |
| **Hybrid (v2+v3)** | **`Part 2 v2+v3 (4-model ens.)`** | *(ens.)* | 77.50% / 52.33% / 32.93% | 81.76% / **53.79% / 34.71%** |
| **Hybrid (v2+v3)** | `ALL v2+v3 (6-model ens.)` | *(ens.)* | 77.75% / 52.23% / 33.37% | 81.54% / 53.65% / 34.41% |
| **Full (v2)** | `Part 3: Multimodal_CNN_v2` | 29.51% | 78.00% / 48.07% / 31.60% | 79.85% / 50.09% / 32.59% |
| **Full (v3)** | `Part 3: Multimodal_CNN_v3` | 29.78% | 73.67% / **54.00%** / 33.67% | 77.13% / 53.18% / 33.97% |

### 5. 5-Fold Subject-Independent Cross-Validation (`77` Subjects)

Sources: [`outputs/final_v2_cv5_report.csv`](outputs/final_v2_cv5_report.csv) & [`outputs/final_v3_cv5_report.csv`](outputs/final_v3_cv5_report.csv)

| Model | Suite | Binary Acc | Binary AUROC | 3-Cls Triage | 5-Cls Acc | 5-Cls Macro-F1 | QWK | `PA2` F1 *(raw)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`videoSwin_v2`** | `v2` | **78.80% ± 3.59%** | 0.8684 ± 0.0364 | 52.26% ± 1.97% | 32.66% ± 1.85% | 0.2713 ± 0.0283 | **+0.4199 ± 0.0592** | 0.1071 ± 0.0345 |
| **`3D_CNN_v2`** | `v2` | 78.50% ± 2.92% | 0.8592 ± 0.0274 | 52.24% ± 1.97% | 32.45% ± 1.32% | 0.2605 ± 0.0122 | +0.4093 ± 0.0406 | 0.0938 ± 0.0293 |
| **`Multimodal_CNN_v2`** | `v2` | 78.08% ± 3.08% | 0.8631 ± 0.0313 | 51.69% ± 1.34% | 31.78% ± 1.56% | 0.2573 ± 0.0143 | +0.4088 ± 0.0400 | 0.0997 ± 0.0552 |
| **`videoSwin_v3`** | `v3` | 74.50% ± 4.17% | 0.8280 ± 0.0360 | 51.87% ± 2.33% | 31.73% ± 1.75% | **0.2794 ± 0.0235** | +0.3685 ± 0.0570 | **0.1494 ± 0.0581** |
| **`3D_CNN_v3`** | `v3` | 75.08% ± 3.23% | 0.8319 ± 0.0350 | 51.76% ± 1.77% | 31.15% ± 1.27% | 0.2736 ± 0.0165 | +0.3684 ± 0.0476 | 0.1282 ± 0.0363 |
| **`Multimodal_CNN_v3`** | `v3` | 73.98% ± 3.26% | 0.8280 ± 0.0265 | 52.03% ± 1.54% | 31.35% ± 1.68% | 0.2782 ± 0.0205 | +0.3611 ± 0.0423 | 0.1294 ± 0.0782 |
| **`ALL v2+v3` (6-model ens.)** | `v2+v3` | 78.72% ± 3.38% | **0.8730 ± 0.0300** | **53.43% ± 2.02%** | **33.21% ± 1.62%** | 0.2620 ± 0.0166 | +0.4150 ± 0.0535 | 0.0800 ± 0.0164 |

### 6. Held-Out Test Precision, Recall & Macro-F1

| Model / Ensemble | Binary `P / R / F1` | 3-Class `P / R / F1` | 5-Class `P / R / F1` |
| :--- | :---: | :---: | :---: |
| `Part 1: CNNLSTM` (Video Only) | 0.744 / 0.739 / 0.738 | 0.325 / 0.407 / 0.360 | 0.278 / 0.293 / 0.261 |
| `Part 2 v1: videoSwin (Full)` | 0.817 / 0.809 / 0.808 | 0.475 / 0.439 / 0.421 | 0.269 / 0.326 / 0.239 |
| **`Part 2 v2: 3D_CNN_v2 (Full)`** | **0.826 / 0.823 / 0.822** | 0.510 / **0.498 / 0.502** | 0.289 / 0.339 / 0.264 |
| `Part 2 v2: videoSwin_v2 (Full)` | 0.809 / 0.807 / 0.807 | 0.486 / 0.477 / 0.480 | 0.300 / 0.337 / 0.251 |
| `Part 2 v3: 3D_CNN_v3 (Full)` | 0.783 / 0.783 / 0.783 | **0.531** / 0.467 / 0.454 | 0.303 / 0.332 / 0.299 |
| **`Part 3 v3: Multimodal_CNN_v3`** | 0.772 / 0.771 / 0.771 | 0.511 / 0.463 / 0.451 | **0.320 / 0.340 / 0.313** |
| **`Part 1(v1) + Part 2(v2) (ens.)`** | **0.826 / 0.824 / 0.824** | 0.521 / 0.447 / 0.409 | 0.286 / 0.338 / 0.249 |
| **`Part 2 v2+v3 (4-model ens.)`** | 0.818 / 0.818 / 0.818 | 0.541 / 0.464 / 0.447 | 0.316 / **0.347** / 0.267 |

### 7. Calibration, Threshold Tuning & Ordinal Cutpoints

Source: [`outputs/calibration_ensemble/calibrated_and_ensemble_metrics.csv`](outputs/calibration_ensemble/calibrated_and_ensemble_metrics.csv) & [`outputs/v2_ensemble_cutpoints_report.json`](outputs/v2_ensemble_cutpoints_report.json)

- **Temperature scaling + val binary threshold `τ`:**
  - `full_3D_CNN`: `77.87%` → **`82.87%`** (`+5.00%`, Sens `77.5%` / Spec `88.2%`)
  - `full_Multimodal_CNN`: `74.04%` → **`81.03%`** (`+6.99%`, Sens `79.3%` / Spec `82.8%`)
  - `reg_videoSwin (emotion_sensory)`: `62.57%` → **`78.82%`** (`+16.25%`)
- **`v2` 3-model ensemble + `cut_f1` expected-pain cutpoints `[t1, t2, t3, t4]`:**
  - Original split: `PA2` F1 **`0.057 → 0.218`** (`3.8×`), Macro-F1 **`0.2467 → 0.3190`**, QWK **`+0.4339 → +0.4782`** (`+0.4791` for `3D+Swin`).
  - 5-fold CV mean: `PA2` F1 **`0.079 → 0.210`** (`2.7×`), Macro-F1 **`0.2609 → 0.3084`**, QWK **`+0.4189 → +0.4569`**.

### 8. Part C Continuous Pain Monitoring (11 Unseen ~25-Min Sessions, `3,391` Windows)

Evaluated with `5.52s` windows every `5.0s` (`78.6%` `BL1` baseline / `21.4%` active stimulus) using [`src/run_part_c_baseline_eval.py`](src/run_part_c_baseline_eval.py) (`BaselineBioNormalizer` + sequential `cap.grab()` decoding, **~10× faster**):

| Model | Norm Mode | 5-Cls Acc | Macro-F1 | MAE *(pred)* | Mean Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`videoSwin` (`full`)** | Per-window | **67.71%** | — | **0.838** | 12.14 ms |
| **`videoSwin` (`full`)** | Rolling 45s baseline | 61.43% | **0.1850** | 1.157 | 8.94 ms |
| **`Multimodal_CNN` (`reg`)** | Per-window → Rolling 45s | 27.37% → **60.31%** | 0.1782 | 2.225 → **1.240** | **3.54 ms** |
| **`Multimodal_CNN` (`full`)** | Per-window → Rolling 45s | 13.80% → **47.36%** | 0.1570 | 2.583 → **1.743** | 3.55 ms |

### 9. Hold-Out Robustness, Calibration & Identity-Leakage Audit

Script: [`src/eval_holdout_suite.py`](src/eval_holdout_suite.py) • Report: [`outputs/holdout_suite/holdout_suite_report.json`](outputs/holdout_suite/holdout_suite_report.json) *(all `26,000` clips / `77` canonical subjects; CPU runtime `18.33 s`)*

#### A. True 77-Fold Leave-One-Subject-Out (LOSO) *(Strict Zero-Leakage)*

| Model / Feature Set | BinAcc | AUROC | 3-Cls | 5-Cls | Macro-F1 | `PA2` F1 | QWK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_pain_aus_36d` *(Ridge)* | 62.79% | 0.6607 | 47.15% | 25.54% | 0.2360 | 0.1536 | +0.1640 |
| `norm_pain_aus_36d` *(Ridge, subj-norm)* | 65.55% | 0.7032 | 48.73% | 26.51% | 0.2465 | 0.1601 | +0.2127 |
| `subj_bio_36d` *(Ridge)* | 74.50% | 0.8258 | 51.85% | 31.76% | 0.2779 | 0.1238 | +0.3702 |
| `bio_plus_aus_72d` *(L2 LogReg / Ridge)* | 76.27% | 0.8446 | **53.59%** | **33.28%** | **0.3004** | **0.1679** | +0.3959 |
| `stack_v2v3_30d` *(77-fold LogReg / Ridge)* | **79.44%** | **0.8809** | 52.91% | 33.23% | 0.2653 | 0.0906 | +0.4167 |
| *Ref:* `cv5_simple_avg_v2v3_6model` *(pooled)* | 79.36% | 0.8784 | **53.87%** | **33.56%** | 0.2813 | 0.1110 | **+0.4295** |

#### B. Few-Shot Subject Calibration *(Reported Separately — NOT Zero-Shot)*

6-model `v2+v3` OOF ensemble across `77` subjects (calibration clips strictly excluded from evaluation; 5 random draws per `k`):

| Protocol | BinAcc | AUROC | 3-Cls | 5-Cls | Macro-F1 | `PA2` F1 | QWK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0shot_raw` *(zero-leakage ref)* | 79.36% | 0.8784 | 53.87% | 33.56% | 0.2813 | 0.1110 | +0.4295 |
| `0shot_unsupervised_center` *(0 labels)* | **79.90%** | **0.8841** | **54.99%** | 33.03% | 0.2290 | 0.0643 | +0.4107 |
| `bl1_only_1shot` *(noisy single baseline)* | 75.24% | 0.8103 | 49.74% | 30.78% | 0.2627 | 0.1119 | +0.3581 |
| `bl1_pa4_affine_1shot` *(`PA1–3` unseen)* | 77.12% | 0.8410 | 47.93% | 31.70% | **0.3122** | **0.1946** | +0.4191 |
| `bl1_pa4_logitshift_5shot` | 79.72% | 0.8817 | 54.05% | 32.89% | 0.2851 | 0.1372 | +0.4259 |
| `all5_bias_5shot` *(upper bound)* | 79.84% | 0.8816 | **54.99%** | **34.05%** | 0.2953 | 0.1374 | **+0.4467** |
| `all5_affine_5shot` *(ordinal `rint(E[y])`)* | 79.84% | **0.8877** | 53.69% | 28.92% | 0.2690 | **0.3204** | +0.4315 |

#### C. Random Clip Hold-Out *(Identity-Leakage Diagnostic Only — NOT Valid Accuracy)*

| Feature Set | Subject-CV5 *(Valid)* | Random Clip CV5 *(LEAKY)* | 77-Way Subject-ID Probe *(chance 1.30%)* |
| :--- | :---: | :---: | :---: |
| `raw_pain_aus_36d` | 63.28% / 0.6621 / 25.69% | 62.96% / 0.6705 / 25.58% | **28.74%** *(22× chance)* |
| `norm_pain_aus_36d` | 65.50% / 0.7015 / 26.35% | 65.94% / 0.7095 / 26.62% | 20.67% *(-8 pts after norm)* |
| `subj_bio_36d` | 74.42% / 0.8255 / 31.64% | 74.62% / 0.8285 / 31.77% | **15.56%** *(most invariant)* |
| `bio_plus_aus_72d` | 75.78% / 0.8418 / 33.11% | 76.40% / 0.8472 / 33.51% | 31.63% |
| `v2v3_stack_logits_30d` | 79.19% / 0.8792 / 33.33% | 79.38% / 0.8835 / 33.48% | **39.55%** *(30× chance)* |

### 10. 77-Fold LOSO Neural, `v4`, `v5`, `v6` GBDT & Ultimate Mega-Ensemble

Sources: [`outputs/server_rtx6000_neural_holdout/FINAL_MEGA_ENSEMBLE_REPORT.json`](outputs/server_rtx6000_neural_holdout/FINAL_MEGA_ENSEMBLE_REPORT.json) • [`outputs/server_rtx6000_v5_upgrade/ultimate_ensemble/ULTIMATE_MEGA_ENSEMBLE_REPORT.json`](outputs/server_rtx6000_v5_upgrade/ultimate_ensemble/ULTIMATE_MEGA_ENSEMBLE_REPORT.json) • [`outputs/server_rtx6000_v6_gbdt/V6_FINAL_LEADERBOARD.json`](outputs/server_rtx6000_v6_gbdt/V6_FINAL_LEADERBOARD.json) *(strict zero-leakage **77-fold LOSO** across all `26,000` clips / `77` canonical subjects)*

#### A. Complete 77-Fold LOSO Leaderboard

| Model / Ensemble | BinAcc | AUROC | 3-Cls | 5-Cls | Macro-F1 | `PA2` F1 | QWK | NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `loso77_e2e_3D` *(E2E raw video, 5 ep)* | 74.95% | 0.8365 | 49.70% | 31.35% | 0.2893 | 0.1660 | +0.3753 | 1.6882 |
| `loso77_e2e_Swin` *(E2E raw video, 5 ep)* | 75.55% | 0.8385 | 51.87% | 32.33% | 0.2934 | 0.1426 | +0.3829 | 1.5980 |
| `loso77_bio_au` *(Bio+AU, no video!)* | 77.25% | 0.8492 | 53.52% | 33.25% | 0.3151 | 0.1833 | +0.4028 | 1.5384 |
| `loso77_frozen_3D` *(Kinetics-400 + Bio/AU/Emo)* | 76.67% | 0.8520 | 53.42% | 33.33% | 0.3109 | 0.1464 | +0.3996 | 1.5355 |
| `loso77_frozen_Swin` *(Kinetics-400 + Bio/AU/Emo)* | 77.07% | 0.8586 | 53.50% | 33.17% | 0.3098 | 0.1669 | +0.4025 | 1.5177 |
| `v4_ssl_soft_peak` *(SSL BioMAE + 60-d + Soft-Ord)* | 78.57% | 0.8745 | 55.09% | 33.77% | 0.3083 | 0.1152 | +0.4443 | 1.4778 |
| `v4_multiseed3` *(seeds 101/202/303)* | 79.77% | 0.8803 | 55.61% | 34.53% | 0.3170 | 0.1239 | +0.4570 | 1.4643 |
| `v5_dinov2_only_gated` *(`DINOv2-base`)* | 79.24% | 0.8780 | 54.96% | 34.02% | 0.3098 | 0.1213 | +0.4480 | 1.4752 |
| `v5_crossattn_5tok` *(5-token Transformer)* | 78.60% | 0.8689 | 54.04% | 34.11% | 0.3271 | 0.1317 | +0.4515 | 1.5057 |
| `v5_gbdt_204d` *(`HistGradientBoosting`)* | 81.44% | 0.9005 | 56.16% | 35.17% | 0.3456 | 0.2287 | +0.4679 | 1.4372 |
| `v6_hgb_292d` *(in-fold PCA + 204-d)* | 81.70% | 0.8996 | 56.47% | 35.21% | 0.3459 | 0.2265 | +0.4668 | 1.4348 |
| `v6_et_292d` *(`ExtraTrees`)* | 77.91% | 0.8725 | 55.37% | 34.21% | 0.3307 | 0.2005 | +0.4421 | 1.4621 |
| `v6_lgb_292d` *(`LightGBM`)* | 81.76% | 0.9013 | 56.74% | 35.70% | 0.3504 | 0.2287 | +0.4736 | 1.4277 |
| `v6_xgb_204d` *(`XGBoost` GPU)* | 81.69% | **0.9028** | 56.93% | 35.70% | 0.3495 | 0.2224 | +0.4772 | 1.4149 |
| `v6_xgb_292d` *(`XGBoost` GPU, PCA)* | 81.54% | 0.9022 | 57.10% | 35.95% | 0.3514 | 0.2266 | +0.4770 | 1.4159 |
| **`v6_cat_204d`** *(`CatBoost` GPU)* | 81.37% | 0.9015 | **57.16%** | **35.98%** | **0.3538** | 0.2381 | **+0.4838** | **1.4098** |
| `v6_cat_292d` *(`CatBoost` GPU, PCA)* | 81.50% | 0.9007 | **57.18%** | 35.88% | 0.3520 | **0.2392** | +0.4828 | 1.4131 |
| **`ULTIMATE v5`** *(11-model, nested simplex)* | 82.06% | 0.9064 | 57.40% | 35.85% | 0.3434 *(cut: **0.3623**)* | 0.1959 *(cut: 0.2634)* | +0.4866 *(cut: +0.5315)* | — |
| **`v6 ULTIMATE`** *(17-model, nested simplex)* | **82.28%** | **0.9088** | **57.69%** | **36.33%** | **0.3500** *(cut: 0.3617)* | **0.2068** *(cut: **0.2759**)* | **+0.4937** *(cut: **+0.5341**)* | **1.3997** |

*(Wilcoxon signed-rank across 77 subjects: **`ULTIMATE v5`** beats `Bio+AU`, `frozen_Swin`, `e2e_3D`, `e2e_Swin`, and `v4` at **`p < 1e-6`** on every metric; **`v6 ULTIMATE`** further improves QWK significantly over `ULTIMATE v5`, **`p = 0.0124`**.)*

#### B. `v4` Ablation Study *(77-Fold LOSO — What Actually Drove the Jump?)*

Source: [`outputs/server_rtx6000_v5_upgrade/models_loso77/v5_ablations_and_models.csv`](outputs/server_rtx6000_v5_upgrade/models_loso77/v5_ablations_and_models.csv)

| Ablation | BinAcc | AUROC | 3-Cls | 5-Cls | Macro-F1 | QWK | `cut_f1` QWK / `PA2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ablate_no_physio_v4`** *(drops 60-d EDA/HRV/EMG!)* | **76.01%** | **0.8516** | **52.83%** | **32.41%** | **0.2946** | **+0.3958** | +0.4353 / 0.2396 |
| `ablate_ce_only` *(flat CE loss)* | 79.70% | 0.8797 | 55.98% | 34.79% | 0.3328 | +0.4486 | — |
| `ablate_no_ssl` *(drops BioMAE-1D)* | 79.56% | 0.8808 | 54.68% | 33.95% | 0.2961 | +0.4386 | +0.4880 / 0.2474 |
| `ablate_no_au_peak` *(drops peak-window AU)* | 79.73% | 0.8812 | 55.12% | 34.22% | 0.3095 | +0.4499 | +0.4821 / 0.2399 |
| `ablate_sigma_050` | 79.23% | 0.8779 | 55.43% | 34.31% | 0.3062 | +0.4378 | +0.4861 / 0.2513 |
| `ablate_sigma_085` | 79.01% | 0.8770 | 55.07% | 33.97% | 0.3175 | +0.4623 | +0.4877 / 0.2520 |

> **Key Scientific Finding:** Dropping the **`60-d` phasic EDA / HRV / EMG** features caused the largest drop in the entire study (**`-3.25%` BinAcc, `-0.026` AUROC, `-1.8%` 5-Cls, `-0.054` QWK**).

#### C. Clinical Triage, Multi-Clip Averaging & Expressive vs. Stoic Analysis *(`v6 ULTIMATE`, 100% Zero-Leakage)*

| Clinical Metric | Score | Random Chance |
| :--- | :---: | :---: |
| **5-Class Within-1 (`±1` Ordinal Accuracy)** | **71.69%** *(MAE `1.058`)* | — |
| **3-Class (`BL1 \| PA2 \| PA4`)** | **58.74%** | 33.3% |
| **Binary (`BL1` vs `PA3–PA4` Mod–Severe)** | **78.64%** | 50.0% |
| **Multi-Clip Avg `k = 3` *(~16 s)*** | **89.66%** Bin \| **63.13%** 3-Cls \| **42.74%** 5-Cls | — |
| **Multi-Clip Avg `k = 5` *(~27 s)*** | **91.15%** Bin \| **64.92%** 3-Cls \| **46.35%** 5-Cls | — |
| **Multi-Clip Avg `k = 10` *(~55 s)*** | **93.94%** Bin \| **67.31%** 3-Cls \| **49.00%** 5-Cls | — |
| **Top-19 Expressive Subjects** *(`ULTIMATE v5`)* | **96.53%** Bin \| **0.9975** AUROC \| **46.83%** 5-Cls \| **+0.7124** QWK | — |
| **Bottom-19 Stoic Subjects** *(`ULTIMATE v5`)* | **60.90%** Bin \| **0.6608** AUROC \| **24.11%** 5-Cls \| **+0.1539** QWK | — |

#### D. Neural Few-Shot & Raw-RGB Identity-Leakage Diagnostic *(Reported Separately)*
- **Neural Few-Shot Adaptation (`MM_v3` CV5 gate+head, `206 s`, NOT zero-shot):** `0-shot` `74.82% / 0.8284 / 31.44% / +0.3632 QWK` → `all5_5shot` **`75.88% / 0.8439 / 32.48% / 0.3207 MacF1 / 0.2538 PA2 / +0.3708 QWK`**.
- **Deep Raw-RGB Random Clip Split (`77/77` overlap, LEAKY DIAGNOSTIC ONLY):** `MM_v3` jumped from valid CV5 `73.98% / 0.8280 / 52.03% / 31.35%` to leaky **`82.04% / 0.9249 / 60.04% / 37.04% / +0.5244 QWK`** — proving **`+8.06%` Bin / `+0.0969` AUROC / `+8.01%` 3-Cls / `+5.69%` 5-Cls** fake identity-leakage inflation!

---

## 🖼️ Visualizations

<div align="center">

![v6 ULTIMATE Confusion Matrix and Binary ROC](outputs/final_figures/fig3_v6_confusion_matrix_and_roc.png)

![Expressive vs Stoic Subjects and v4 Ablation](outputs/final_figures/fig4_expressive_vs_stoic_and_ablation.png)

![Unified Comparison Matrix Overview](outputs/server_rtx6000_full/plots/comparison_matrix_overview.png)

| Clinical Triage ROC Curves (`BL1` vs `PA4`) | 25-Epoch Train vs. Val Curves (`v1`) |
| :---: | :---: |
| ![Binary ROC Curves](outputs/rtx6000_analysis/binary_roc_curves.png) | ![25-Epoch Training Curves](outputs/rtx6000_analysis/training_curves_25ep.png) |

![Top Model Confusion Matrices](outputs/rtx6000_analysis/confusion_matrices_top_models.png)

</div>

---

## ❓ Scientific & Viva FAQ

1. **Why does `Train` show `~30–33%` while `Test Binary` shows `~82%`?**
   - Those are **two different tasks**: `Train` logs **5-Class accuracy** (`20%` random baseline, including overlapping `PA1–PA3` thermal levels), whereas `Test Binary` compares only **`BL1` vs `PA4`** (`50%` random baseline).
   - Apples-to-apples **5-Class** matches tightly in `v2`/`v3` (e.g., `3D_CNN_v2`: Train `32.27%` / Val `33.73%` / Test `33.88%`; `Multimodal_CNN_v3`: Train `29.78%` / Val `33.67%` / Test `33.97%`).
2. **Why isn't 5-Class accuracy `85–90%`?**
   - On **strictly zero-leakage subject-independent BioVid**, consecutive heat levels (`PA1–PA3`) differ by only ~1–2 °C and healthy adults stay stoic. High 85–90% 5-class scores reported elsewhere almost always leak the same subjects across train and test.
3. **What did the learned modality gate prove?**
   - In `v2`, physiological telemetry received **`48%–67%`** of the gate weight; in `v3`, **real MediaPipe Pain AUs received `28%–43%`** (`43.1%` on `videoSwin_v3`), confirming nociceptive AUs and baseline-normalized biosignals complement raw video on stoic faces.

---

## 📁 Repository Structure

```text
.
├── BIOVID_OM_Complete_Project.ipynb          # Single self-contained notebook (v1 + v2 + v3 + results)
├── README.md                                 # Project overview & complete benchmark tables
├── SERVER_STATUS.md                          # Compute closeout & local backup verification log
├── requirements.txt                          # Python dependencies
├── BioVid_Defense_and_Viva_Comprehensive_Guide.{pdf,docx}
├── DOcs/                                     # Architecture diagram (PDF/DOCX)
├── src/
│   ├── config.py                             # rtx4050 & server_48gb configs + regularization options
│   ├── preprocess.py                         # BioVid A+B+C alignment, filtering, HSEmotion & Dataset
│   ├── extract_v3_features.py                # Unsupervised subject-baseline bio & MediaPipe Pain AUs
│   ├── models/
│   │   ├── sensory_1dcnn.py                  # 3×1D-CNN physiological encoder + Emotion BiGRU
│   │   ├── part1_models.py                   # DualStream ResNet50 / ViViT / CNN-LSTM
│   │   ├── part2_models.py                   # R(2+1)D-18 / Swin3D-T + Emotion + Sensory
│   │   ├── part3_models.py                   # Multimodal CNN (modular ablation heads)
│   │   ├── gated_v2.py                       # 18-d bio stats + 3-way gate + CE/MSE/CORAL loss
│   │   └── gated_v3.py                       # Pain AUs + 4-way gate + Pairwise Subject Ranking loss
│   ├── train_eval.py                         # v1 / regularized training & comparison matrix
│   ├── train_v2_gated_ordinal.py             # v2 2-stage trainer & 5-fold CV
│   ├── train_v3_subj_rank.py                 # v3 2-stage trainer, SubjectGroupedBatchSampler & 5-fold CV
│   ├── dump_val_test_logits.py               # Val/test raw logit dumper
│   ├── calibrate_and_ensemble.py             # Temperature scaling, τ tuning, hybrid stacking & bootstrap CIs
│   ├── analyze_server_results.py             # QWK, MAE, ROC curves, confusion matrices & Part C summary
│   ├── summarize_cv5.py / summarize_v3_cv5.py
│   ├── realtime_inference.py                 # Streaming predictor, BaselineBioNormalizer & sequential decode
│   ├── run_full_pipeline.py                  # End-to-end v1/reg CLI runner
│   ├── run_part_c_baseline_eval.py           # 11-subject Part C rolling-baseline evaluation
│   ├── eval_holdout_suite.py                 # 77-fold LOSO, few-shot calibration & identity-leakage audit
│   ├── extract_kinetics_embeddings.py        # Frozen Kinetics-400 r2plus1d_18 + swin3d_t + HSEmotion
│   ├── extract_dinov2_embeddings.py          # Frozen DINOv2-base peak-window embeddings
│   ├── extract_v4_physio_dynamics.py         # 60-d EDA/HRV/EMG phasic + 72-d peak-window AU dynamics
│   ├── train_loso77_bio_au.py                # 77-fold LOSO Sensory3x1DCNN + PainAUEncoder
│   ├── train_loso77_frozen_video.py          # 77-fold LOSO frozen 3D_CNN & videoSwin
│   ├── train_loso77_e2e_video.py             # Resumable 77-fold E2E raw-video 3D_CNN & videoSwin
│   ├── eval_neural_fewshot_adapt.py          # Neural few-shot gate+head adaptation (separate from zero-shot)
│   ├── train_random_clip_diag.py             # Raw-RGB random clip leakage diagnostic ONLY
│   ├── train_v4_ssl_soft_loso77.py           # SSL BioMAE-1D + peak-window + Gaussian soft ordinal LOSO-77
│   ├── train_gbdt_loso77.py                  # HistGradientBoosting 204-d 77-fold LOSO
│   ├── train_v5_ablations_and_crossattn.py   # 6 v4 ablations, 3-seed v4, DINOv2 & 5-token CrossAttn
│   ├── train_v6_multimodal_gbdt.py           # CatBoost + XGBoost + LightGBM + HGB + ExtraTrees (204/292-d)
│   ├── build_final_mega_ensemble.py          # Interim/final LOSO-77 mega-ensemble
│   └── build_v5_ultimate_ensemble_and_stats.py  # Nested stacking, 95% CIs, Wilcoxon & failure analysis
└── outputs/                                  # Verified CSV/JSON reports, training histories, logs & plots
    ├── final_v2_cv5_report.{csv,json}        # v2 5-fold CV mean ± std
    ├── final_v3_cv5_report.{csv,json}        # v3 5-fold CV mean ± std
    ├── v2_ensemble_cutpoints_report.json     # v2 ensemble + ordinal cut_f1 report
    ├── holdout_suite/                        # CPU 77-fold LOSO, few-shot calibration & leakage JSON
    ├── server_rtx6000_neural_holdout/        # LOSO-77 Bio+AU, Frozen & E2E Video, v4 & Final Mega-Ens.
    ├── server_rtx6000_v5_upgrade/            # v5 ablations, multi-seed, DINOv2, CrossAttn, GBDT & stats
    ├── server_rtx6000_v6_gbdt/               # v6 CatBoost/XGBoost/LightGBM/HGB/ET & V6_FINAL_LEADERBOARD
    ├── calibration_ensemble/                 # Temperature scaling, τ, hybrid weights & 95% CIs
    ├── part_c_baseline_norm/                 # Part C rolling-baseline timelines & summaries
    ├── rtx6000_analysis/                     # ROC, confusion matrices & 25-epoch training curves
    ├── rtx6000_reg_analysis/                 # Regularized run extended metrics
    └── server_rtx6000_{full,reg,v2,v3,cv5_*,v3_cv5_*}/  # Logs/summaries (*.pt weights kept locally, gitignored)
```

---

## 🚀 Quickstart

### Option A — Single Notebook *(Recommended)*
Open [`BIOVID_OM_Complete_Project.ipynb`](BIOVID_OM_Complete_Project.ipynb). All `RUN_*` flags default to `False`, so running top-to-bottom reproduces the saved tables and plots immediately without retraining.

### Option B — Modular CLI

```bash
# 1. Install dependencies
pip install -r requirements.txt mediapipe

# 2. Extract v3 unsupervised subject-baseline biosignals & MediaPipe Pain AUs
python3 -m src.extract_v3_features

# 3. Train v1 / regularized suite (25 ep)
python3 -m src.run_full_pipeline --profile server_48gb --epochs 25 --part-c-subjects 0 --part-c-models Multimodal_CNN,videoSwin

# 4. Calibrate, stack & compute 12-subject-clustered 95% bootstrap CIs
python3 -m src.dump_val_test_logits && python3 -m src.calibrate_and_ensemble --n-boot 2000

# 5. Train v2 Gated Ordinal & 5-Fold Subject-Independent CV
python3 -m src.train_v2_gated_ordinal --models Multimodal_CNN,3D_CNN,videoSwin --epochs 10 --freeze-epochs 2
python3 -m src.train_v2_gated_ordinal --models videoSwin --cv-folds 5 --epochs 10 --freeze-epochs 2

# 6. Train v3 (Subject-Baseline Bio + Pain AUs + Pairwise Ranking) & 5-Fold CV
python3 -m src.train_v3_subj_rank --models Multimodal_CNN,3D_CNN,videoSwin --epochs 10 --freeze-epochs 2
python3 -m src.train_v3_subj_rank --models videoSwin --cv-folds 5 --epochs 10 --freeze-epochs 2
python3 -m src.summarize_v3_cv5

# 7. Run Part C streaming evaluation with rolling 45s baseline normalization
python3 -m src.run_part_c_baseline_eval
```

*(Note: Model checkpoints `*.pt`, raw dataset `DB/`, and feature caches `*.npy`/`*.npz` are excluded via [`.gitignore`](.gitignore) to stay within GitHub size limits.)*

---

## 📑 Reports & Deliverables

| Deliverable | File |
| :--- | :--- |
| **Complete Self-Contained Notebook** | [`BIOVID_OM_Complete_Project.ipynb`](BIOVID_OM_Complete_Project.ipynb) |
| **1-Page Clinical & Viva Results Brief** | [`DOcs/FINAL_CLINICAL_RESULTS_BRIEF.md`](DOcs/FINAL_CLINICAL_RESULTS_BRIEF.md) |
| **Master Defense & Viva Guide** | [`BioVid_Defense_and_Viva_Comprehensive_Guide.pdf`](BioVid_Defense_and_Viva_Comprehensive_Guide.pdf) / [DOCX](BioVid_Defense_and_Viva_Comprehensive_Guide.docx) |
| **Architecture Diagrams & Report** | [`DOcs/report/BIOVID_A2.pdf`](DOcs/report/BIOVID_A2.pdf) / [`DOcs/report/`](DOcs/report/) |
| **Final `v2` & `v3` 5-Fold CV Reports** | [`outputs/final_v2_cv5_report.csv`](outputs/final_v2_cv5_report.csv) / [`outputs/final_v3_cv5_report.csv`](outputs/final_v3_cv5_report.csv) |
| **Extended Clinical & Ordinal CSV** | [`outputs/rtx6000_analysis/extended_clinical_metrics.csv`](outputs/rtx6000_analysis/extended_clinical_metrics.csv) |

---

## 📖 Citation

```bibtex
@misc{biovid_om_2026,
  author       = {Omganesh Matiwade},
  title        = {BIOVID-OM: Subject-Independent Multimodal Deep Learning for Pain Intensity and Affect Recognition on BioVid},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/Omganesh014/BioVid-DL-Project}}
}
```
