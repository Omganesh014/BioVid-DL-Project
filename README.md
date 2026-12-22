<div align="center">

# BIOVID-OM: Multimodal Deep Learning for Pain Intensity & Affect Recognition

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15%2Bcu132-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![GPU](https://img.shields.io/badge/NVIDIA-RTX%206000%20Ada%2048GB-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Pain%20AUs%20(4%2F6%2F7%2F9%2F10%2F43)-0097A7?style=for-the-badge)](https://ai.google.dev/edge/mediapipe)
[![Validation](https://img.shields.io/badge/5--Fold%20CV-77%20Subjects%20(Zero%20Leakage)-6E5494?style=for-the-badge)](#5-5-fold-subject-independent-cross-validation-77-subjects)
[![Compute](https://img.shields.io/badge/Logged%20Training-570%20Epochs%20%7C%2036.8%20hrs-orange?style=for-the-badge)](#experiment-progression)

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

| Clinical / Research Metric | Earlier `BioVid-DL/` Baseline | Best Single-Split Result (`3,400` clips, `12` unseen subj.) | Best 5-Fold CV (`77` subjects, `mean ± std`) |
| :--- | :---: | :---: | :---: |
| **Binary Triage (`BL1` vs `PA4`) Acc** | 65.00% | **82.87%** *(`full_3D_CNN` cal)* / **82.43%** *(`P1+P2 v2`)* | **78.80% ± 3.59%** *(`videoSwin_v2`)* |
| **Binary AUROC (`BL1` vs `PA4`)** | 0.7040 | **0.8975** `[0.816, 0.960]` *(`3D_CNN_v2`)* | **0.8730 ± 0.0300** *(`ALL v2+v3` 6-model)* |
| **3-Class Triage Acc** | ~45% | **53.91%** *(`3D_CNN_v3`)* / **53.79%** *(`P2 v2+v3`)* | **53.43% ± 2.02%** *(`ALL v2+v3` 6-model)* |
| **5-Class Pain Accuracy** | 23.50% | **34.71%** *(`P2 v2+v3`)* / **33.97%** *(`Multimodal_CNN_v3`)* | **33.21% ± 1.62%** *(`ALL v2+v3` 6-model)* |
| **5-Class Macro-F1** | 0.1919 | **0.3190** *(`v2 ens. + cut_f1`)* / **0.3130** *(`MM_v3` raw)* | **0.2794 ± 0.0235** *(`videoSwin_v3` raw)* |
| **Ordinal Agreement (`QWK`)** | +0.1820 | **+0.4791** *(`v2 3D+Swin + cut_f1`)* / **+0.4522** *(`3D_CNN_v2`)* | **+0.4199 ± 0.0592** *(`videoSwin_v2`)* |
| **Mid-Class `PA2` F1** | — | **0.2389** *(`3D_CNN_v3` raw)* / **0.2230** *(`MM_v3` raw)* | **0.1494 ± 0.0581** *(`videoSwin_v3` raw)* |
| **Part C Streaming (11 × ~25 min)** | — | **61.43%** *(`videoSwin`, 8.94 ms)* / **60.31%** *(`MM_reg`, 3.54 ms)* | — |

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

---

## 🖼️ Visualizations

<div align="center">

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
│   └── eval_holdout_suite.py                 # 77-fold LOSO, few-shot calibration & identity-leakage audit
└── outputs/                                  # Verified CSV/JSON reports, training histories, logs & plots
    ├── final_v2_cv5_report.{csv,json}        # v2 5-fold CV mean ± std
    ├── final_v3_cv5_report.{csv,json}        # v3 5-fold CV mean ± std
    ├── v2_ensemble_cutpoints_report.json     # v2 ensemble + ordinal cut_f1 report
    ├── holdout_suite/                        # 77-fold LOSO, few-shot calibration & leakage diagnostic JSON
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
| **Master Defense & Viva Guide** | [`BioVid_Defense_and_Viva_Comprehensive_Guide.pdf`](BioVid_Defense_and_Viva_Comprehensive_Guide.pdf) / [DOCX](BioVid_Defense_and_Viva_Comprehensive_Guide.docx) |
| **Architecture Diagrams** | [`DOcs/BIOVID_A2.pdf`](DOcs/BIOVID_A2.pdf) / [`DOcs/BIOVID_Architecture_Diagram.docx`](DOcs/BIOVID_Architecture_Diagram.docx) |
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
