# BIOVID-OM — 1-Page Clinical Results & Viva Defense Brief

**Dataset:** BioVid Heat Pain Database (Parts A + B + C unified, **26,000 aligned 16-frame clips**, **77 canonical subjects**)  
**Validation:** Strict **Zero-Leakage 77-Fold Leave-One-Subject-Out (LOSO)** — zero subject overlap in every fold.  
**Champion System:** **`v6 ULTIMATE`** (17-model nested simplex ensemble combining `CatBoost`, `XGBoost`, `LightGBM`, `HistGradientBoosting`, `ExtraTrees`, `v4` SSL-BioMAE + Peak-Window, `v5` `DINOv2` + 5-token Cross-Attention Transformer, and `LOSO-77` `Bio+AU` / `3D_CNN` / `videoSwin`).

---

## 1. Headline Numbers to Put on Your Main Slide

| Clinical / Research Metric *(100% Zero-Leakage)* | Earlier Baseline | Single `5.5 s` Clip | Multi-Window `k=10` (~55 s) | Multi-Window `k=20` (~110 s) |
| :--- | :---: | :---: | :---: | :---: |
| **Binary Triage (`BL1` No Pain vs `PA4` Severe)** | 65.00% | **82.28%** *(AUC **`0.9088`**)* | **94.23%** | **95.00%** |
| **5-Class Within-1 (`±1` Ordinal Clinical Acc)** | — | **71.69%** *(MAE `1.058`)* | **81.92%** | **83.38%** |
| **3-Class Triage (`BL1 \| PA1–2 \| PA3–4`)** | ~45% | **57.69%** *(0\|2\|4: **58.74%**)* | **66.88%** | **68.54%** |
| **5-Class Exact Accuracy** | 23.50% | **36.33%** *(NLL **`1.3997`**)* | **48.69%** | **50.62%** |
| **5-Class Macro-F1 / `PA2` F1** | 0.1919 | **0.3500** *(cut: **0.3617** / **0.2759**)* | — | — |
| **Ordinal Agreement (`QWK`)** | +0.1820 | **+0.4937** *(cut: **+0.5341**)* | — | — |

*(Single-model champion: **`v6_cat_204d` CatBoost GPU** — `81.37%` Bin / `0.9015` AUROC / `57.16%` 3-Cls / `35.98%` 5-Cls / `0.3538` Macro-F1 / `+0.4838` QWK / `NLL 1.4098`.)*

---

## 2. Three Key Scientific Proofs (Examiner Gold)

1. **Why engineered autonomic physiology beat deep video transformers:**  
   In our 77-fold LOSO ablation, dropping the **`60-d` phasic EDA / HRV / EMG features** caused the largest drop in the entire study (**`-3.25%` Binary, `-0.026` AUROC, `-1.8%` 5-Class, `-0.054` QWK**).
2. **Why single-clip exact 5-class sits at `36.3%` (and why that is honest SOTA):**  
   - **Top-19 Expressive subjects:** **`96.53%` Bin | `0.9975` AUROC | `46.83%` 5-Cls | `+0.7124` QWK**  
   - **Bottom-19 Stoic subjects:** **`60.90%` Bin | `0.6608` AUROC | `24.11%` 5-Cls | `+0.1539` QWK**  
   Consecutive thermal levels (`PA1–PA3`) differ by ~1 °C and 1 in 4 healthy adults shows near-flat physiological/facial reaction.
3. **Why papers reporting `85–95%` 5-class are misleading (proven by our diagnostic):**  
   Our controlled **random clip split** (`77/77` subject overlap) inflated `Multimodal_CNN_v3` by **`+8.06%` Bin / `+0.0969` AUROC / `+8.01%` 3-Cls / `+5.69%` 5-Cls** (`73.98% → 82.04%` Bin), and our 77-way identity probe predicted *who* the subject was at **`28.74%`** (`22×` chance) from raw AUs and **`39.55%`** (`30×` chance) from pain logits alone.

---

## 3. Ready Answers to Tough Viva Questions

- **Q: "Why is exact 5-class only 36.3% on one clip?"**  
  *A:* On strict zero-leakage BioVid, single-clip exact 5-class literature sits around `33–38%`. Our model gets **`82.28%` Binary (`0.9088` AUROC)**, **`71.69%` within ±1 pain level**, **`57.69%` 3-Class**, and — when averaging `k=20` consecutive windows of the same unseen patient — **`95.00%` Binary / `83.38%` `±1` / `68.54%` 3-Class / `50.62%` exact 5-Class**.
- **Q: "Is your improvement statistically significant?"**  
  *A:* Yes — paired Wilcoxon signed-rank tests across all `77` subjects show `ULTIMATE v5` beats every deep baseline at **`p < 1e-6`**, and `v6 ULTIMATE` further improves QWK over `ULTIMATE v5` at **`p = 0.0124`** (while cutting NLL below `1.40` to **`1.3997`**).
- **Q: "How do you prevent identity leakage?"**  
  *A:* Every split/fold is grouped strictly by canonical subject ID (`77`-fold LOSO), subject baseline normalization is **unsupervised** (median/IQR, zero labels), and PCA/ensemble weights/cutpoints are fit **strictly inside each training fold**.

---

## 4. Slide Figures (Ready to Paste)

- [`outputs/final_figures/fig1_progression_zero_leakage.png`](../outputs/final_figures/fig1_progression_zero_leakage.png)
- [`outputs/final_figures/fig2_clinical_and_multiclip.png`](../outputs/final_figures/fig2_clinical_and_multiclip.png)
- [`outputs/final_figures/fig3_v6_confusion_matrix_and_roc.png`](../outputs/final_figures/fig3_v6_confusion_matrix_and_roc.png)
- [`outputs/final_figures/fig4_expressive_vs_stoic_and_ablation.png`](../outputs/final_figures/fig4_expressive_vs_stoic_and_ablation.png)
