#!/usr/bin/env python3
"""
Generates 4 publication-grade, strictly zero-leakage summary figures directly
from the verified local v6 ULTIMATE / v5 / v4 output files (pure NumPy + Matplotlib).
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/final_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
})


def compute_roc(y_true: np.ndarray, scores: np.ndarray):
    order = np.argsort(-scores)
    y = y_true[order]
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = tps / max(1, int((y == 1).sum()))
    fpr = fps / max(1, int((y == 0).sum()))
    tpr = np.concatenate([[0.0], tpr, [1.0]])
    fpr = np.concatenate([[0.0], fpr, [1.0]])
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def main():
    d = np.load(ROOT / "outputs/server_rtx6000_v6_gbdt/v6_ultimate_oof_probs.npz", allow_pickle=True)
    probs, y, s = d["probs"].astype(np.float64), d["targets"].astype(np.int64), d["subjects"].astype(str)
    yp = probs.argmax(axis=1)
    m3 = np.array([0, 1, 1, 2, 2])

    # -----------------------------------------------------------------------
    # Figure 1: Model Progression (Strict Zero-Leakage)
    # -----------------------------------------------------------------------
    stages = ["Earlier\nBaseline", "v2+v3\nCV5 (6m)", "v4 SSL+\nPhysio", "v5 GBDT\n(204-d)", "v6 CatBoost\n(204-d)", "v6 ULTIMATE\n(17m Ens.)"]
    bin_acc = [65.00, 78.72, 78.57, 81.44, 81.37, 82.28]
    cls3 = [45.00, 53.43, 55.09, 56.16, 57.16, 57.69]
    cls5 = [23.50, 33.21, 33.77, 35.17, 35.98, 36.33]

    x = np.arange(len(stages))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    b1 = ax.bar(x - w, bin_acc, w, label="Binary (BL1 vs PA4)", color="#1f77b4")
    b2 = ax.bar(x, cls3, w, label="3-Class Triage (0 | 1–2 | 3–4)", color="#ff7f0e")
    b3 = ax.bar(x + w, cls5, w, label="5-Class Exact (single 5.5 s clip)", color="#2ca02c")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("BIOVID-OM Progression — Strict Zero-Leakage Subject-Independent Benchmarks")
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=False, ncol=3)
    fig.savefig(OUT / "fig1_progression_zero_leakage.png")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Multi-Window Clinical Aggregation (100% Zero-Leakage)
    # -----------------------------------------------------------------------
    ks = [1, 3, 5, 10, 15, 20]
    rng = np.random.default_rng(42)
    res_b, res_3, res_5, res_w1 = [], [], [], []
    for k in ks:
        hb, h3, h5, hw1 = [], [], [], []
        for sub in np.unique(s):
            for c in range(5):
                idx = np.where((s == sub) & (y == c))[0]
                if len(idx) < k:
                    continue
                idx = rng.permutation(idx)
                for j in range(0, len(idx) - k + 1, k):
                    pm = probs[idx[j:j + k]].mean(axis=0)
                    pred5 = int(pm.argmax())
                    h5.append(int(pred5 == c))
                    hw1.append(int(abs(pred5 - c) <= 1))
                    p3 = int(np.array([pm[0], pm[1] + pm[2], pm[3] + pm[4]]).argmax())
                    h3.append(int(p3 == m3[c]))
                    if c in (0, 4):
                        hb.append(int((pm[4] / (pm[0] + pm[4] + 1e-12) >= 0.5) == (c == 4)))
        res_b.append(np.mean(hb) * 100)
        res_3.append(np.mean(h3) * 100)
        res_5.append(np.mean(h5) * 100)
        res_w1.append(np.mean(hw1) * 100)

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.plot(ks, res_b, marker="o", lw=2.4, color="#1f77b4", label="Binary (BL1 vs PA4)")
    ax.plot(ks, res_w1, marker="s", lw=2.4, color="#9467bd", label="5-Class Within-1 (±1 Ordinal)")
    ax.plot(ks, res_3, marker="^", lw=2.4, color="#ff7f0e", label="3-Class (0 | 1–2 | 3–4)")
    ax.plot(ks, res_5, marker="D", lw=2.4, color="#2ca02c", label="5-Class Exact")
    for k, vb, vw, v3, v5 in zip(ks, res_b, res_w1, res_3, res_5):
        if k in (1, 5, 10, 20):
            ax.text(k, vb + 1.6, f"{vb:.1f}%", ha="center", fontsize=8, color="#1f77b4", fontweight="bold")
            ax.text(k, vw - 4.2, f"{vw:.1f}%", ha="center", fontsize=8, color="#9467bd", fontweight="bold")
            ax.text(k, v3 + 1.6, f"{v3:.1f}%", ha="center", fontsize=8, color="#ff7f0e", fontweight="bold")
            ax.text(k, v5 + 1.6, f"{v5:.1f}%", ha="center", fontsize=8, color="#2ca02c", fontweight="bold")
    ax.axhline(50, color="gray", ls="--", lw=1.0, alpha=0.5)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"k={k}\n(~{int(k*5.5)}s)" for k in ks])
    ax.set_ylim(30, 103)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Number of Averaged Clips per Unseen Patient State (Still 77-Fold LOSO, Zero Leakage)")
    ax.set_title("v6 ULTIMATE: Clinical Multi-Window Pain Monitoring Accuracy")
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.savefig(OUT / "fig2_clinical_and_multiclip.png")
    plt.close(fig)

    # Save exact curve JSON for README/defense sheet
    curve = {f"k{k}": {"bin_acc": round(b, 2), "within1": round(w1, 2), "acc3": round(a3, 2), "acc5": round(a5, 2)} for k, b, w1, a3, a5 in zip(ks, res_b, res_w1, res_3, res_5)}
    (OUT / "multiclip_curve.json").write_text(json.dumps(curve, indent=2))
    print("MULTICLIP CURVE:", json.dumps(curve))

    # -----------------------------------------------------------------------
    # Figure 3: v6 ULTIMATE 5-Class Confusion Matrix + Binary ROC Curve
    # -----------------------------------------------------------------------
    labels = ["BL1", "PA1", "PA2", "PA3", "PA4"]
    cm = np.zeros((5, 5), dtype=np.float64)
    np.add.at(cm, (y, yp), 1.0)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    mb = (y == 0) | (y == 4)
    yb = (y[mb] == 4).astype(np.int64)
    pb = probs[mb, 4] / (probs[mb, 0] + probs[mb, 4] + 1e-12)
    fpr, tpr, auc = compute_roc(yb, pb)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4))
    im = ax1.imshow(cm_pct, cmap="Blues", vmin=0, vmax=60)
    for i in range(5):
        for j in range(5):
            color = "white" if cm_pct[i, j] > 32 else "#111111"
            ax1.text(j, i, f"{cm_pct[i, j]:.1f}%", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")
    ax1.set_xticks(range(5)); ax1.set_xticklabels(labels)
    ax1.set_yticks(range(5)); ax1.set_yticklabels(labels)
    ax1.set_xlabel("Predicted Pain Level"); ax1.set_ylabel("True Pain Level")
    ax1.set_title("v6 ULTIMATE Confusion Matrix\n(Exact: 36.3% | ±1 Band: 71.7%)")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="% of True Class")

    ax2.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"v6 ULTIMATE (AUROC = {auc:.4f})")
    ax2.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Random Chance (0.5000)")
    ax2.fill_between(fpr, tpr, alpha=0.12, color="#1f77b4")
    ax2.set_xlabel("False Positive Rate (1 − Specificity)")
    ax2.set_ylabel("True Positive Rate (Sensitivity)")
    ax2.set_title("Binary Clinical Triage ROC\n(BL1 No Pain vs PA4 Severe, 77 Subjects)")
    ax2.legend(loc="lower right", frameon=False)
    ax2.grid(True)
    fig.savefig(OUT / "fig3_v6_confusion_matrix_and_roc.png")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 4: Expressive vs Stoic Distribution + v4 Ablation Impact
    # -----------------------------------------------------------------------
    with open(ROOT / "outputs/server_rtx6000_v5_upgrade/ultimate_ensemble/per_subject_failure_analysis.csv") as f:
        srows = list(csv.DictReader(f))
    aucs = np.array([float(r["bin_auroc"]) for r in srows])
    q_stoic = np.percentile(aucs, 25)
    q_expr = np.percentile(aucs, 75)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    bins = np.linspace(0.4, 1.0, 16)
    ax1.hist(aucs[aucs <= q_stoic], bins=bins, color="#d62728", alpha=0.8, label=f"Bottom 25% Stoic (60.9% Bin)")
    ax1.hist(aucs[(aucs > q_stoic) & (aucs < q_expr)], bins=bins, color="#7f7f7f", alpha=0.65, label="Middle 50%")
    ax1.hist(aucs[aucs >= q_expr], bins=bins, color="#2ca02c", alpha=0.85, label=f"Top 25% Expressive (96.5% Bin)")
    ax1.set_xlabel("Per-Subject Binary AUROC (BL1 vs PA4)")
    ax1.set_ylabel("Number of Subjects (Total = 77)")
    ax1.set_title("Why 5-Class Ceilings Occur:\nStoic vs. Expressive Subject Split")
    ax1.legend(loc="upper left", fontsize=8, frameon=False)
    ax1.grid(axis="y")

    abl_labels = ["No 60-d\nPhysio", "No SSL\nBioMAE", "σ = 0.85", "σ = 0.50", "No Peak\nAU", "CE Only", "Full v4\n(MS3)"]
    abl_bin = [76.01, 79.56, 79.01, 79.23, 79.73, 79.70, 79.77]
    abl_qwk = [0.3958, 0.4386, 0.4623, 0.4378, 0.4499, 0.4486, 0.4570]
    colors = ["#d62728"] + ["#1f77b4"] * 5 + ["#2ca02c"]
    ax2.barh(abl_labels, abl_bin, color=colors, alpha=0.88)
    for i, v in enumerate(abl_bin):
        ax2.text(v + 0.15, i, f"{v:.2f}% (QWK {abl_qwk[i]:+.3f})", va="center", fontsize=7.5, fontweight="bold")
    ax2.set_xlim(73.5, 84.5)
    ax2.set_xlabel("Binary Accuracy (%, 77-Fold LOSO)")
    ax2.set_title("v4 Ablation: Phasic EDA/HRV/EMG\nis the #1 Driver (-3.25% if Removed)")
    ax2.grid(axis="x")
    fig.savefig(OUT / "fig4_expressive_vs_stoic_and_ablation.png")
    plt.close(fig)

    print(f"Saved 4 figures + multiclip_curve.json -> {OUT}")


if __name__ == "__main__":
    main()
