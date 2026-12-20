"""Extended clinical, ordinal (QWK/MAE), per-class, and Part C analysis for synced server runs."""
import argparse
import collections
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAIN_CLASSES = ["BL1", "PA1", "PA2", "PA3", "PA4"]


def compute_roc_curve_np(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Computes ROC (FPR, TPR) and exact trapezoidal AUROC in pure NumPy."""
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]

    # Collapse ties at identical score thresholds for exact ROC curve
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    n_pos = max(1, int(y_true.sum()))
    n_neg = max(1, int((1 - y_true).sum()))
    fpr = fps / float(n_neg)
    tpr = tps / float(n_pos)
    auroc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    return fpr, tpr, auroc


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
    """Computes Quadratic Weighted Kappa (QWK) across ordinal pain levels 0..4."""
    conf = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(conf, (y_true, y_pred), 1.0)
    hist_true = conf.sum(axis=1)
    hist_pred = conf.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / max(1.0, float(len(y_true)))

    idx = np.arange(num_classes, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / float((num_classes - 1) ** 2)
    denom = float((weights * expected).sum())
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - (weights * conf).sum() / denom)


def compute_extended_metrics(probs: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """Computes 5-class ordinal, per-class F1, and binary triage clinical metrics."""
    y_pred = probs.argmax(axis=1)
    acc5 = float((y_pred == targets).mean())
    qwk = compute_qwk(targets, y_pred, num_classes=5)
    mae_arg = float(np.abs(y_pred - targets).mean())
    expected_pain = probs @ np.arange(5, dtype=np.float64)
    mae_exp = float(np.abs(expected_pain - targets).mean())

    per_class_f1 = {}
    for c_idx, c_name in enumerate(PAIN_CLASSES):
        tp = int(((y_pred == c_idx) & (targets == c_idx)).sum())
        fp = int(((y_pred == c_idx) & (targets != c_idx)).sum())
        fn = int(((y_pred != c_idx) & (targets == c_idx)).sum())
        denom = 2 * tp + fp + fn
        per_class_f1[c_name] = float(2 * tp / denom) if denom > 0 else 0.0
    macro_f1_5 = float(np.mean(list(per_class_f1.values())))

    # Binary clinical triage: BL1 (0) vs PA4 (4)
    mask_bin = (targets == 0) | (targets == 4)
    yb = (targets[mask_bin] == 4).astype(np.int64)
    pb = probs[mask_bin, 4] / np.clip(probs[mask_bin, 0] + probs[mask_bin, 4], 1e-8, None)
    yp = (pb >= 0.5).astype(np.int64)

    tp_b = int(((yp == 1) & (yb == 1)).sum())
    tn_b = int(((yp == 0) & (yb == 0)).sum())
    fp_b = int(((yp == 1) & (yb == 0)).sum())
    fn_b = int(((yp == 0) & (yb == 1)).sum())
    bin_acc = float((yp == yb).mean())
    bin_sens = float(tp_b / max(1, tp_b + fn_b))  # PA4 Recall
    bin_spec = float(tn_b / max(1, tn_b + fp_b))  # BL1 Recall
    bin_prec = float(tp_b / max(1, tp_b + fp_b))
    bin_f1 = float(2 * tp_b / max(1, 2 * tp_b + fp_b + fn_b))
    _, _, bin_auroc = compute_roc_curve_np(yb, pb)

    return {
        "Bin_Acc": round(bin_acc, 4),
        "Bin_Sens_PA4": round(bin_sens, 4),
        "Bin_Spec_BL1": round(bin_spec, 4),
        "Bin_Prec_PA4": round(bin_prec, 4),
        "Bin_F1": round(bin_f1, 4),
        "Bin_AUROC": round(bin_auroc, 4),
        "Cls5_Acc": round(acc5, 4),
        "Cls5_MacroF1": round(macro_f1_5, 4),
        "QWK": round(qwk, 4),
        "MAE_Argmax": round(mae_arg, 4),
        "MAE_Expected": round(mae_exp, 4),
        **{f"F1_{k}": round(v, 4) for k, v in per_class_f1.items()},
    }


def load_npz(logs_dir: Path, name: str, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    d = np.load(logs_dir / f"{name}_{mode}_test_outputs.npz")
    return d["probs"], d["targets"]


def analyze_run(run_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = run_dir / "logs"

    # Load available models & modes
    items: List[Tuple[str, np.ndarray, np.ndarray]] = []
    loaded: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = collections.defaultdict(dict)
    for model_name, modes in [
        ("resnet50", ["full"]),
        ("vivit", ["full"]),
        ("CNNLSTM", ["full"]),
        ("3D_CNN", ["full", "emotions_only", "emotion_sensory"]),
        ("videoSwin", ["full", "emotions_only", "emotion_sensory"]),
        ("Multimodal_CNN", ["full", "video_only", "emotions_only", "video_plus_emotions"]),
    ]:
        for mode in modes:
            p = logs_dir / f"{model_name}_{mode}_test_outputs.npz"
            if p.exists():
                probs, targets = load_npz(logs_dir, model_name, mode)
                loaded[model_name][mode] = (probs, targets)
                items.append((f"{model_name} ({mode})", probs, targets))

    # Add Part 1 + Part 2 ensembles if all components exist
    p1_keys = [m for m in ["resnet50", "vivit", "CNNLSTM"] if m in loaded]
    p2_keys = [m for m in ["3D_CNN", "videoSwin"] if m in loaded]
    if p1_keys and p2_keys:
        ref_t = loaded[p2_keys[0]]["full"][1]
        p1_avg = np.mean([loaded[m]["full"][0] for m in p1_keys], axis=0)
        p2_emo = np.mean([loaded[m]["emotions_only"][0] for m in p2_keys], axis=0)
        p2_full = np.mean([loaded[m]["full"][0] for m in p2_keys], axis=0)
        items.append(("Part1+Part2 Combined (Video+Emotion)", 0.5 * p1_avg + 0.5 * p2_emo, ref_t))
        items.append(("Part1+Part2 Combined (Full)", 0.5 * p1_avg + 0.5 * p2_full, ref_t))

    # 1. Save extended clinical & ordinal metrics CSV
    ext_rows = []
    for label, probs, targets in items:
        m = compute_extended_metrics(probs, targets)
        ext_rows.append({"Model_Mode": label, **m})

    ext_csv = out_dir / "extended_clinical_metrics.csv"
    fieldnames = list(ext_rows[0].keys())
    with open(ext_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ext_rows)
    print(f"Saved {ext_csv} ({len(ext_rows)} rows)")

    # 2. Plot Binary (BL1 vs PA4) ROC Curves
    roc_candidates = [
        ("Part 1+2 Combined (Full)", "Part1+Part2 Combined (Full)"),
        ("Part 3: Multimodal_CNN (Full)", "Multimodal_CNN (full)"),
        ("Part 2: 3D_CNN (Full)", "3D_CNN (full)"),
        ("Part 2: videoSwin (Full)", "videoSwin (full)"),
        ("Part 1: CNNLSTM", "CNNLSTM (full)"),
        ("Part 1: vivit (25-ep)", "vivit (full)"),
        ("Part 1: resnet50", "resnet50 (full)"),
    ]
    item_map = {lbl: (pr, tg) for lbl, pr, tg in items}
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=200)
    for disp, key in roc_candidates:
        if key not in item_map:
            continue
        pr, tg = item_map[key]
        mask = (tg == 0) | (tg == 4)
        yb = (tg[mask] == 4).astype(np.int64)
        pb = pr[mask, 4] / np.clip(pr[mask, 0] + pr[mask, 4], 1e-8, None)
        fpr, tpr, auc_v = compute_roc_curve_np(yb, pb)
        ax.plot(fpr, tpr, lw=2.0, label=f"{disp} (AUROC = {auc_v:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.2, label="Random (0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (PA4 Sensitivity)")
    ax.set_title("Clinical Triage ROC Curves (BL1 No Pain vs PA4 Severe Pain)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "binary_roc_curves.png")
    plt.close(fig)

    # 3. Plot Confusion Matrices for top 4 models
    cm_candidates = [
        ("Part 1+2 Combined (Full)", "Part1+Part2 Combined (Full)"),
        ("Part 2: videoSwin (Full)", "videoSwin (full)"),
        ("Part 2: 3D_CNN (Full)", "3D_CNN (full)"),
        ("Part 3: Multimodal_CNN (Full)", "Multimodal_CNN (full)"),
    ]
    active_cm = [(d, item_map[k]) for d, k in cm_candidates if k in item_map]
    if active_cm:
        fig, axes = plt.subplots(1, len(active_cm), figsize=(4.5 * len(active_cm), 4.2), dpi=200)
        if len(active_cm) == 1:
            axes = [axes]
        for ax, (title, (pr, tg)) in zip(axes, active_cm):
            yp = pr.argmax(axis=1)
            cm = np.zeros((5, 5), dtype=np.float64)
            np.add.at(cm, (tg, yp), 1.0)
            cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=0.6)
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(PAIN_CLASSES, fontsize=8)
            ax.set_yticklabels(PAIN_CLASSES, fontsize=8)
            ax.set_xlabel("Predicted")
            if ax is axes[0]:
                ax.set_ylabel("True Class")
            acc5 = float((yp == tg).mean())
            qwk_v = compute_qwk(tg, yp)
            ax.set_title(f"{title}\nAcc={acc5*100:.2f}% | QWK={qwk_v:+.3f}", fontsize=9, fontweight="bold")
            for i in range(5):
                for j in range(5):
                    val = cm_norm[i, j]
                    ax.text(j, i, f"{val*100:.0f}%", ha="center", va="center",
                            color="white" if val > 0.32 else "black", fontsize=7.5)
        plt.tight_layout()
        fig.savefig(out_dir / "confusion_matrices_top_models.png")
        plt.close(fig)

    # 4. Plot 25-epoch training & validation trajectories
    hist_models = ["resnet50", "vivit", "CNNLSTM", "3D_CNN", "videoSwin", "Multimodal_CNN"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
    for m in hist_models:
        hp = logs_dir / f"{m}_history.csv"
        if not hp.exists():
            continue
        rows = list(csv.DictReader(open(hp)))
        ep = [int(r["epoch"]) for r in rows]
        tr_acc = [float(r["train_acc"]) * 100.0 for r in rows]
        va_acc = [float(r["val_cls5_acc"]) * 100.0 for r in rows]
        va_loss = [float(r["val_loss"]) for r in rows]
        axes[0].plot(ep, tr_acc, lw=1.8, label=f"{m} Train")
        axes[0].plot(ep, va_acc, "--", lw=1.6, label=f"{m} Val")
        axes[1].plot(ep, va_loss, lw=1.8, label=m)

    axes[0].axhline(20.0, color="gray", ls=":", lw=1.0, label="Chance (20%)")
    axes[0].set_title("5-Class Train vs Validation Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(True, alpha=0.3)

    axes[1].axhline(-math.log(0.2), color="gray", ls=":", lw=1.0, label="Uniform NLL (1.6094)")
    axes[1].set_title("Validation Cross-Entropy Loss Across Epochs", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Loss")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "training_curves_25ep.png")
    plt.close(fig)

    # 5. Part C per-subject summary CSV
    pc_rows = []
    for pc_model in ["videoSwin", "Multimodal_CNN"]:
        pc_csv = run_dir / f"part_c_continuous_timeline_{pc_model}.csv"
        if not pc_csv.exists():
            continue
        rows = list(csv.DictReader(open(pc_csv)))
        by_subj = collections.defaultdict(list)
        for r in rows:
            by_subj[r["subject"]].append(r)
        for s in sorted(by_subj):
            sr = by_subj[s]
            gt = np.array([int(x["gt_pain_level"]) for x in sr])
            pr = np.array([int(x["pred_pain_level"]) for x in sr])
            ex = np.array([float(x["expected_pain_level"]) for x in sr])
            lat = np.array([float(x["latency_ms"]) for x in sr])
            pc_rows.append({
                "model": pc_model,
                "subject": s,
                "windows": len(sr),
                "acc_5cls": round(float((gt == pr).mean()), 4),
                "mae_expected": round(float(np.abs(gt - ex).mean()), 4),
                "mae_pred": round(float(np.abs(gt - pr).mean()), 4),
                "mean_latency_ms": round(float(lat.mean()), 2),
            })
    if pc_rows:
        pc_out = out_dir / "part_c_subject_summary.csv"
        with open(pc_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pc_rows[0].keys()))
            w.writeheader()
            w.writerows(pc_rows)
        print(f"Saved {pc_out} ({len(pc_rows)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/server_rtx6000_full"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/rtx6000_analysis"))
    args = parser.parse_args()
    analyze_run(args.run_dir, args.out_dir)
