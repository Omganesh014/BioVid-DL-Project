"""Validation-set temperature scaling, binary threshold tuning, hybrid stacking & subject-clustered bootstrap CIs."""
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.analyze_server_results import compute_qwk, compute_roc_curve_np


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(1e-4, float(temp))
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)


def nll_np(probs: np.ndarray, targets: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def fit_temperature(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    grid_coarse = np.linspace(0.25, 4.0, 76)
    best_t = min(grid_coarse, key=lambda t: nll_np(softmax_np(val_logits, t), val_targets))
    grid_fine = np.linspace(max(0.15, best_t - 0.15), best_t + 0.15, 61)
    best_t = min(grid_fine, key=lambda t: nll_np(softmax_np(val_logits, t), val_targets))
    return float(best_t)


def binary_probs(probs: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mask = (targets == 0) | (targets == 4)
    yb = (targets[mask] == 4).astype(np.int64)
    pb = probs[mask, 4] / np.clip(probs[mask, 0] + probs[mask, 4], 1e-8, None)
    return yb, pb


def fit_binary_threshold(val_probs: np.ndarray, val_targets: np.ndarray) -> float:
    """Fits optimal BL1-vs-PA4 threshold strictly on validation set (maximizes balanced accuracy)."""
    yb, pb = binary_probs(val_probs, val_targets)
    taus = np.linspace(0.05, 0.95, 181)
    best_tau, best_bal = 0.5, -1.0
    for tau in taus:
        yp = (pb >= tau).astype(np.int64)
        sens = float(((yp == 1) & (yb == 1)).sum() / max(1, (yb == 1).sum()))
        spec = float(((yp == 0) & (yb == 0)).sum() / max(1, (yb == 0).sum()))
        bal = 0.5 * (sens + spec)
        if bal > best_bal or (abs(bal - best_bal) < 1e-9 and abs(tau - 0.5) < abs(best_tau - 0.5)):
            best_bal = bal
            best_tau = float(tau)
    return best_tau


def eval_metrics(probs: np.ndarray, targets: np.ndarray, tau: float = 0.5) -> Dict[str, float]:
    yp5 = probs.argmax(axis=1)
    acc5 = float((yp5 == targets).mean())
    qwk = compute_qwk(targets, yp5, num_classes=5)
    f1s = []
    for c in range(5):
        tp = int(((yp5 == c) & (targets == c)).sum())
        fp = int(((yp5 == c) & (targets != c)).sum())
        fn = int(((yp5 != c) & (targets == c)).sum())
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    f1_5 = float(np.mean(f1s))

    map3 = np.array([0, 1, 1, 2, 2], dtype=np.int64)
    y3 = map3[targets]
    p3 = np.stack([probs[:, 0], probs[:, 1] + probs[:, 2], probs[:, 3] + probs[:, 4]], axis=1)
    acc3 = float((p3.argmax(axis=1) == y3).mean())

    yb, pb = binary_probs(probs, targets)
    ypb = (pb >= tau).astype(np.int64)
    sens = float(((ypb == 1) & (yb == 1)).sum() / max(1, (yb == 1).sum()))
    spec = float(((ypb == 0) & (yb == 0)).sum() / max(1, (yb == 0).sum()))
    bin_acc = float((ypb == yb).mean())
    tp = int(((ypb == 1) & (yb == 1)).sum())
    fp = int(((ypb == 1) & (yb == 0)).sum())
    fn = int(((ypb == 0) & (yb == 1)).sum())
    bin_f1 = float(2 * tp / max(1, 2 * tp + fp + fn))
    _, _, bin_auc = compute_roc_curve_np(yb, pb)

    return {
        "nll": nll_np(probs, targets),
        "bin_acc": bin_acc,
        "bin_sens": sens,
        "bin_spec": spec,
        "bin_f1": bin_f1,
        "bin_auroc": bin_auc,
        "triage3_acc": acc3,
        "cls5_acc": acc5,
        "cls5_f1": f1_5,
        "qwk": qwk,
        "f1_pa2": float(f1s[2]),
    }


def optimize_simplex_weights(val_prob_list: List[np.ndarray], val_targets: np.ndarray, iters: int = 120) -> np.ndarray:
    """Coordinate descent over probability simplex minimizing validation NLL (pure NumPy, deterministic)."""
    m = len(val_prob_list)
    w = np.ones(m, dtype=np.float64) / m
    stacked = np.stack(val_prob_list, axis=0)  # (M, N, 5)
    cur_p = np.tensordot(w, stacked, axes=(0, 0))
    cur_loss = nll_np(cur_p, val_targets)

    for step_sz in [0.15, 0.08, 0.04, 0.02, 0.01]:
        for _ in range(iters // 5):
            improved = False
            for i in range(m):
                for j in range(m):
                    if i == j or w[j] < step_sz:
                        continue
                    wn = w.copy()
                    wn[i] += step_sz
                    wn[j] -= step_sz
                    pn = np.tensordot(wn, stacked, axes=(0, 0))
                    ln = nll_np(pn, val_targets)
                    if ln < cur_loss - 1e-7:
                        w, cur_loss = wn, ln
                        improved = True
            if not improved:
                break
    return w / w.sum()


def subject_cluster_bootstrap_ci(
    probs: np.ndarray,
    targets: np.ndarray,
    subjects: np.ndarray,
    tau: float = 0.5,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Computes 95% CIs by resampling unique test subjects with replacement."""
    rng = np.random.default_rng(seed)
    uniq_subjs = np.unique(subjects)
    idx_by_subj = {s: np.where(subjects == s)[0] for s in uniq_subjs}
    k = len(uniq_subjs)

    stats = {"bin_acc": [], "bin_auroc": [], "cls5_acc": [], "qwk": []}
    for _ in range(n_boot):
        chosen = rng.choice(uniq_subjs, size=k, replace=True)
        idxs = np.concatenate([idx_by_subj[s] for s in chosen])
        pb_s, tg_s = probs[idxs], targets[idxs]
        yp5 = pb_s.argmax(axis=1)
        stats["cls5_acc"].append(float((yp5 == tg_s).mean()))
        stats["qwk"].append(compute_qwk(tg_s, yp5, num_classes=5))
        yb, pb = binary_probs(pb_s, tg_s)
        if len(np.unique(yb)) == 2:
            ypb = (pb >= tau).astype(np.int64)
            stats["bin_acc"].append(float((ypb == yb).mean()))
            _, _, auc = compute_roc_curve_np(yb, pb)
            stats["bin_auroc"].append(auc)

    return {
        key: (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))
        for key, vals in stats.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", type=Path, default=Path("outputs/calibration_dump"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/calibration_ensemble"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load all dumped *_val_logits.npz / *_test_logits.npz pairs
    models: Dict[str, Dict] = {}
    for vp in sorted(args.dump_dir.glob("*_val_logits.npz")):
        key = vp.name.replace("_val_logits.npz", "")
        tp = args.dump_dir / f"{key}_test_logits.npz"
        if not tp.exists():
            continue
        vd = np.load(vp, allow_pickle=True)
        td = np.load(tp, allow_pickle=True)
        T = fit_temperature(vd["logits"], vd["targets"])
        v_cal = softmax_np(vd["logits"], T)
        t_cal = softmax_np(td["logits"], T)
        tau = fit_binary_threshold(v_cal, vd["targets"])
        tau_raw = fit_binary_threshold(vd["probs"], vd["targets"])
        models[key] = {
            "val_logits": vd["logits"], "val_probs": vd["probs"], "val_cal": v_cal, "val_targets": vd["targets"],
            "test_logits": td["logits"], "test_probs": td["probs"], "test_cal": t_cal, "test_targets": td["targets"],
            "test_subjects": td["subjects"], "T": T, "tau": tau, "tau_raw": tau_raw,
        }

    # 1. Per-model raw vs calibrated table
    rows = []
    for key, d in models.items():
        m_raw = eval_metrics(d["test_probs"], d["test_targets"], tau=0.5)
        m_cal = eval_metrics(d["test_cal"], d["test_targets"], tau=d["tau"])
        ci = subject_cluster_bootstrap_ci(d["test_cal"], d["test_targets"], d["test_subjects"], tau=d["tau"], n_boot=args.n_boot)
        rows.append({
            "Model": key,
            "Val_T": round(d["T"], 3),
            "Val_Tau": round(d["tau"], 3),
            "Raw_Bin_Acc": round(m_raw["bin_acc"], 4),
            "Cal_Bin_Acc": round(m_cal["bin_acc"], 4),
            "Delta_Bin_Acc": round(m_cal["bin_acc"] - m_raw["bin_acc"], 4),
            "Raw_Sens": round(m_raw["bin_sens"], 4),
            "Raw_Spec": round(m_raw["bin_spec"], 4),
            "Cal_Sens": round(m_cal["bin_sens"], 4),
            "Cal_Spec": round(m_cal["bin_spec"], 4),
            "Bin_AUROC": round(m_cal["bin_auroc"], 4),
            "Bin_AUROC_CI95": f"[{ci['bin_auroc'][0]:.3f}, {ci['bin_auroc'][1]:.3f}]",
            "Bin_Acc_CI95": f"[{ci['bin_acc'][0]:.3f}, {ci['bin_acc'][1]:.3f}]",
            "Cls5_Acc": round(m_cal["cls5_acc"], 4),
            "Cls5_Acc_CI95": f"[{ci['cls5_acc'][0]:.3f}, {ci['cls5_acc'][1]:.3f}]",
            "QWK": round(m_cal["qwk"], 4),
            "QWK_CI95": f"[{ci['qwk'][0]:.3f}, {ci['qwk'][1]:.3f}]",
            "Test_NLL_Raw": round(m_raw["nll"], 4),
            "Test_NLL_Cal": round(m_cal["nll"], 4),
        })

    # 2. Hybrid val-weighted ensemble (full 6 + reg Multimodal_CNN + reg videoSwin emotion_sensory)
    ens_candidates = [
        "full_resnet50_full",
        "full_vivit_full",
        "full_CNNLSTM_full",
        "full_3D_CNN_full",
        "full_videoSwin_full",
        "full_Multimodal_CNN_full",
        "reg_Multimodal_CNN_full",
        "reg_videoSwin_emotion_sensory",
    ]
    present = [k for k in ens_candidates if k in models]
    ref_vt = models[present[0]]["val_targets"]
    ref_tt = models[present[0]]["test_targets"]
    ref_ts = models[present[0]]["test_subjects"]

    # Baseline fixed Part1+Part2 ensemble
    if all(k in models for k in ["full_resnet50_full", "full_vivit_full", "full_CNNLSTM_full", "full_3D_CNN_full", "full_videoSwin_full"]):
        p1_v = np.mean([models[k]["val_probs"] for k in ["full_resnet50_full", "full_vivit_full", "full_CNNLSTM_full"]], axis=0)
        p1_t = np.mean([models[k]["test_probs"] for k in ["full_resnet50_full", "full_vivit_full", "full_CNNLSTM_full"]], axis=0)
        base_ens_v = 0.5 * p1_v + 0.25 * models["full_3D_CNN_full"]["val_probs"] + 0.25 * models["full_videoSwin_full"]["val_probs"]
        base_ens_t = 0.5 * p1_t + 0.25 * models["full_3D_CNN_full"]["test_probs"] + 0.25 * models["full_videoSwin_full"]["test_probs"]
        base_tau = fit_binary_threshold(base_ens_v, ref_vt)
        bm_raw = eval_metrics(base_ens_t, ref_tt, tau=0.5)
        bm_cal = eval_metrics(base_ens_t, ref_tt, tau=base_tau)
        bci = subject_cluster_bootstrap_ci(base_ens_t, ref_tt, ref_ts, tau=base_tau, n_boot=args.n_boot)
        rows.append({
            "Model": "ENSEMBLE_fixed_Part1+Part2",
            "Val_T": 1.0,
            "Val_Tau": round(base_tau, 3),
            "Raw_Bin_Acc": round(bm_raw["bin_acc"], 4),
            "Cal_Bin_Acc": round(bm_cal["bin_acc"], 4),
            "Delta_Bin_Acc": round(bm_cal["bin_acc"] - bm_raw["bin_acc"], 4),
            "Raw_Sens": round(bm_raw["bin_sens"], 4),
            "Raw_Spec": round(bm_raw["bin_spec"], 4),
            "Cal_Sens": round(bm_cal["bin_sens"], 4),
            "Cal_Spec": round(bm_cal["bin_spec"], 4),
            "Bin_AUROC": round(bm_cal["bin_auroc"], 4),
            "Bin_AUROC_CI95": f"[{bci['bin_auroc'][0]:.3f}, {bci['bin_auroc'][1]:.3f}]",
            "Bin_Acc_CI95": f"[{bci['bin_acc'][0]:.3f}, {bci['bin_acc'][1]:.3f}]",
            "Cls5_Acc": round(bm_cal["cls5_acc"], 4),
            "Cls5_Acc_CI95": f"[{bci['cls5_acc'][0]:.3f}, {bci['cls5_acc'][1]:.3f}]",
            "QWK": round(bm_cal["qwk"], 4),
            "QWK_CI95": f"[{bci['qwk'][0]:.3f}, {bci['qwk'][1]:.3f}]",
            "Test_NLL_Raw": round(bm_raw["nll"], 4),
            "Test_NLL_Cal": round(bm_cal["nll"], 4),
        })

    # Val-weighted hybrid ensemble over calibrated probs
    v_list = [models[k]["val_cal"] for k in present]
    t_list = [models[k]["test_cal"] for k in present]
    w = optimize_simplex_weights(v_list, ref_vt)
    ens_v = np.tensordot(w, np.stack(v_list, axis=0), axes=(0, 0))
    ens_t = np.tensordot(w, np.stack(t_list, axis=0), axes=(0, 0))
    ens_tau = fit_binary_threshold(ens_v, ref_vt)
    em_raw = eval_metrics(ens_t, ref_tt, tau=0.5)
    em_cal = eval_metrics(ens_t, ref_tt, tau=ens_tau)
    eci = subject_cluster_bootstrap_ci(ens_t, ref_tt, ref_ts, tau=ens_tau, n_boot=args.n_boot)
    rows.append({
        "Model": "ENSEMBLE_hybrid_val_weighted_full+reg",
        "Val_T": 1.0,
        "Val_Tau": round(ens_tau, 3),
        "Raw_Bin_Acc": round(em_raw["bin_acc"], 4),
        "Cal_Bin_Acc": round(em_cal["bin_acc"], 4),
        "Delta_Bin_Acc": round(em_cal["bin_acc"] - em_raw["bin_acc"], 4),
        "Raw_Sens": round(em_raw["bin_sens"], 4),
        "Raw_Spec": round(em_raw["bin_spec"], 4),
        "Cal_Sens": round(em_cal["bin_sens"], 4),
        "Cal_Spec": round(em_cal["bin_spec"], 4),
        "Bin_AUROC": round(em_cal["bin_auroc"], 4),
        "Bin_AUROC_CI95": f"[{eci['bin_auroc'][0]:.3f}, {eci['bin_auroc'][1]:.3f}]",
        "Bin_Acc_CI95": f"[{eci['bin_acc'][0]:.3f}, {eci['bin_acc'][1]:.3f}]",
        "Cls5_Acc": round(em_cal["cls5_acc"], 4),
        "Cls5_Acc_CI95": f"[{eci['cls5_acc'][0]:.3f}, {eci['cls5_acc'][1]:.3f}]",
        "QWK": round(em_cal["qwk"], 4),
        "QWK_CI95": f"[{eci['qwk'][0]:.3f}, {eci['qwk'][1]:.3f}]",
        "Test_NLL_Raw": round(em_raw["nll"], 4),
        "Test_NLL_Cal": round(em_cal["nll"], 4),
    })

    out_csv = args.out_dir / "calibrated_and_ensemble_metrics.csv"
    with open(out_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    weights_json = {k: round(float(wk), 4) for k, wk in zip(present, w)}
    with open(args.out_dir / "hybrid_ensemble_weights.json", "w") as f:
        json.dump({"weights": weights_json, "val_tau": round(ens_tau, 4), "n_boot": args.n_boot}, f, indent=2)

    print(f"Saved {out_csv} ({len(rows)} rows)")
    print("Hybrid ensemble weights:", json.dumps(weights_json, indent=2))
    for r in rows:
        if any(tag in r["Model"] for tag in ["ENSEMBLE", "full_videoSwin_full", "full_3D_CNN_full", "full_Multimodal_CNN_full", "reg_Multimodal_CNN_full", "reg_videoSwin_emotion_sensory", "full_CNNLSTM_full"]):
            print(
                f"{r['Model']:38s} | T={r['Val_T']:4.2f} tau={r['Val_Tau']:4.2f} | "
                f"Bin {r['Raw_Bin_Acc']*100:5.2f}% -> {r['Cal_Bin_Acc']*100:5.2f}% ({r['Delta_Bin_Acc']*100:+5.2f}%) "
                f"CI={r['Bin_Acc_CI95']} | AUC={r['Bin_AUROC']:.4f} | 5Cls={r['Cls5_Acc']*100:5.2f}% | QWK={r['QWK']:+.4f}"
            )


if __name__ == "__main__":
    main()
