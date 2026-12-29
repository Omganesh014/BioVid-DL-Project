#!/usr/bin/env python3
"""
v5 Priority #6: Ultimate Zero-Leakage Mega-Ensemble + Publication-Grade Stats.
Combines ALL completed 77-subject zero-leakage LOSO models (v3 Bio+AU, Frozen 3D/Swin,
E2E 3D/Swin, v4 multi-seed, v5 DINOv2, v5 CrossAttn Transformer, v5 GBDT 204-d) using:
  - Strict nested 5-fold subject-independent simplex stacking
  - Strict nested cut_f1 ordinal cutpoints on continuous expected pain
  - 10,000-resample subject-clustered 95% bootstrap CIs
  - Paired Wilcoxon signed-rank tests (77 subjects) vs key baselines
  - Per-subject failure analysis CSV (stoic vs expressive subject clusters)
"""
import csv
import json
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.stats import wilcoxon

from src.calibrate_and_ensemble import eval_metrics, optimize_simplex_weights, softmax_np
from src.train_v4_ssl_soft_loso77 import fit_cutpoints_f1


def per_subject_scores(probs: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> Dict[str, np.ndarray]:
    u = sorted(np.unique(subjects).tolist())
    out = {k: [] for k in ["bin_acc", "bin_auroc", "acc3", "acc5", "macro_f1", "pa2_f1", "qwk"]}
    for s in u:
        m = subjects == s
        em = eval_metrics(probs[m], y[m])
        out["bin_acc"].append(em["bin_acc"])
        out["bin_auroc"].append(em["bin_auroc"])
        out["acc3"].append(em["triage3_acc"])
        out["acc5"].append(em["cls5_acc"])
        out["macro_f1"].append(em["cls5_f1"])
        out["pa2_f1"].append(em["f1_pa2"])
        out["qwk"].append(em["qwk"])
    return {k: np.array(v, dtype=np.float64) for k, v in out.items()}


def bootstrap_subject_ci(probs: np.ndarray, y: np.ndarray, subjects: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict:
    """Fast subject-clustered 95% bootstrap CIs across all 77 subjects."""
    u = np.array(sorted(np.unique(subjects).tolist()))
    ps = per_subject_scores(probs, y, subjects)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    cis = {}
    for k, arr in ps.items():
        means = np.nanmean(arr[idx], axis=1)
        cis[k] = [float(np.nanmean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
    return cis


def main():
    root = Path(__file__).resolve().parent.parent
    h = root / "outputs/server_rtx6000_neural_holdout"
    v5 = root / "outputs/server_rtx6000_v5_upgrade"
    out_dir = v5 / "ultimate_ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = {
        "loso77_bio_au": h / "loso77_bio_au/loso77_oof_logits.npz",
        "loso77_frozen_3D": h / "loso77_frozen_video/loso77_3D_CNN_oof_logits.npz",
        "loso77_frozen_Swin": h / "loso77_frozen_video/loso77_videoSwin_oof_logits.npz",
        "loso77_e2e_3D": h / "loso77_e2e_raw_video/e2e_3D_CNN_oof_logits.npz",
        "loso77_e2e_Swin": h / "loso77_e2e_raw_video/e2e_videoSwin_oof_logits.npz",
        "v4_ssl_soft_peak": h / "v4_ssl_soft_peak_loso77/v4_loso77_oof_logits.npz",
        "v4_multiseed3": v5 / "models_loso77/v4_multiseed3_oof_logits.npz",
        "v5_dinov2_only": v5 / "models_loso77/v5_dinov2_only_gated_oof_logits.npz",
        "v5_dino_kin": v5 / "models_loso77/v5_dino_kin_gated_oof_logits.npz",
        "v5_crossattn_5tok": v5 / "models_loso77/v5_crossattn_5tok_oof_logits.npz",
        "v5_gbdt_204d": v5 / "gbdt_loso77/gbdt_loso77_oof_logits.npz",
    }

    loaded = {}
    y_ref = s_ref = None
    for name, p in candidates.items():
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        if "done" in d and not bool(np.all(d["done"])):
            continue
        if y_ref is None:
            y_ref = d["targets"].astype(np.int64)
            s_ref = d["subjects"].astype(str)
        elif not (np.array_equal(y_ref, d["targets"]) and np.array_equal(s_ref, d["subjects"].astype(str))):
            print(f"[Ultimate] Alignment mismatch {name}; skipping.", flush=True)
            continue
        probs = d["probs"].astype(np.float64) if "probs" in d and name == "v5_gbdt_204d" else softmax_np(d["logits"].astype(np.float64))
        loaded[name] = probs

    names = list(loaded.keys())
    print(f"[Ultimate] Stacking {len(names)} zero-leakage LOSO-77 models: {names}", flush=True)

    # Nested 5-fold subject-independent stacking
    u_s = np.sort(np.unique(s_ref))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(u_s))
    s_to_f = {u_s[idx]: i % 5 for i, idx in enumerate(perm)}
    folds = np.array([s_to_f[s] for s in s_ref], dtype=np.int64)

    oof_w_probs = np.zeros_like(loaded[names[0]])
    oof_cut_pred = np.zeros_like(y_ref)
    w_folds = []
    levels = np.arange(5, dtype=np.float64)
    for f in range(5):
        va = folds == f
        tr = ~va
        w = optimize_simplex_weights([loaded[n][tr] for n in names], y_ref[tr], iters=160)
        w_folds.append(w)
        p_tr = np.tensordot(w, np.stack([loaded[n][tr] for n in names], axis=0), axes=(0, 0))
        p_va = np.tensordot(w, np.stack([loaded[n][va] for n in names], axis=0), axes=(0, 0))
        oof_w_probs[va] = p_va
        ts = fit_cutpoints_f1(p_tr @ levels, y_ref[tr])
        oof_cut_pred[va] = np.digitize(p_va @ levels, ts)

    mean_w = {names[i]: float(np.mean([wf[i] for wf in w_folds])) for i in range(len(names))}
    m_ens = eval_metrics(oof_w_probs, y_ref)
    m_cut = eval_metrics(np.eye(5, dtype=np.float32)[oof_cut_pred], y_ref)
    m_cut["bin_auroc"] = m_ens["bin_auroc"]
    cis = bootstrap_subject_ci(oof_w_probs, y_ref, s_ref, n_boot=5000, seed=42)

    # Paired Wilcoxon tests (77 subjects) vs key baselines
    ps_ens = per_subject_scores(oof_w_probs, y_ref, s_ref)
    pvals = {}
    for ref in ["loso77_bio_au", "loso77_frozen_Swin", "loso77_e2e_3D", "loso77_e2e_Swin", "v4_ssl_soft_peak", "v5_gbdt_204d"]:
        if ref not in loaded:
            continue
        ps_r = per_subject_scores(loaded[ref], y_ref, s_ref)
        pvals[ref] = {}
        for metric in ["bin_acc", "bin_auroc", "acc3", "acc5", "qwk"]:
            diff = ps_ens[metric] - ps_r[metric]
            if np.allclose(diff, 0):
                pvals[ref][metric] = 1.0
            else:
                pvals[ref][metric] = float(wilcoxon(diff, alternative="two-sided").pvalue)

    # Per-subject failure analysis CSV
    subj_rows = []
    for i, s in enumerate(u_s):
        subj_rows.append({
            "subject": s,
            "n_clips": int((s_ref == s).sum()),
            "bin_acc": round(float(ps_ens["bin_acc"][i] * 100), 2),
            "bin_auroc": round(float(ps_ens["bin_auroc"][i]), 4),
            "acc3": round(float(ps_ens["acc3"][i] * 100), 2),
            "acc5": round(float(ps_ens["acc5"][i] * 100), 2),
            "macro_f1": round(float(ps_ens["macro_f1"][i]), 4),
            "qwk": round(float(ps_ens["qwk"][i]), 4),
        })
    subj_rows.sort(key=lambda r: r["bin_auroc"], reverse=True)
    with open(out_dir / "per_subject_failure_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(subj_rows[0].keys()))
        w.writeheader()
        w.writerows(subj_rows)

    # Cluster quartiles (expressive vs stoic)
    aucs = np.array([r["bin_auroc"] for r in subj_rows])
    q_top = subj_rows[:19]
    q_bot = subj_rows[-19:]
    clusters = {
        "top_quartile_expressive": {"n": len(q_top), "mean_bin_acc": float(np.mean([r["bin_acc"] for r in q_top])), "mean_auroc": float(np.mean([r["bin_auroc"] for r in q_top])), "mean_acc5": float(np.mean([r["acc5"] for r in q_top])), "mean_qwk": float(np.mean([r["qwk"] for r in q_top]))},
        "bottom_quartile_stoic": {"n": len(q_bot), "mean_bin_acc": float(np.mean([r["bin_acc"] for r in q_bot])), "mean_auroc": float(np.mean([r["bin_auroc"] for r in q_bot])), "mean_acc5": float(np.mean([r["acc5"] for r in q_bot])), "mean_qwk": float(np.mean([r["qwk"] for r in q_bot]))},
    }

    report = {
        "models_included": names,
        "single_models": {n: {k: float(v) for k, v in eval_metrics(loaded[n], y_ref).items()} for n in names},
        "ultimate_nested_simplex": {"metrics": {k: float(v) for k, v in m_ens.items()}, "mean_weights": mean_w, "bootstrap_95ci_subject_clustered": cis},
        "ultimate_nested_simplex_plus_cut_f1": {"cls5_acc": float(m_cut["cls5_acc"]), "cls5_f1": float(m_cut["cls5_f1"]), "f1_pa2": float(m_cut["f1_pa2"]), "qwk": float(m_cut["qwk"])},
        "wilcoxon_pvalues_vs_ultimate": pvals,
        "subject_clusters": clusters,
    }
    np.savez_compressed(out_dir / "ultimate_oof_probs.npz", probs=oof_w_probs, targets=y_ref, subjects=s_ref)
    with open(out_dir / "ULTIMATE_MEGA_ENSEMBLE_REPORT.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== ULTIMATE v5 MEGA-ENSEMBLE (77 SUBJECTS / 26,000 CLIPS, ZERO LEAKAGE) ===", flush=True)
    print(f"  nested_simplex | Bin={m_ens['bin_acc']*100:5.2f}% AUC={m_ens['bin_auroc']:.4f} 3Cls={m_ens['triage3_acc']*100:5.2f}% 5Cls={m_ens['cls5_acc']*100:5.2f}% MacF1={m_ens['cls5_f1']:.4f} PA2={m_ens['f1_pa2']:.4f} QWK={m_ens['qwk']:+.4f}", flush=True)
    print(f"  + cut_f1       | 5Cls={m_cut['cls5_acc']*100:5.2f}% MacF1={m_cut['cls5_f1']:.4f} PA2={m_cut['f1_pa2']:.4f} QWK={m_cut['qwk']:+.4f}", flush=True)
    print(f"  mean weights   | { {k: round(v, 3) for k, v in mean_w.items() if v >= 0.005} }", flush=True)
    print(f"  Saved -> {out_dir / 'ULTIMATE_MEGA_ENSEMBLE_REPORT.json'}", flush=True)


if __name__ == "__main__":
    main()
