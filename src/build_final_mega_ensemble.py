#!/usr/bin/env python3
"""
Priority #5: Final Zero-Leakage Mega-Ensemble + Nested Expected-Pain Ordinal Cutpoints (cut_f1).
Automatically combines EVERY completed zero-leakage OOF array (aligned by (subject, clip order)
or strictly by manifest row index):
  - LOSO-77 Bio+AU (Sensory3x1DCNN + PainAUEncoder)
  - LOSO-77 Frozen 3D_CNN
  - LOSO-77 Frozen videoSwin
  - v4 SSL-Bio + Peak-Window + Gaussian Soft Ordinal + Ranking
  - LOSO-77 End-to-End 3D_CNN (if completed)
  - LOSO-77 End-to-End videoSwin (if completed)
Runs STRICT nested 5-fold subject-independent optimization of ensemble weights & cut_f1 cutpoints.
"""
import json
from pathlib import Path
from typing import Dict

import numpy as np

from src.calibrate_and_ensemble import eval_metrics, optimize_simplex_weights, softmax_np
from src.train_v4_ssl_soft_loso77 import fit_cutpoints_f1


def main():
    root = Path(__file__).resolve().parent.parent
    base = root / "outputs/server_rtx6000_neural_holdout"
    candidates = {
        "loso77_bio_au": base / "loso77_bio_au/loso77_oof_logits.npz",
        "loso77_frozen_3D": base / "loso77_frozen_video/loso77_3D_CNN_oof_logits.npz",
        "loso77_frozen_Swin": base / "loso77_frozen_video/loso77_videoSwin_oof_logits.npz",
        "v4_ssl_soft_peak": base / "v4_ssl_soft_peak_loso77/v4_loso77_oof_logits.npz",
        "loso77_e2e_3D": base / "loso77_e2e_raw_video/e2e_3D_CNN_oof_logits.npz",
        "loso77_e2e_Swin": base / "loso77_e2e_raw_video/e2e_videoSwin_oof_logits.npz",
    }

    loaded: Dict[str, Dict] = {}
    y_ref = s_ref = None
    for name, p in candidates.items():
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        if "done" in d and not bool(np.all(d["done"])):
            print(f"[MegaEns] Skipping incomplete {name} ({int(d['done'].sum())}/{len(d['done'])})", flush=True)
            continue
        if y_ref is None:
            y_ref = d["targets"].astype(np.int64)
            s_ref = d["subjects"].astype(str)
        elif not (np.array_equal(y_ref, d["targets"]) and np.array_equal(s_ref, d["subjects"].astype(str))):
            print(f"[MegaEns] Alignment mismatch for {name}; skipping.", flush=True)
            continue
        loaded[name] = {"logits": d["logits"].astype(np.float64), "probs": softmax_np(d["logits"].astype(np.float64))}

    if len(loaded) < 2:
        print(f"[MegaEns] Need >=2 completed OOF files; found {list(loaded.keys())}.", flush=True)
        return

    names = list(loaded.keys())
    print(f"[MegaEns] Combining {len(names)} STRICT zero-leakage LOSO-77 models: {names}", flush=True)
    report: Dict = {"models_included": names, "single_models": {}, "ensembles": {}}

    for n in names:
        m = eval_metrics(loaded[n]["probs"], y_ref)
        report["single_models"][n] = {k: float(v) for k, v in m.items()}
        print(
            f"  {n:<20} | Bin={m['bin_acc']*100:5.2f}% AUC={m['bin_auroc']:.4f} "
            f"3Cls={m['triage3_acc']*100:5.2f}% 5Cls={m['cls5_acc']*100:5.2f}% "
            f"MacF1={m['cls5_f1']:.4f} PA2={m['f1_pa2']:.4f} QWK={m['qwk']:+.4f}",
            flush=True,
        )

    # 1. Equal-average probability ensemble
    p_eq = np.mean([loaded[n]["probs"] for n in names], axis=0)
    m_eq = eval_metrics(p_eq, y_ref)
    report["ensembles"]["equal_avg"] = {k: float(v) for k, v in m_eq.items()}

    # 2. Strict nested 5-fold subject-independent simplex-weighted ensemble + cut_f1
    u_s = np.sort(np.unique(s_ref))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(u_s))
    s_to_f = {u_s[idx]: i % 5 for i, idx in enumerate(perm)}
    folds = np.array([s_to_f[s] for s in s_ref], dtype=np.int64)

    oof_w_probs = np.zeros_like(p_eq)
    oof_cut_pred = np.zeros_like(y_ref)
    weights_folds = []
    levels = np.arange(5, dtype=np.float64)

    for f in range(5):
        va = folds == f
        tr = ~va
        w = optimize_simplex_weights([loaded[n]["probs"][tr] for n in names], y_ref[tr], iters=120)
        weights_folds.append([float(x) for x in w])
        p_tr = np.tensordot(w, np.stack([loaded[n]["probs"][tr] for n in names], axis=0), axes=(0, 0))
        p_va = np.tensordot(w, np.stack([loaded[n]["probs"][va] for n in names], axis=0), axes=(0, 0))
        oof_w_probs[va] = p_va
        ts = fit_cutpoints_f1(p_tr @ levels, y_ref[tr])
        oof_cut_pred[va] = np.digitize(p_va @ levels, ts)

    m_w = eval_metrics(oof_w_probs, y_ref)
    m_cut = eval_metrics(np.eye(5, dtype=np.float32)[oof_cut_pred], y_ref)
    m_cut["bin_auroc"] = m_w["bin_auroc"]
    mean_w = {names[i]: float(np.mean([wf[i] for wf in weights_folds])) for i in range(len(names))}

    report["ensembles"]["nested_simplex_weighted"] = {
        "metrics": {k: float(v) for k, v in m_w.items()},
        "mean_weights": mean_w,
    }
    report["ensembles"]["nested_simplex_plus_cut_f1"] = {
        "cls5_acc": float(m_cut["cls5_acc"]),
        "cls5_f1": float(m_cut["cls5_f1"]),
        "f1_pa2": float(m_cut["f1_pa2"]),
        "qwk": float(m_cut["qwk"]),
    }

    out_path = base / "FINAL_MEGA_ENSEMBLE_REPORT.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== FINAL MEGA-ENSEMBLE RESULTS (77 SUBJECTS / 26,000 CLIPS) ===", flush=True)
    print(f"  equal_avg      | Bin={m_eq['bin_acc']*100:5.2f}% AUC={m_eq['bin_auroc']:.4f} 3Cls={m_eq['triage3_acc']*100:5.2f}% 5Cls={m_eq['cls5_acc']*100:5.2f}% MacF1={m_eq['cls5_f1']:.4f} PA2={m_eq['f1_pa2']:.4f} QWK={m_eq['qwk']:+.4f}", flush=True)
    print(f"  nested_simplex | Bin={m_w['bin_acc']*100:5.2f}% AUC={m_w['bin_auroc']:.4f} 3Cls={m_w['triage3_acc']*100:5.2f}% 5Cls={m_w['cls5_acc']*100:5.2f}% MacF1={m_w['cls5_f1']:.4f} PA2={m_w['f1_pa2']:.4f} QWK={m_w['qwk']:+.4f}", flush=True)
    print(f"  + cut_f1       | 5Cls={m_cut['cls5_acc']*100:5.2f}% MacF1={m_cut['cls5_f1']:.4f} PA2={m_cut['f1_pa2']:.4f} QWK={m_cut['qwk']:+.4f}", flush=True)
    print(f"  mean weights   | { {k: round(v, 3) for k, v in mean_w.items()} }", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
