#!/usr/bin/env python3
"""
v5 Priority #2: Non-Linear Gradient Boosted Trees (77-Fold LOSO) on structured
204-d EDA/HRV/EMG + MediaPipe AU dynamics features.
Uses sklearn HistGradientBoosting (Classifier + Regressor blend; LightGBM-identical
histogram GBDT with zero extra dependencies!) — adds strong orthogonal diversity
to neural v4/v5 models in the final mega-ensemble.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from src.calibrate_and_ensemble import eval_metrics, softmax_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="outputs/server_rtx6000_v5_upgrade/gbdt_loso77")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "BioVid-DL/shared/cache"
    v3_dir = cache_dir / "v3_features"
    v4_dir = cache_dir / "v4_features"
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    subjects = manifest["canonical_subject"].astype(str).to_numpy()
    targets = manifest["class_id"].astype(np.int64).to_numpy()
    u_subjs = sorted(np.unique(subjects).tolist())

    X = np.concatenate([
        np.nan_to_num(np.load(v4_dir / "v4_physio_feats.npy").astype(np.float32)),
        np.nan_to_num(np.load(v3_dir / "subj_bio_feats.npy").astype(np.float32)),
        np.nan_to_num(np.load(v4_dir / "v4_au_dyn_feats.npy").astype(np.float32)),
        np.nan_to_num(np.load(v3_dir / "pain_aus_stats.npy").astype(np.float32)),
    ], axis=1)
    print(f"[GBDT LOSO-77] X={X.shape} across {len(u_subjs)} subjects (HistGradientBoosting Cls + Reg)", flush=True)

    oof_probs = np.zeros((len(targets), 5), dtype=np.float32)
    oof_reg = np.zeros(len(targets), dtype=np.float32)
    fold_rows = []
    t_all = time.time()

    for fi, test_s in enumerate(u_subjs):
        ft0 = time.time()
        te = subjects == test_s
        tr = ~te
        clf = HistGradientBoostingClassifier(
            max_iter=220, learning_rate=0.05, max_depth=6,
            l2_regularization=2.0, min_samples_leaf=40,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
            random_state=args.seed + fi,
        )
        reg = HistGradientBoostingRegressor(
            max_iter=220, learning_rate=0.05, max_depth=6,
            l2_regularization=2.0, min_samples_leaf=40,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
            random_state=args.seed + fi,
        )
        clf.fit(X[tr], targets[tr])
        reg.fit(X[tr], targets[tr].astype(np.float32))
        pr = clf.predict_proba(X[te]).astype(np.float32)
        rg = reg.predict(X[te]).astype(np.float32)
        oof_probs[te] = pr
        oof_reg[te] = rg

        m = eval_metrics(pr, targets[te])
        row = {
            "fold": fi, "subject": test_s, "n_clips": int(te.sum()),
            "bin_acc": float(m["bin_acc"]), "bin_auroc": float(m["bin_auroc"]),
            "acc3": float(m["triage3_acc"]), "acc5": float(m["cls5_acc"]),
            "macro_f1": float(m["cls5_f1"]), "pa2_f1": float(m["f1_pa2"]),
            "qwk": float(m["qwk"]), "elapsed_sec": round(time.time() - ft0, 2),
        }
        fold_rows.append(row)
        if (fi + 1) % 10 == 0 or fi == 0 or fi + 1 == len(u_subjs):
            print(
                f"[GBDT {fi+1:2d}/77] {test_s:<11} | Bin={row['bin_acc']*100:5.1f}% AUC={row['bin_auroc']:.3f} "
                f"3Cls={row['acc3']*100:5.1f}% 5Cls={row['acc5']*100:5.1f}% QWK={row['qwk']:+.3f} | {row['elapsed_sec']:.1f}s",
                flush=True,
            )

    pooled = eval_metrics(oof_probs, targets)
    oof_logits = np.log(np.clip(oof_probs, 1e-6, 1.0)).astype(np.float32)
    keys = ["bin_acc", "bin_auroc", "acc3", "acc5", "macro_f1", "pa2_f1", "qwk"]
    summary = {
        "experiment": "v5_gbdt_hist_loso77_204d",
        "total_sec": round(time.time() - t_all, 2),
        "pooled_oof": {k: float(v) for k, v in pooled.items()},
        "subject_mean_std": {k: [float(np.nanmean([r[k] for r in fold_rows])), float(np.nanstd([r[k] for r in fold_rows]))] for k in keys},
    }
    np.savez_compressed(
        out_dir / "gbdt_loso77_oof_logits.npz",
        logits=oof_logits, probs=oof_probs, cont_score=oof_reg,
        targets=targets, subjects=subjects, done=np.ones(len(targets), dtype=bool),
    )
    with open(out_dir / "gbdt_loso77_folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)
    with open(out_dir / "gbdt_loso77_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[DONE GBDT LOSO-77] {summary['total_sec']/60:.1f}m | "
        f"Bin={pooled['bin_acc']*100:.2f}% AUC={pooled['bin_auroc']:.4f} "
        f"3Cls={pooled['triage3_acc']*100:.2f}% 5Cls={pooled['cls5_acc']*100:.2f}% "
        f"MacF1={pooled['cls5_f1']:.4f} PA2={pooled['f1_pa2']:.4f} QWK={pooled['qwk']:+.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
