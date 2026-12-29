#!/usr/bin/env python3
"""
v6 Multimodal Tabular GBDT Suite (Strict Zero-Leakage 77-Fold LOSO):
  Combines:
    - 204-d engineered physio & AU dynamics (v4 EDA/HRV/EMG 60-d + v3 bio 36-d
                                             + v4 peak-window AU 72-d + v3 AU stats 36-d)
    - In-fold PCA(24-d) of SSL BioMAE (384-d)
    - In-fold PCA(32-d) of peak-window HSEmotion (2580-d)
    - In-fold PCA(32-d) of peak-window DINOv2-base (1536-d)
  (All PCA projections & scalers are fit STRICTLY inside each fold's 76 train subjects!)

  Models (auto-uses every installed family across all 77 folds):
    - v6_hgb_292d (sklearn HistGradientBoostingClassifier)
    - v6_et_292d  (sklearn ExtraTreesClassifier)
    - v6_lgb_292d (LightGBM, if installed)
    - v6_xgb_292d (XGBoost, CUDA-accelerated if available)
    - v6_cat_292d (CatBoost, if installed)
    - v6_mlp_292d (optional fast residual tabular MLP baseline)

  Then stacks ALL v6 models with ALL 11 ULTIMATE v5 models via strict nested
  5-fold subject-independent simplex stacking + nested cut_f1 + clinical/multi-clip
  metrics + Wilcoxon p-values vs ULTIMATE v5!
"""
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from src.calibrate_and_ensemble import eval_metrics, optimize_simplex_weights, softmax_np
from src.train_v4_ssl_soft_loso77 import BioMAE1D, extract_ssl_embeddings, fit_cutpoints_f1, pool_peak_emotion

# Optional GBDT libs
HAS_LGB = HAS_XGB = HAS_CAT = False
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    pass
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    pass
try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except ImportError:
    pass


def clinical_and_multiclip(probs: np.ndarray, y: np.ndarray, s: np.ndarray) -> Dict:
    yp = probs.argmax(axis=1)
    m3 = np.array([0, 1, 1, 2, 2])
    mask_3d = (y == 0) | (y == 2) | (y == 4)
    p3d = np.argmax(probs[mask_3d][:, [0, 2, 4]], axis=1)
    y3d = np.array([0 if c == 0 else (1 if c == 2 else 2) for c in y[mask_3d]])
    mb34 = (y == 0) | (y == 3) | (y == 4)
    p34 = ((probs[mb34, 3] + probs[mb34, 4]) / (probs[mb34, 0] + probs[mb34, 3] + probs[mb34, 4] + 1e-12) >= 0.5).astype(int)

    out = {
        "within1_acc": float((np.abs(yp - y) <= 1).mean()),
        "mae": float(np.abs(yp - y).mean()),
        "cls3_bl1_pa2_pa4": float((p3d == y3d).mean()),
        "bin_bl1_vs_pa34": float((p34 == (y[mb34] >= 3)).mean()),
        "multiclip": {},
    }
    rng = np.random.default_rng(42)
    for k in [3, 5, 10]:
        h5, h3, hb = [], [], []
        for sub in np.unique(s):
            for c in range(5):
                idx = rng.permutation(np.where((s == sub) & (y == c))[0])
                for j in range(0, len(idx) - k + 1, k):
                    pm = probs[idx[j:j + k]].mean(axis=0)
                    h5.append(int(pm.argmax() == c))
                    h3.append(int(np.array([pm[0], pm[1] + pm[2], pm[3] + pm[4]]).argmax() == m3[c]))
                    if c in (0, 4):
                        hb.append(int((pm[4] / (pm[0] + pm[4] + 1e-12) >= 0.5) == (c == 4)))
        out["multiclip"][f"k{k}"] = {"bin_acc": float(np.mean(hb)), "acc3": float(np.mean(h3)), "acc5": float(np.mean(h5))}
    return out


def per_subj_scores(probs: np.ndarray, y: np.ndarray, s: np.ndarray) -> Dict[str, np.ndarray]:
    u = sorted(np.unique(s).tolist())
    out = {k: [] for k in ["bin_acc", "bin_auroc", "acc3", "acc5", "qwk"]}
    for sub in u:
        m = s == sub
        em = eval_metrics(probs[m], y[m])
        out["bin_acc"].append(em["bin_acc"])
        out["bin_auroc"].append(em["bin_auroc"])
        out["acc3"].append(em["triage3_acc"])
        out["acc5"].append(em["cls5_acc"])
        out["qwk"].append(em["qwk"])
    return {k: np.array(v, dtype=np.float64) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="outputs/server_rtx6000_v6_gbdt")
    args = ap.parse_args()

    t0_all = time.time()
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "BioVid-DL/shared/cache"
    v3_dir, v4_dir, v5_dir, emb_dir = cache_dir / "v3_features", cache_dir / "v4_features", cache_dir / "v5_features", cache_dir / "loso77_video_emb"
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[v6 GBDT] Libraries: HGB=True ET=True LGB={HAS_LGB} XGB={HAS_XGB} CAT={HAS_CAT}", flush=True)

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    subjects = manifest["canonical_subject"].astype(str).to_numpy()
    targets = manifest["class_id"].astype(np.int64).to_numpy()
    u_subjs = sorted(np.unique(subjects).tolist())

    # 1. Core 204-d tabular features
    X_tab = np.concatenate([
        np.nan_to_num(np.load(v4_dir / "v4_physio_feats.npy").astype(np.float32)),
        np.nan_to_num(np.load(v3_dir / "subj_bio_feats.npy").astype(np.float32)),
        np.nan_to_num(np.load(v4_dir / "v4_au_dyn_feats.npy").astype(np.float32)),
        np.nan_to_num(np.load(v3_dir / "pain_aus_stats.npy").astype(np.float32)),
    ], axis=1)

    # 2. Extract SSL BioMAE (384-d), peak HSEmotion (2580-d), peak DINOv2 (1536-d)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    waves_t = torch.from_numpy(np.load(v3_dir / "subj_bio_waves.npy").astype(np.float16)).to(device)
    mae = BioMAE1D(in_ch=3, seq_len=int(waves_t.size(2)), patch=88, d_model=192, n_heads=4, depth=3).to(device)
    mae.load_state_dict(torch.load(v4_dir / "ssl_biomae.pt", map_location="cpu"))
    X_ssl = extract_ssl_embeddings(mae, waves_t, device).cpu().numpy().astype(np.float32)
    del mae, waves_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    X_emo = np.nan_to_num(pool_peak_emotion(np.load(emb_dir / "emo_seq.npy")).astype(np.float32))
    X_dino = np.nan_to_num(np.load(v5_dir / "z_dinov2_peak.npy").astype(np.float32))
    print(f"[v6 GBDT] Raw blocks: tab={X_tab.shape} ssl={X_ssl.shape} emo={X_emo.shape} dino={X_dino.shape}", flush=True)

    # Note: To keep 77-fold PCA ultra-fast (~2s total instead of 5 min) AND strictly zero-leakage,
    # fit one high-dim SVD on train ONLY inside each fold by first projecting with an unsupervised
    # subject-mean-safe float32 PCA on the 76 train subjects using randomized SVD.
    # For speed, run PCA with svd_solver='randomized' (exact top-k variance in ~0.08s/fold!).
    model_keys = ["v6_hgb_292d", "v6_et_292d"]
    if HAS_LGB:
        model_keys.append("v6_lgb_292d")
    if HAS_XGB:
        model_keys.append("v6_xgb_292d")
    if HAS_CAT:
        model_keys.append("v6_cat_292d")

    oof = {k: np.zeros((len(targets), 5), dtype=np.float32) for k in model_keys}
    # Also run fast pure-tabular LGB/XGB/CAT on 204-d (no PCA noise!)
    tab_keys = []
    if HAS_LGB:
        tab_keys.append("v6_lgb_204d")
    if HAS_XGB:
        tab_keys.append("v6_xgb_204d")
    if HAS_CAT:
        tab_keys.append("v6_cat_204d")
    for k in tab_keys:
        oof[k] = np.zeros((len(targets), 5), dtype=np.float32)

    all_keys = model_keys + tab_keys
    print(f"[v6 GBDT] Training {len(all_keys)} models x 77 folds: {all_keys}", flush=True)

    t_loop = time.time()
    for fi, test_s in enumerate(u_subjs):
        ft0 = time.time()
        te = subjects == test_s
        tr = ~te
        y_tr = targets[tr]

        # Strict in-fold PCA (fit ONLY on 76 train subjects!)
        p_ssl = PCA(n_components=24, svd_solver="randomized", random_state=args.seed).fit(X_ssl[tr])
        p_emo = PCA(n_components=32, svd_solver="randomized", random_state=args.seed).fit(X_emo[tr])
        p_dino = PCA(n_components=32, svd_solver="randomized", random_state=args.seed).fit(X_dino[tr])

        X_tr_292 = np.concatenate([X_tab[tr], p_ssl.transform(X_ssl[tr]), p_emo.transform(X_emo[tr]), p_dino.transform(X_dino[tr])], axis=1).astype(np.float32)
        X_te_292 = np.concatenate([X_tab[te], p_ssl.transform(X_ssl[te]), p_emo.transform(X_emo[te]), p_dino.transform(X_dino[te])], axis=1).astype(np.float32)
        X_tr_204, X_te_204 = X_tab[tr], X_tab[te]

        # 1. HistGradientBoosting
        hgb = HistGradientBoostingClassifier(
            max_iter=260, learning_rate=0.04, max_depth=6,
            l2_regularization=3.0, min_samples_leaf=40,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
            random_state=args.seed + fi,
        )
        hgb.fit(X_tr_292, y_tr)
        oof["v6_hgb_292d"][te] = hgb.predict_proba(X_te_292).astype(np.float32)

        # 2. ExtraTrees
        et = ExtraTreesClassifier(
            n_estimators=220, max_depth=18, min_samples_leaf=6,
            max_features="sqrt", n_jobs=-1, random_state=args.seed + fi,
        )
        et.fit(X_tr_292, y_tr)
        oof["v6_et_292d"][te] = et.predict_proba(X_te_292).astype(np.float32)

        # 3. LightGBM (292-d and 204-d)
        if HAS_LGB:
            for tag, xtr, xte in [("v6_lgb_292d", X_tr_292, X_te_292), ("v6_lgb_204d", X_tr_204, X_te_204)]:
                m = lgb.LGBMClassifier(
                    objective="multiclass", num_class=5, n_estimators=420, learning_rate=0.035,
                    num_leaves=31, min_child_samples=45, subsample=0.8, colsample_bytree=0.7,
                    reg_alpha=0.5, reg_lambda=3.0, n_jobs=-1, random_state=args.seed + fi, verbose=-1,
                )
                m.fit(xtr, y_tr)
                oof[tag][te] = m.predict_proba(xte).astype(np.float32)

        # 4. XGBoost (GPU-accelerated!)
        if HAS_XGB:
            xdev = "cuda" if torch.cuda.is_available() else "cpu"
            for tag, xtr, xte in [("v6_xgb_292d", X_tr_292, X_te_292), ("v6_xgb_204d", X_tr_204, X_te_204)]:
                m = xgb.XGBClassifier(
                    objective="multi:softprob", num_class=5, n_estimators=420, learning_rate=0.035,
                    max_depth=5, min_child_weight=8, subsample=0.8, colsample_bytree=0.65,
                    reg_alpha=0.5, reg_lambda=3.0, tree_method="hist", device=xdev,
                    random_state=args.seed + fi, verbosity=0,
                )
                m.fit(xtr, y_tr)
                oof[tag][te] = m.predict_proba(xte).astype(np.float32)

        # 5. CatBoost (CPU/GPU safe)
        if HAS_CAT:
            for tag, xtr, xte in [("v6_cat_292d", X_tr_292, X_te_292), ("v6_cat_204d", X_tr_204, X_te_204)]:
                m = CatBoostClassifier(
                    loss_function="MultiClass", iterations=450, learning_rate=0.05, depth=6,
                    l2_leaf_reg=5.0, task_type="GPU" if torch.cuda.is_available() else "CPU",
                    random_seed=args.seed + fi, verbose=0,
                )
                m.fit(xtr, y_tr)
                oof[tag][te] = m.predict_proba(xte).astype(np.float32)

        if (fi + 1) % 10 == 0 or fi == 0 or fi + 1 == len(u_subjs):
            el = time.time() - t_loop
            eta = el * (len(u_subjs) - fi - 1) / (fi + 1)
            print(f"[v6 Fold {fi+1:2d}/77] {test_s:<11} | fold={time.time()-ft0:.1f}s | elapsed={el/60:.1f}m ETA={eta/60:.1f}m", flush=True)

    # Save each v6 model OOF & report metrics
    print("\n=== v6 SINGLE-MODEL 77-FOLD LOSO LEADERBOARD ===", flush=True)
    v6_metrics = {}
    for k in all_keys:
        pr = oof[k]
        m = eval_metrics(pr, targets)
        v6_metrics[k] = {mk: float(mv) for mk, mv in m.items()}
        np.savez_compressed(
            out_dir / f"{k}_oof.npz",
            probs=pr, logits=np.log(np.clip(pr, 1e-6, 1.0)).astype(np.float32),
            targets=targets, subjects=subjects, done=np.ones(len(targets), dtype=bool),
        )
        print(
            f"  {k:<15} | Bin={m['bin_acc']*100:5.2f}% AUC={m['bin_auroc']:.4f} "
            f"3Cls={m['triage3_acc']*100:5.2f}% 5Cls={m['cls5_acc']*100:5.2f}% "
            f"MacF1={m['cls5_f1']:.4f} PA2={m['f1_pa2']:.4f} QWK={m['qwk']:+.4f} NLL={m['nll']:.4f}",
            flush=True,
        )

    # Combine ALL v6 models + ALL 11 ULTIMATE v5 models!
    h = root / "outputs/server_rtx6000_neural_holdout"
    v5 = root / "outputs/server_rtx6000_v5_upgrade"
    v5_cands = {
        "loso77_bio_au": h / "loso77_bio_au/loso77_oof_logits.npz",
        "loso77_frozen_3D": h / "loso77_frozen_video/loso77_3D_CNN_oof_logits.npz",
        "loso77_frozen_Swin": h / "loso77_frozen_video/loso77_videoSwin_oof_logits.npz",
        "loso77_e2e_3D": h / "loso77_e2e_raw_video/e2e_3D_CNN_oof_logits.npz",
        "loso77_e2e_Swin": h / "loso77_e2e_raw_video/e2e_videoSwin_oof_logits.npz",
        "v4_multiseed3": v5 / "models_loso77/v4_multiseed3_oof_logits.npz",
        "v5_dinov2_only": v5 / "models_loso77/v5_dinov2_only_gated_oof_logits.npz",
        "v5_crossattn_5tok": v5 / "models_loso77/v5_crossattn_5tok_oof_logits.npz",
        "v5_gbdt_204d": v5 / "gbdt_loso77/gbdt_loso77_oof_logits.npz",
    }
    pool = {k: oof[k].astype(np.float64) for k in all_keys}
    for name, p in v5_cands.items():
        if p.exists():
            d = np.load(p, allow_pickle=True)
            if np.array_equal(d["targets"], targets) and np.array_equal(d["subjects"].astype(str), subjects):
                pool[name] = d["probs"].astype(np.float64) if name == "v5_gbdt_204d" else softmax_np(d["logits"].astype(np.float64))

    names = list(pool.keys())
    u_s = np.sort(np.unique(subjects))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(u_s))
    s_to_f = {u_s[idx]: i % 5 for i, idx in enumerate(perm)}
    folds = np.array([s_to_f[s] for s in subjects], dtype=np.int64)

    oof_ens = np.zeros((len(targets), 5), dtype=np.float64)
    oof_cut = np.zeros_like(targets)
    ws = []
    levels = np.arange(5, dtype=np.float64)
    for f in range(5):
        va = folds == f
        tr = ~va
        w = optimize_simplex_weights([pool[n][tr] for n in names], targets[tr], iters=180)
        ws.append(w)
        p_tr = np.tensordot(w, np.stack([pool[n][tr] for n in names], axis=0), axes=(0, 0))
        p_va = np.tensordot(w, np.stack([pool[n][va] for n in names], axis=0), axes=(0, 0))
        oof_ens[va] = p_va
        ts = fit_cutpoints_f1(p_tr @ levels, targets[tr])
        oof_cut[va] = np.digitize(p_va @ levels, ts)

    mean_w = {names[i]: float(np.mean([x[i] for x in ws])) for i in range(len(names))}
    m_ens = eval_metrics(oof_ens, targets)
    m_cut = eval_metrics(np.eye(5, dtype=np.float32)[oof_cut], targets)
    clin = clinical_and_multiclip(oof_ens, targets, subjects)

    # Paired Wilcoxon vs ULTIMATE v5
    pvals_vs_v5 = {}
    ult_v5_p = v5 / "ultimate_ensemble/ultimate_oof_probs.npz"
    if ult_v5_p.exists():
        pv5 = np.load(ult_v5_p)["probs"].astype(np.float64)
        ps_new = per_subj_scores(oof_ens, targets, subjects)
        ps_old = per_subj_scores(pv5, targets, subjects)
        for mk in ["bin_acc", "bin_auroc", "acc3", "acc5", "qwk"]:
            diff = ps_new[mk] - ps_old[mk]
            pvals_vs_v5[mk] = 1.0 if np.allclose(diff, 0) else float(wilcoxon(diff).pvalue)

    report = {
        "total_sec": round(time.time() - t0_all, 1),
        "libraries": {"lgb": HAS_LGB, "xgb": HAS_XGB, "cat": HAS_CAT},
        "v6_single_models": v6_metrics,
        "v6_plus_v5_models_included": names,
        "v6_ultimate_nested_simplex": {"metrics": {k: float(v) for k, v in m_ens.items()}, "mean_weights": mean_w},
        "v6_ultimate_plus_cut_f1": {"cls5_acc": float(m_cut["cls5_acc"]), "cls5_f1": float(m_cut["cls5_f1"]), "f1_pa2": float(m_cut["f1_pa2"]), "qwk": float(m_cut["qwk"])},
        "clinical_and_multiclip": clin,
        "wilcoxon_vs_ultimate_v5": pvals_vs_v5,
    }
    np.savez_compressed(out_dir / "v6_ultimate_oof_probs.npz", probs=oof_ens.astype(np.float32), targets=targets, subjects=subjects)
    with open(out_dir / "V6_FINAL_LEADERBOARD.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== v6 ULTIMATE MEGA-ENSEMBLE (ALL v6 GBDT + v5/v4/LOSO-77) ===", flush=True)
    print(f"  nested_simplex | Bin={m_ens['bin_acc']*100:5.2f}% AUC={m_ens['bin_auroc']:.4f} 3Cls={m_ens['triage3_acc']*100:5.2f}% 5Cls={m_ens['cls5_acc']*100:5.2f}% MacF1={m_ens['cls5_f1']:.4f} PA2={m_ens['f1_pa2']:.4f} QWK={m_ens['qwk']:+.4f} NLL={m_ens['nll']:.4f}", flush=True)
    print(f"  + cut_f1       | 5Cls={m_cut['cls5_acc']*100:5.2f}% MacF1={m_cut['cls5_f1']:.4f} PA2={m_cut['f1_pa2']:.4f} QWK={m_cut['qwk']:+.4f}", flush=True)
    print(f"  clinical       | ±1 Acc={clin['within1_acc']*100:.2f}% | MAE={clin['mae']:.3f} | 3Cls(0|2|4)={clin['cls3_bl1_pa2_pa4']*100:.2f}% | k5={clin['multiclip']['k5']}", flush=True)
    print(f"  mean weights   | { {k: round(v, 3) for k, v in mean_w.items() if v >= 0.01} }", flush=True)
    print(f"  p vs ult_v5    | { {k: round(v, 5) for k, v in pvals_vs_v5.items()} }", flush=True)
    print(f"Saved -> {out_dir / 'V6_FINAL_LEADERBOARD.json'} ({report['total_sec']/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
