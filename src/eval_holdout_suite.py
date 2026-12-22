#!/usr/bin/env python3
"""
BIOVID-OM Hold-Out Evaluation Suite (Pure NumPy, CPU-only, zero external deps).

Runs three distinct hold-out studies on the full 26,000-clip / 77-subject dataset:
  #3  True 77-Fold Leave-One-Subject-Out (LOSO)
      - Cached v3 tabular features (Bio 36-d, Pain AUs 36-d, Combined 72-d)
      - Raw unnormalized MediaPipe Pain AUs (36-d) for comparison
      - Stacked v2+v3 6-model OOF logits (30-d)
  #4  Hold-Out Calibration / Few-Shot Subject Adaptation [REPORTED SEPARATELY]
      - 0-shot raw baseline (strict zero-leakage reference)
      - 0-shot unsupervised subject-centering (zero labels)
      - k-shot BL1-only offset (k = 1, 3, 5, 10)
      - k-shot BL1 + PA4 affine pain-axis calibration (k = 1, 3, 5, 10)
        (PA1, PA2, PA3 remain 100% unseen during calibration!)
      - k-shot all-5-class bias adaptation (k = 1, 3, 5) — upper bound
      - k-shot residual feature adapter on cached v3 72-d features
  #5  Random Clip Hold-Out [IDENTITY_LEAKAGE_DIAGNOSTIC ONLY — NOT VALID ACCURACY]
      - Exact apples-to-apples comparison: 5-Fold Subject CV vs 77-Fold LOSO
        vs Leaky 5-Fold Random Clip Split on raw AUs, subj-norm AUs, bio, combined,
        and saved logits.
      - Subject-ID linear probe (chance = 1/77 = 1.30%) quantifying identity leakage.
"""

from __future__ import annotations

import csv
import glob
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "server_backup_2026-12-16/BioVid-DL/shared/cache/aligned_abc_full_16f_manifest.csv"
V3_FEAT_DIR = ROOT / "server_backup_2026-12-16/BioVid-DL/shared/cache/v3_features"
OUT_DIR = ROOT / "outputs/holdout_suite"

MODEL_PATTERNS = {
    "v2_MM": "outputs/server_rtx6000_cv5_multimodal/logs/*_test_logits.npz",
    "v2_3D": "outputs/server_rtx6000_cv5_3dcnn/logs/*_test_logits.npz",
    "v2_Swin": "outputs/server_rtx6000_cv5_videoswin/logs/*_test_logits.npz",
    "v3_MM": "outputs/server_rtx6000_v3_cv5_multimodal/logs/*_test_logits.npz",
    "v3_3D": "outputs/server_rtx6000_v3_cv5_3dcnn/logs/*_test_logits.npz",
    "v3_Swin": "outputs/server_rtx6000_v3_cv5_videoswin/logs/*_test_logits.npz",
}

MAP3 = np.array([0, 1, 1, 2, 2], dtype=np.int64)  # BL1=0, PA1+PA2=1, PA3+PA4=2
PAIN_VALS = np.arange(5, dtype=np.float64)


# ---------------------------------------------------------------------------
# Pure NumPy metrics
# ---------------------------------------------------------------------------
def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    z = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 60.0))
    return e / np.sum(e, axis=axis, keepdims=True)


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC handling ties."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j
    pos_ranks = ranks[y[order] == 1]
    u = np.sum(pos_ranks) - n_pos * (n_pos + 1) * 0.5
    return float(u / (n_pos * n_neg))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> Tuple[float, np.ndarray]:
    f1s = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s[c] = (2.0 * tp / denom) if denom > 0 else 0.0
    return float(np.mean(f1s)), f1s


def qwk(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
    cm = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(cm, (y_true, y_pred), 1.0)
    n = cm.sum()
    if n == 0:
        return 0.0
    hist_t = cm.sum(axis=1)
    hist_p = cm.sum(axis=0)
    expected = np.outer(hist_t, hist_p) / n
    idx = np.arange(num_classes, dtype=np.float64)
    w = (idx[:, None] - idx[None, :]) ** 2 / float((num_classes - 1) ** 2)
    denom = float(np.sum(w * expected))
    if denom <= 0:
        return 0.0
    return float(1.0 - np.sum(w * cm) / denom)


def compute_metrics_from_scores(
    targets: np.ndarray,
    preds5: np.ndarray,
    bin_score: np.ndarray,
    bin_pred: np.ndarray | None = None,
    probs5: np.ndarray | None = None,
    subjects: np.ndarray | None = None,
) -> Dict:
    y = targets.astype(np.int64)
    p5 = preds5.astype(np.int64)
    acc5 = float(np.mean(p5 == y))
    mf1, per_f1 = macro_f1(y, p5, 5)
    kappa = qwk(y, p5, 5)
    mae = float(np.mean(np.abs(p5 - y)))

    # 3-class triage
    y3 = MAP3[y]
    if probs5 is not None:
        p3_probs = np.stack([probs5[:, 0], probs5[:, 1] + probs5[:, 2], probs5[:, 3] + probs5[:, 4]], axis=1)
        p3 = np.argmax(p3_probs, axis=1)
    else:
        p3 = MAP3[p5]
    acc3 = float(np.mean(p3 == y3))

    # Binary BL1 (0) vs PA4 (4)
    mask_bin = (y == 0) | (y == 4)
    yb = (y[mask_bin] == 4).astype(np.int64)
    sb = bin_score[mask_bin]
    auroc = binary_auroc(yb, sb)
    if bin_pred is not None:
        pb = bin_pred[mask_bin].astype(np.int64)
    else:
        pb = (sb >= 0.5).astype(np.int64)
    bin_acc = float(np.mean(pb == yb))

    out = {
        "n": int(len(y)),
        "bin_acc": bin_acc,
        "bin_auroc": auroc,
        "acc3": acc3,
        "acc5": acc5,
        "macro_f1": mf1,
        "pa2_f1": float(per_f1[2]),
        "qwk": kappa,
        "mae": mae,
        "per_class_f1": [float(x) for x in per_f1],
    }

    if subjects is not None:
        u_subjs = np.unique(subjects)
        s_bin, s_auc, s_a3, s_a5, s_mf1, s_qwk = [], [], [], [], [], []
        for s in u_subjs:
            m = subjects == s
            mb = m & mask_bin
            ybs = (y[mb] == 4).astype(np.int64)
            sbs = bin_score[mb]
            pbs = bin_pred[mb].astype(np.int64) if bin_pred is not None else (sbs >= 0.5).astype(np.int64)
            if len(ybs) > 0:
                s_bin.append(float(np.mean(pbs == ybs)))
                s_auc.append(binary_auroc(ybs, sbs))
            s_a3.append(float(np.mean(p3[m] == y3[m])))
            s_a5.append(float(np.mean(p5[m] == y[m])))
            smf, _ = macro_f1(y[m], p5[m], 5)
            s_mf1.append(smf)
            s_qwk.append(qwk(y[m], p5[m], 5))
        out["subj_mean_std"] = {
            "n_subjects": int(len(u_subjs)),
            "bin_acc": [float(np.nanmean(s_bin)), float(np.nanstd(s_bin))],
            "bin_auroc": [float(np.nanmean(s_auc)), float(np.nanstd(s_auc))],
            "acc3": [float(np.mean(s_a3)), float(np.std(s_a3))],
            "acc5": [float(np.mean(s_a5)), float(np.std(s_a5))],
            "macro_f1": [float(np.mean(s_mf1)), float(np.std(s_mf1))],
            "qwk": [float(np.mean(s_qwk)), float(np.std(s_qwk))],
        }
    return out


# ---------------------------------------------------------------------------
# Fast exact Ridge LOSO & 5-fold CV (pure NumPy)
# ---------------------------------------------------------------------------
def _standardize(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def ridge_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    lam: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact fast grouped CV (works for 5-fold OR 77-fold LOSO!) using the
    X^T X and X^T y subtraction identity for BOTH ordinal Ridge (1-d) and
    one-vs-rest Ridge classification (5-d).
    Note: global standardization uses full X statistics? NO — to be strictly
    leak-free, we compute exact per-fold mean and std via sum/sumsq subtraction!
    """
    n, d = X.shape
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_ord = y.astype(np.float64)
    Y_oh = np.eye(5, dtype=np.float64)[y]

    # Sufficient stats for exact per-fold standardization + ridge
    X_aug = X  # standardize manually with uncentered sums -> centered cov
    tot_sum = X_aug.sum(axis=0)
    tot_sumsq = (X_aug * X_aug).sum(axis=0)
    tot_xtx = X_aug.T @ X_aug
    tot_xty_ord = X_aug.T @ y_ord
    tot_sumy_ord = float(y_ord.sum())
    tot_xty_oh = X_aug.T @ Y_oh
    tot_sumy_oh = Y_oh.sum(axis=0)

    oof_ord = np.zeros(n, dtype=np.float64)
    oof_cls = np.zeros((n, 5), dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64) * lam

    u_groups = np.unique(groups)
    for g in u_groups:
        m = groups == g
        Xg = X_aug[m]
        ng = Xg.shape[0]
        n_tr = n - ng

        # Exact train mean & std
        tr_sum = tot_sum - Xg.sum(axis=0)
        tr_sumsq = tot_sumsq - (Xg * Xg).sum(axis=0)
        mu = tr_sum / n_tr
        var = np.maximum(tr_sumsq / n_tr - mu * mu, 1e-12)
        sd = np.sqrt(var)
        inv_sd = 1.0 / sd

        # Centered & scaled X_tr^T X_tr from uncentered totals
        xtx_tr = tot_xtx - Xg.T @ Xg
        cov_tr = xtx_tr - n_tr * np.outer(mu, mu)
        cov_s = cov_tr * np.outer(inv_sd, inv_sd) + eye_d

        # Ordinal target
        yg_ord = y_ord[m]
        ybar_ord = (tot_sumy_ord - float(yg_ord.sum())) / n_tr
        xty_ord_tr = tot_xty_ord - Xg.T @ yg_ord
        rhs_ord = (xty_ord_tr - n_tr * mu * ybar_ord) * inv_sd
        w_ord = np.linalg.solve(cov_s, rhs_ord)
        Xg_s = (Xg - mu) * inv_sd
        oof_ord[m] = Xg_s @ w_ord + ybar_ord

        # One-vs-rest 5-class scores
        Yg_oh = Y_oh[m]
        ybar_oh = (tot_sumy_oh - Yg_oh.sum(axis=0)) / n_tr
        xty_oh_tr = tot_xty_oh - Xg.T @ Yg_oh
        rhs_oh = (xty_oh_tr - n_tr * np.outer(mu, ybar_oh)) * inv_sd[:, None]
        W_oh = np.linalg.solve(cov_s, rhs_oh)
        oof_cls[m] = Xg_s @ W_oh + ybar_oh

    return oof_ord, oof_cls


def ridge_binary_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    lam: float = 100.0,
) -> np.ndarray:
    """Exact fast grouped CV linear Ridge specifically on BL1 (0) vs PA4 (4)."""
    mask = (y == 0) | (y == 4)
    Xb = np.nan_to_num(X[mask].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    yb = (y[mask] == 4).astype(np.float64)
    gb = groups[mask]
    n, d = Xb.shape

    tot_sum = Xb.sum(axis=0)
    tot_sumsq = (Xb * Xb).sum(axis=0)
    tot_xtx = Xb.T @ Xb
    tot_xty = Xb.T @ yb
    tot_sumy = float(yb.sum())
    eye_d = np.eye(d, dtype=np.float64) * lam

    scores_sub = np.zeros(n, dtype=np.float64)
    for g in np.unique(gb):
        m = gb == g
        Xg = Xb[m]
        yg = yb[m]
        n_tr = n - Xg.shape[0]
        tr_sum = tot_sum - Xg.sum(axis=0)
        tr_sumsq = tot_sumsq - (Xg * Xg).sum(axis=0)
        mu = tr_sum / n_tr
        sd = np.sqrt(np.maximum(tr_sumsq / n_tr - mu * mu, 1e-12))
        inv_sd = 1.0 / sd
        cov_tr = (tot_xtx - Xg.T @ Xg) - n_tr * np.outer(mu, mu)
        cov_s = cov_tr * np.outer(inv_sd, inv_sd) + eye_d
        ybar = (tot_sumy - float(yg.sum())) / n_tr
        rhs = ((tot_xty - Xg.T @ yg) - n_tr * mu * ybar) * inv_sd
        w = np.linalg.solve(cov_s, rhs)
        scores_sub[m] = ((Xg - mu) * inv_sd) @ w + ybar

    full_scores = np.full(len(y), 0.5, dtype=np.float64)
    full_scores[mask] = scores_sub
    return full_scores


def ridge_multiclass_probe(X: np.ndarray, class_ids: np.ndarray, groups: np.ndarray, lam: float = 50.0) -> float:
    """Fast 5-fold clip-level accuracy predicting 77-way subject identity."""
    n, d = X.shape
    X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    k = int(class_ids.max()) + 1
    Y = np.eye(k, dtype=np.float64)[class_ids]
    tot_sum = X.sum(axis=0)
    tot_sumsq = (X * X).sum(axis=0)
    tot_xtx = X.T @ X
    tot_xty = X.T @ Y
    tot_sumy = Y.sum(axis=0)
    eye_d = np.eye(d, dtype=np.float64) * lam
    correct = 0
    for g in np.unique(groups):
        m = groups == g
        Xg = X[m]
        Yg = Y[m]
        n_tr = n - Xg.shape[0]
        mu = (tot_sum - Xg.sum(axis=0)) / n_tr
        sd = np.sqrt(np.maximum((tot_sumsq - (Xg * Xg).sum(axis=0)) / n_tr - mu * mu, 1e-12))
        inv_sd = 1.0 / sd
        cov_s = ((tot_xtx - Xg.T @ Xg) - n_tr * np.outer(mu, mu)) * np.outer(inv_sd, inv_sd) + eye_d
        ybar = (tot_sumy - Yg.sum(axis=0)) / n_tr
        rhs = ((tot_xty - Xg.T @ Yg) - n_tr * np.outer(mu, ybar)) * inv_sd[:, None]
        W = np.linalg.solve(cov_s, rhs)
        preds = np.argmax(((Xg - mu) * inv_sd) @ W + ybar, axis=1)
        correct += int(np.sum(preds == class_ids[m]))
    return float(correct / n)


def eval_ridge_outputs(
    targets: np.ndarray,
    oof_ord: np.ndarray,
    oof_cls: np.ndarray,
    bin_raw: np.ndarray,
    subjects: np.ndarray | None = None,
) -> Dict:
    preds5 = np.argmax(oof_cls, axis=1)
    probs5 = softmax(oof_cls * 4.0)
    # Use dedicated binary ridge BL1 vs PA4 score centered at 0.5
    bin_pred = (bin_raw >= 0.5).astype(np.int64)
    m = compute_metrics_from_scores(targets, preds5, bin_raw, bin_pred=bin_pred, probs5=probs5, subjects=subjects)
    # Also attach ordinal-rounded 5-class QWK & Acc (from oof_ord)
    p5_ord = np.clip(np.rint(oof_ord), 0, 4).astype(np.int64)
    m["ord_acc5"] = float(np.mean(p5_ord == targets))
    m["ord_qwk"] = qwk(targets, p5_ord, 5)
    m["ord_mae"] = float(np.mean(np.abs(oof_ord - targets)))
    return m


# ---------------------------------------------------------------------------
# Fast vectorized Softmax Logistic Regression (for 77-fold LOSO stacked logits)
# ---------------------------------------------------------------------------
def logreg_binary_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    lam: float = 10.0,
    max_iter: int = 12,
) -> np.ndarray:
    """Exact L2-regularized Newton-Raphson binary logistic regression on BL1 vs PA4."""
    mask = (y == 0) | (y == 4)
    Xb = np.nan_to_num(X[mask].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    yb = (y[mask] == 4).astype(np.float64)
    gb = groups[mask]
    n, d = Xb.shape
    out_sub = np.zeros(n, dtype=np.float64)
    eye = np.eye(d + 1, dtype=np.float64) * lam
    eye[-1, -1] = 1e-6  # don't regularize bias

    for g in np.unique(gb):
        m = gb == g
        X_tr, X_te = _standardize(Xb[~m], Xb[m])
        y_tr = yb[~m]
        X_tr1 = np.hstack([X_tr, np.ones((X_tr.shape[0], 1))])
        X_te1 = np.hstack([X_te, np.ones((X_te.shape[0], 1))])
        w = np.zeros(d + 1, dtype=np.float64)
        for _ in range(max_iter):
            z = np.clip(X_tr1 @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = X_tr1.T @ (p - y_tr) + eye @ w
            s = np.maximum(p * (1.0 - p), 1e-6)
            H = (X_tr1.T * s) @ X_tr1 + eye
            step = np.linalg.solve(H, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-4:
                break
        z_te = np.clip(X_te1 @ w, -30.0, 30.0)
        out_sub[m] = 1.0 / (1.0 + np.exp(-z_te))

    full = np.full(len(y), 0.5, dtype=np.float64)
    full[mask] = out_sub
    return full


def summarize_au_raw(raw_aus: np.ndarray) -> np.ndarray:
    """Summarize (N, T, 12) raw MediaPipe AUs -> (N, 36) [mean, std, max] per AU."""
    x = np.nan_to_num(raw_aus.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu = x.mean(axis=1)
    sd = x.std(axis=1)
    mx = x.max(axis=1)
    return np.concatenate([mu, sd, mx], axis=1)


# ---------------------------------------------------------------------------
# Load manifest, v3 features, and aligned 6-model CV5 OOF logits
# ---------------------------------------------------------------------------
def load_all_data():
    with open(MANIFEST_PATH) as f:
        rows = list(csv.DictReader(f))
    man_subjs = np.array([r["canonical_subject"] for r in rows])
    man_y = np.array([int(r["class_id"]) for r in rows], dtype=np.int64)
    man_part = np.array([r["dataset_part"] for r in rows])

    # Load v3 features aligned to manifest order
    f_bio = np.load(V3_FEAT_DIR / "subj_bio_feats.npy").astype(np.float32)
    f_au_norm = np.load(V3_FEAT_DIR / "pain_aus_stats.npy").astype(np.float32)
    f_au_raw_seq = np.load(V3_FEAT_DIR / "pain_aus_raw.npy", mmap_mode="r")
    f_au_raw = summarize_au_raw(np.array(f_au_raw_seq))
    assert f_bio.shape[0] == len(rows) == f_au_norm.shape[0] == f_au_raw.shape[0]

    # Load all 6 models' 5-fold OOF logits
    logits_by_model: Dict[str, np.ndarray] = {}
    fold_ids_ref = None
    y_ref = None
    s_ref = None
    for name, pat in MODEL_PATTERNS.items():
        files = sorted(glob.glob(str(ROOT / pat)))
        assert len(files) == 5, f"Expected 5 folds for {name}, got {len(files)}"
        ls, ts, ss, fids = [], [], [], []
        for fi, p in enumerate(files):
            d = np.load(p, allow_pickle=True)
            ls.append(d["logits"].astype(np.float64))
            ts.append(d["targets"].astype(np.int64))
            ss.append(d["subjects"].astype(str))
            fids.append(np.full(len(d["targets"]), fi, dtype=np.int64))
        L = np.concatenate(ls, axis=0)
        T = np.concatenate(ts, axis=0)
        S = np.concatenate(ss, axis=0)
        F = np.concatenate(fids, axis=0)
        if y_ref is None:
            y_ref, s_ref, fold_ids_ref = T, S, F
        else:
            assert np.array_equal(T, y_ref) and np.array_equal(S, s_ref)
        logits_by_model[name] = L

    return {
        "man_subjs": man_subjs,
        "man_y": man_y,
        "man_part": man_part,
        "f_bio": f_bio,
        "f_au_norm": f_au_norm,
        "f_au_raw": f_au_raw,
        "f_comb": np.concatenate([f_bio, f_au_norm], axis=1),
        "logits_by_model": logits_by_model,
        "oof_y": y_ref,
        "oof_subjs": s_ref,
        "oof_fold": fold_ids_ref,
    }


def make_subject_folds(subjects: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    u = np.sort(np.unique(subjects))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(u))
    subj_to_fold = {u[idx]: i % n_folds for i, idx in enumerate(perm)}
    return np.array([subj_to_fold[s] for s in subjects], dtype=np.int64)


def make_random_clip_folds(n: int, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    folds[perm] = np.arange(n) % n_folds
    return folds


# ---------------------------------------------------------------------------
# Experiment #4: Few-Shot Subject Adaptation / Hold-Out Calibration
# ---------------------------------------------------------------------------
def eval_logits_metrics(logits: np.ndarray, y: np.ndarray, subjects: np.ndarray | None = None) -> Dict:
    probs = softmax(logits)
    preds5 = np.argmax(probs, axis=1)
    p_bin = probs[:, 4] / np.maximum(probs[:, 0] + probs[:, 4], 1e-12)
    return compute_metrics_from_scores(y, preds5, p_bin, bin_pred=(p_bin >= 0.5).astype(np.int64), probs5=probs, subjects=subjects)


def run_few_shot_logit_calibration(
    logits: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    seeds: List[int] = [42, 43, 44, 45, 46],
) -> Dict[str, Dict]:
    """
    Evaluates test-time calibration strictly on the UNTOUCHED eval clips of each subject.
    For every calibration mode, averages metrics across multiple random calibration draws.
    """
    u_subjs = np.unique(subjects)
    global_probs = softmax(logits)
    global_bl1_mean = logits[y == 0].mean(axis=0)
    global_pa4_mean = logits[y == 4].mean(axis=0)
    global_cls_mean = np.stack([logits[y == c].mean(axis=0) for c in range(5)], axis=0)

    # Pre-index per subject & class
    subj_cls_idx: Dict[str, Dict[int, np.ndarray]] = {}
    for s in u_subjs:
        ms = subjects == s
        subj_cls_idx[s] = {c: np.where(ms & (y == c))[0] for c in range(5)}

    results = {}

    # 1. 0-shot Raw baseline (strict zero-leakage)
    results["0shot_raw"] = eval_logits_metrics(logits, y, subjects)

    # 2. 0-shot Unsupervised Subject-Centering (subtract each subject's mean logit — ZERO labels)
    L_unsub = logits.copy()
    for s in u_subjs:
        m = subjects == s
        L_unsub[m] = L_unsub[m] - L_unsub[m].mean(axis=0, keepdims=True)
    results["0shot_unsupervised_center"] = eval_logits_metrics(L_unsub, y, subjects)

    def _avg_dicts(dicts: List[Dict]) -> Dict:
        keys = ["n", "bin_acc", "bin_auroc", "acc3", "acc5", "macro_f1", "pa2_f1", "qwk", "mae"]
        out = {k: float(np.mean([d[k] for d in dicts])) for k in keys}
        out["std_over_draws"] = {k: float(np.std([d[k] for d in dicts])) for k in ["bin_acc", "bin_auroc", "acc3", "acc5", "macro_f1", "qwk"]}
        return out

    # 3. k-shot BL1-only baseline offset (k resting clips per subject -> shift logit bias)
    for k in [1, 3, 5, 10]:
        draws_raw, draws_cal = [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            cal_mask = np.zeros(len(y), dtype=bool)
            L_cal = logits.copy()
            for s in u_subjs:
                idx0 = subj_cls_idx[s][0]
                chosen = rng.choice(idx0, size=k, replace=False)
                cal_mask[chosen] = True
                offset = logits[chosen].mean(axis=0) - global_bl1_mean
                ms = subjects == s
                L_cal[ms] = L_cal[ms] - offset
            eval_m = ~cal_mask
            draws_raw.append(eval_logits_metrics(logits[eval_m], y[eval_m]))
            draws_cal.append(eval_logits_metrics(L_cal[eval_m], y[eval_m]))
        results[f"bl1_only_{k}shot"] = _avg_dicts(draws_cal)
        results[f"bl1_only_{k}shot_raw_same_eval"] = _avg_dicts(draws_raw)

    # 4. k-shot BL1 + PA4 Affine Pain-Axis Calibration
    #    Uses ONLY k resting (BL1) + k peak-pain (PA4) clips per subject.
    #    Intermediate classes PA1, PA2, PA3 are 100% UNSEEN during calibration!
    exp_score_all = softmax(logits) @ PAIN_VALS
    for k in [1, 3, 5, 10]:
        draws_cal = []
        draws_bias = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            cal_mask = np.zeros(len(y), dtype=bool)
            s_cal = exp_score_all.copy()
            L_bias = logits.copy()
            for s in u_subjs:
                c0 = rng.choice(subj_cls_idx[s][0], size=k, replace=False)
                c4 = rng.choice(subj_cls_idx[s][4], size=k, replace=False)
                cal_mask[c0] = True
                cal_mask[c4] = True
                ms = subjects == s

                # (a) Affine pain-axis scaling on expected pain score E[y]
                mu0 = float(exp_score_all[c0].mean())
                mu4 = float(exp_score_all[c4].mean())
                # Regularize slightly toward identity slope to avoid degenerate 1-shot flips
                alpha = 0.7 if k == 1 else (0.85 if k == 3 else 0.92)
                raw_span = mu4 - mu0
                if raw_span > 0.25:
                    a_s = 4.0 / raw_span
                    a_s = np.clip(a_s, 0.4, 3.0)
                    b_s = -a_s * mu0
                    s_aff = a_s * exp_score_all[ms] + b_s
                    s_cal[ms] = alpha * s_aff + (1.0 - alpha) * exp_score_all[ms]
                else:
                    # Fallback to shift-only if 1-shot pair was inverted/flat
                    s_cal[ms] = exp_score_all[ms] - (mu0 - 0.8)

                # (b) Logit bias alignment from BL1 & PA4 anchors only (PA1..PA3 untouched!)
                off0 = logits[c0].mean(axis=0) - global_bl1_mean
                off4 = logits[c4].mean(axis=0) - global_pa4_mean
                L_bias[ms] = L_bias[ms] - 0.5 * (off0 + off4)

            eval_m = ~cal_mask
            # Evaluate affine pain-axis score with ordinal bins [0.5, 1.5, 2.5, 3.5]
            p5_aff = np.clip(np.rint(s_cal[eval_m]), 0, 4).astype(np.int64)
            bin_s = s_cal[eval_m] / 4.0
            draws_cal.append(compute_metrics_from_scores(
                y[eval_m], p5_aff, bin_s, bin_pred=(bin_s >= 0.5).astype(np.int64)
            ))
            draws_bias.append(eval_logits_metrics(L_bias[eval_m], y[eval_m]))

        results[f"bl1_pa4_affine_{k}shot"] = _avg_dicts(draws_cal)
        results[f"bl1_pa4_logitshift_{k}shot"] = _avg_dicts(draws_bias)

    # 5. k-shot All-5-Class Bias Shift (upper bound: sees k clips of every pain level)
    for k in [1, 3, 5]:
        draws = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            cal_mask = np.zeros(len(y), dtype=bool)
            L_cal = logits.copy()
            for s in u_subjs:
                offs = []
                for c in range(5):
                    cc = rng.choice(subj_cls_idx[s][c], size=k, replace=False)
                    cal_mask[cc] = True
                    offs.append(logits[cc].mean(axis=0) - global_cls_mean[c])
                ms = subjects == s
                L_cal[ms] = L_cal[ms] - np.mean(offs, axis=0)
            eval_m = ~cal_mask
            draws.append(eval_logits_metrics(L_cal[eval_m], y[eval_m]))
        results[f"all5_bias_{k}shot"] = _avg_dicts(draws)

    # 6. Personalized linear scaling + shift on cached 5-class expected score (all 5 classes, k-shot)
    for k in [1, 3, 5]:
        draws = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            cal_mask = np.zeros(len(y), dtype=bool)
            s_cal = exp_score_all.copy()
            for s in u_subjs:
                c_all = np.concatenate([rng.choice(subj_cls_idx[s][c], size=k, replace=False) for c in range(5)])
                cal_mask[c_all] = True
                x_c = exp_score_all[c_all]
                y_c = y[c_all].astype(np.float64)
                # Regularized 1D affine fit toward (a=1, b=0)
                xc_m, yc_m = x_c.mean(), y_c.mean()
                var_x = float(np.sum((x_c - xc_m) ** 2))
                cov_xy = float(np.sum((x_c - xc_m) * (y_c - yc_m)))
                reg = 2.0
                a_s = (cov_xy + reg * 1.0) / (var_x + reg)
                a_s = float(np.clip(a_s, 0.3, 3.0))
                b_s = yc_m - a_s * xc_m
                ms = subjects == s
                s_cal[ms] = a_s * exp_score_all[ms] + b_s
            eval_m = ~cal_mask
            p5 = np.clip(np.rint(s_cal[eval_m]), 0, 4).astype(np.int64)
            bin_s = s_cal[eval_m] / 4.0
            draws.append(compute_metrics_from_scores(y[eval_m], p5, bin_s, bin_pred=(bin_s >= 0.5).astype(np.int64)))
        results[f"all5_affine_{k}shot"] = _avg_dicts(draws)

    # 7. Per-subject class-prototype residual adapter on logits (BL1+PA4 anchor delta!)
    #    Directly rescales each subject's class prior bias from k labeled BL1 & PA4 clips
    for k in [1, 3, 5]:
        draws = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            cal_mask = np.zeros(len(y), dtype=bool)
            s_cal = exp_score_all.copy()
            for s in u_subjs:
                c0 = rng.choice(subj_cls_idx[s][0], size=k, replace=False)
                c4 = rng.choice(subj_cls_idx[s][4], size=k, replace=False)
                cal_mask[c0] = True
                cal_mask[c4] = True
                ms = subjects == s
                # Compute subject binary separation shift only for binary triage
                p_all = softmax(logits[ms])
                p0 = float((p_all[:, 4] / np.maximum(p_all[:, 0] + p_all[:, 4], 1e-12))[np.isin(np.where(ms)[0], c0)].mean())
                p4 = float((p_all[:, 4] / np.maximum(p_all[:, 0] + p_all[:, 4], 1e-12))[np.isin(np.where(ms)[0], c4)].mean())
                mid = 0.5 * (p0 + p4)
                # Center binary threshold at subject's own midpoint between BL1 and PA4
                s_cal[ms] = (p_all[:, 4] / np.maximum(p_all[:, 0] + p_all[:, 4], 1e-12)) - (mid - 0.5)
            eval_m = ~cal_mask
            p5_orig = np.argmax(softmax(logits[eval_m]), axis=1)
            bin_s = s_cal[eval_m]
            draws.append(compute_metrics_from_scores(y[eval_m], p5_orig, bin_s, bin_pred=(bin_s >= 0.5).astype(np.int64)))
        results[f"bl1_pa4_bin_midpoint_{k}shot"] = _avg_dicts(draws)

    return results


def run_few_shot_feature_calibration(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    seed: int = 42,
) -> Dict[str, Dict]:
    """
    True end-to-end few-shot check on cached v3 72-d features:
    For each held-out subject (77-fold LOSO), train global Ridge on 76 subjects,
    then compare 0-shot vs k-shot BL1+PA4 affine calibration on the target subject's
    remaining untouched clips.
    """
    oof_ord, oof_cls = ridge_group_cv(X, y, subjects, lam=200.0)
    bin_raw = ridge_binary_group_cv(X, y, subjects, lam=200.0)
    base = eval_ridge_outputs(y, oof_ord, oof_cls, bin_raw, subjects)

    rng = np.random.default_rng(seed)
    u_subjs = np.unique(subjects)
    out = {"0shot_loso_72d": base}
    for k in [1, 3, 5, 10]:
        cal_mask = np.zeros(len(y), dtype=bool)
        ord_cal = oof_ord.copy()
        bin_cal = bin_raw.copy()
        for s in u_subjs:
            ms = subjects == s
            c0 = rng.choice(np.where(ms & (y == 0))[0], size=k, replace=False)
            c4 = rng.choice(np.where(ms & (y == 4))[0], size=k, replace=False)
            cal_mask[c0] = True
            cal_mask[c4] = True
            mu0, mu4 = float(oof_ord[c0].mean()), float(oof_ord[c4].mean())
            if mu4 - mu0 > 0.25:
                a = float(np.clip(4.0 / (mu4 - mu0), 0.4, 3.0))
                b = -a * mu0
                ord_cal[ms] = 0.8 * (a * oof_ord[ms] + b) + 0.2 * oof_ord[ms]
            b0, b4 = float(bin_raw[c0].mean()), float(bin_raw[c4].mean())
            bin_cal[ms] = bin_raw[ms] - (0.5 * (b0 + b4) - 0.5)
        em = ~cal_mask
        p5 = np.clip(np.rint(ord_cal[em]), 0, 4).astype(np.int64)
        out[f"bl1_pa4_affine_{k}shot_loso_72d"] = compute_metrics_from_scores(
            y[em], p5, bin_cal[em], bin_pred=(bin_cal[em] >= 0.5).astype(np.int64)
        )
    return out


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt_row(label: str, m: Dict) -> str:
    return (
        f"| {label:<36} | {m['bin_acc']*100:6.2f}% | {m['bin_auroc']:6.4f} | "
        f"{m['acc3']*100:6.2f}% | {m['acc5']*100:6.2f}% | {m['macro_f1']:6.4f} | "
        f"{m['pa2_f1']:6.4f} | {m['qwk']:+7.4f} |"
    )


def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 26,000-clip manifest, v3 features, and 6-model CV5 OOF logits...", flush=True)
    data = load_all_data()
    t_load = time.time() - t_start
    print(f"Loaded in {t_load:.2f}s.\n", flush=True)

    man_subjs, man_y = data["man_subjs"], data["man_y"]
    oof_subjs, oof_y, oof_fold = data["oof_subjs"], data["oof_y"], data["oof_fold"]
    subj_folds_man = make_subject_folds(man_subjs, n_folds=5, seed=42)
    rand_folds_man = make_random_clip_folds(len(man_y), n_folds=5, seed=42)
    rand_folds_oof = make_random_clip_folds(len(oof_y), n_folds=5, seed=42)

    # Stacked 30-d logits across all 6 CV5 models
    model_names = ["v2_MM", "v2_3D", "v2_Swin", "v3_MM", "v3_3D", "v3_Swin"]
    L_stack = np.concatenate([data["logits_by_model"][k] for k in model_names], axis=1)
    # Simple equal-average 6-model ensemble logits (matches CV5 ensemble)
    L_ens6 = np.mean([data["logits_by_model"][k] for k in model_names], axis=0)
    L_ens_v2 = np.mean([data["logits_by_model"][k] for k in ["v2_MM", "v2_3D", "v2_Swin"]], axis=0)
    L_ens_v3 = np.mean([data["logits_by_model"][k] for k in ["v3_MM", "v3_3D", "v3_Swin"]], axis=0)

    # =========================================================================
    # EXPERIMENT #3: TRUE 77-FOLD LEAVE-ONE-SUBJECT-OUT (LOSO)
    # =========================================================================
    t3 = time.time()
    print("=" * 95)
    print("EXPERIMENT #3: TRUE 77-FOLD LEAVE-ONE-SUBJECT-OUT (LOSO) — ALL 77 SUBJECTS / 26,000 CLIPS")
    print("=" * 95)

    loso_results: Dict[str, Dict] = {}
    feat_sets = [
        ("v3_raw_pain_aus_36d", data["f_au_raw"], 300.0),
        ("v3_norm_pain_aus_36d", data["f_au_norm"], 300.0),
        ("v3_subj_bio_36d", data["f_bio"], 300.0),
        ("v3_bio_plus_aus_72d", data["f_comb"], 500.0),
    ]
    for label, X, lam in feat_sets:
        oof_o, oof_c = ridge_group_cv(X, man_y, man_subjs, lam=lam)
        bin_s = ridge_binary_group_cv(X, man_y, man_subjs, lam=lam)
        m = eval_ridge_outputs(man_y, oof_o, oof_c, bin_s, subjects=man_subjs)
        loso_results[f"loso_ridge_{label}"] = m

    # Exact L2 Logistic Regression (binary BL1 vs PA4) on 72-d v3 features (77 folds!)
    bin_lr_72 = logreg_binary_group_cv(data["f_comb"], man_y, man_subjs, lam=50.0, max_iter=10)
    oof_o_72, oof_c_72 = ridge_group_cv(data["f_comb"], man_y, man_subjs, lam=500.0)
    m_lr72 = compute_metrics_from_scores(
        man_y, np.argmax(oof_c_72, axis=1), bin_lr_72, bin_pred=(bin_lr_72 >= 0.5).astype(np.int64),
        probs5=softmax(oof_c_72 * 4.0), subjects=man_subjs,
    )
    loso_results["loso_logreg_v3_bio_plus_aus_72d"] = m_lr72

    # 77-fold LOSO stacking on v2+v3 6-model OOF logits (30-d)
    oof_o_st, oof_c_st = ridge_group_cv(L_stack, oof_y, oof_subjs, lam=1000.0)
    bin_s_st = ridge_binary_group_cv(L_stack, oof_y, oof_subjs, lam=1000.0)
    loso_results["loso_ridge_stack_v2v3_30d"] = eval_ridge_outputs(oof_y, oof_o_st, oof_c_st, bin_s_st, subjects=oof_subjs)

    bin_lr_st = logreg_binary_group_cv(L_stack, oof_y, oof_subjs, lam=200.0, max_iter=10)
    loso_results["loso_logreg_stack_v2v3_30d"] = compute_metrics_from_scores(
        oof_y, np.argmax(oof_c_st, axis=1), bin_lr_st, bin_pred=(bin_lr_st >= 0.5).astype(np.int64),
        probs5=softmax(oof_c_st * 4.0), subjects=oof_subjs,
    )

    # Also store the 6-model simple average baseline for direct reference
    loso_results["cv5_simple_avg_v2v3_6model"] = eval_logits_metrics(L_ens6, oof_y, oof_subjs)
    loso_results["cv5_simple_avg_v2_3model"] = eval_logits_metrics(L_ens_v2, oof_y, oof_subjs)
    loso_results["cv5_simple_avg_v3_3model"] = eval_logits_metrics(L_ens_v3, oof_y, oof_subjs)

    t3_elapsed = time.time() - t3
    print(f"| {'Model / Feature Set (77-Fold LOSO)':<36} | {'BinAcc':>7} | {'AUROC':>6} | {'3-Cls':>7} | {'5-Cls':>7} | {'MacF1':>6} | {'PA2F1':>6} | {'QWK':>7} |")
    print("|" + "-" * 38 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 9 + "|")
    for k, m in loso_results.items():
        print(fmt_row(k, m))
    print(f"\n[Exp #3 runtime: {t3_elapsed:.2f}s]\n", flush=True)

    # =========================================================================
    # EXPERIMENT #4: HOLD-OUT CALIBRATION / FEW-SHOT SUBJECT ADAPTATION
    # =========================================================================
    t4 = time.time()
    print("=" * 95)
    print("EXPERIMENT #4: HOLD-OUT CALIBRATION / FEW-SHOT SUBJECT ADAPTATION [SEPARATE FROM ZERO-SHOT!]")
    print("=" * 95)
    cal_ens6 = run_few_shot_logit_calibration(L_ens6, oof_y, oof_subjs)
    cal_swin_v2 = run_few_shot_logit_calibration(data["logits_by_model"]["v2_Swin"], oof_y, oof_subjs, seeds=[42, 43, 44])
    cal_feat_72 = run_few_shot_feature_calibration(data["f_comb"], man_y, man_subjs)
    t4_elapsed = time.time() - t4

    print("\n--- 6-Model v2+v3 Ensemble (all 77 subjects, 5 random calibration draws per k) ---")
    print(f"| {'Calibration Protocol':<36} | {'BinAcc':>7} | {'AUROC':>6} | {'3-Cls':>7} | {'5-Cls':>7} | {'MacF1':>6} | {'PA2F1':>6} | {'QWK':>7} |")
    print("|" + "-" * 38 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 9 + "|")
    show_keys = [
        "0shot_raw",
        "0shot_unsupervised_center",
        "bl1_only_1shot", "bl1_only_3shot", "bl1_only_5shot", "bl1_only_10shot",
        "bl1_pa4_affine_1shot", "bl1_pa4_affine_3shot", "bl1_pa4_affine_5shot", "bl1_pa4_affine_10shot",
        "bl1_pa4_logitshift_5shot",
        "bl1_pa4_bin_midpoint_5shot",
        "all5_bias_1shot", "all5_bias_5shot",
        "all5_affine_1shot", "all5_affine_3shot", "all5_affine_5shot",
    ]
    for k in show_keys:
        print(fmt_row(k, cal_ens6[k]))

    print("\n--- Cached v3 72-d Features (Bio + Pain AUs, 77-Fold LOSO -> BL1+PA4 calibration) ---")
    print(f"| {'Calibration Protocol':<36} | {'BinAcc':>7} | {'AUROC':>6} | {'3-Cls':>7} | {'5-Cls':>7} | {'MacF1':>6} | {'PA2F1':>6} | {'QWK':>7} |")
    print("|" + "-" * 38 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 9 + "|")
    for k, m in cal_feat_72.items():
        print(fmt_row(k, m))
    print(f"\n[Exp #4 runtime: {t4_elapsed:.2f}s]\n", flush=True)

    # =========================================================================
    # EXPERIMENT #5: RANDOM CLIP HOLD-OUT [IDENTITY-LEAKAGE DIAGNOSTIC ONLY!]
    # =========================================================================
    t5 = time.time()
    print("=" * 95)
    print("EXPERIMENT #5: RANDOM CLIP HOLD-OUT [IDENTITY-LEAKAGE DIAGNOSTIC ONLY — NOT REAL ACCURACY!]")
    print("=" * 95)

    leakage_results: Dict[str, Dict] = {}
    compare_sets = [
        ("raw_pain_aus_36d", data["f_au_raw"], man_y, man_subjs, subj_folds_man, rand_folds_man, 300.0),
        ("norm_pain_aus_36d", data["f_au_norm"], man_y, man_subjs, subj_folds_man, rand_folds_man, 300.0),
        ("subj_bio_36d", data["f_bio"], man_y, man_subjs, subj_folds_man, rand_folds_man, 300.0),
        ("bio_plus_aus_72d", data["f_comb"], man_y, man_subjs, subj_folds_man, rand_folds_man, 500.0),
        ("v2v3_stack_logits_30d", L_stack, oof_y, oof_subjs, oof_fold, rand_folds_oof, 1000.0),
    ]
    print(f"| {'Feature Set / Split':<36} | {'BinAcc':>7} | {'AUROC':>6} | {'3-Cls':>7} | {'5-Cls':>7} | {'MacF1':>6} | {'PA2F1':>6} | {'QWK':>7} |")
    print("|" + "-" * 38 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 8 + "|" + "-" * 8 + "|" + "-" * 9 + "|")
    for label, X, y, subjs, sfolds, rfolds, lam in compare_sets:
        # 5-fold Subject-Independent CV
        o_s, c_s = ridge_group_cv(X, y, sfolds, lam=lam)
        b_s = ridge_binary_group_cv(X, y, sfolds, lam=lam)
        m_sub = eval_ridge_outputs(y, o_s, c_s, b_s)

        # 5-fold Random Clip Hold-Out (LEAKY!)
        o_r, c_r = ridge_group_cv(X, y, rfolds, lam=lam)
        b_r = ridge_binary_group_cv(X, y, rfolds, lam=lam)
        m_rnd = eval_ridge_outputs(y, o_r, c_r, b_r)

        leakage_results[label] = {
            "subject_cv5": m_sub,
            "random_clip_cv5_LEAKY": m_rnd,
            "inflation_delta": {
                "bin_acc": m_rnd["bin_acc"] - m_sub["bin_acc"],
                "bin_auroc": m_rnd["bin_auroc"] - m_sub["bin_auroc"],
                "acc3": m_rnd["acc3"] - m_sub["acc3"],
                "acc5": m_rnd["acc5"] - m_sub["acc5"],
                "macro_f1": m_rnd["macro_f1"] - m_sub["macro_f1"],
                "qwk": m_rnd["qwk"] - m_sub["qwk"],
            },
        }
        print(fmt_row(f"{label} [Subj-CV5]", m_sub))
        print(fmt_row(f"{label} [LEAKY Rand]", m_rnd))

    # Subject-ID linear probe (77 classes; chance = 1.30%)
    _, subj_ids = np.unique(man_subjs, return_inverse=True)
    probe_raw_au = ridge_multiclass_probe(data["f_au_raw"], subj_ids, rand_folds_man, lam=10.0)
    probe_norm_au = ridge_multiclass_probe(data["f_au_norm"], subj_ids, rand_folds_man, lam=10.0)
    probe_bio = ridge_multiclass_probe(data["f_bio"], subj_ids, rand_folds_man, lam=10.0)
    probe_comb = ridge_multiclass_probe(data["f_comb"], subj_ids, rand_folds_man, lam=10.0)
    _, subj_ids_oof = np.unique(oof_subjs, return_inverse=True)
    probe_logits = ridge_multiclass_probe(L_stack, subj_ids_oof, rand_folds_oof, lam=10.0)
    t5_elapsed = time.time() - t5

    identity_probe = {
        "chance_77_subjects": 1.0 / 77.0,
        "raw_pain_aus_36d": probe_raw_au,
        "norm_pain_aus_36d": probe_norm_au,
        "subj_bio_36d": probe_bio,
        "bio_plus_aus_72d": probe_comb,
        "v2v3_stack_logits_30d": probe_logits,
    }
    print("\n--- 77-Way Subject-Identity Probe (5-fold random clip split; random chance = 1.30%) ---")
    for k, v in identity_probe.items():
        print(f"  {k:<28}: {v*100:6.2f}%")
    print(f"\n[Exp #5 runtime: {t5_elapsed:.2f}s]", flush=True)

    total_elapsed = time.time() - t_start
    print(f"\nTOTAL WALL-CLOCK RUNTIME: {total_elapsed:.2f}s")

    report = {
        "meta": {
            "clips": int(len(man_y)),
            "subjects": int(len(np.unique(man_subjs))),
            "timings_sec": {
                "load": round(t_load, 2),
                "exp3_loso_77": round(t3_elapsed, 2),
                "exp4_few_shot_calibration": round(t4_elapsed, 2),
                "exp5_random_clip_leakage_diagnostic": round(t5_elapsed, 2),
                "total": round(total_elapsed, 2),
            },
        },
        "exp3_loso_77_subject_independent": loso_results,
        "exp4_subject_adaptive_calibration_NOT_ZERO_SHOT": {
            "v2v3_6model_ensemble": cal_ens6,
            "v2_videoSwin": cal_swin_v2,
            "v3_cached_72d_loso": cal_feat_72,
        },
        "exp5_random_clip_IDENTITY_LEAKAGE_DIAGNOSTIC": {
            "comparisons": leakage_results,
            "subject_id_probe_77way": identity_probe,
        },
    }
    json_path = OUT_DIR / "holdout_suite_report.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report -> {json_path}")


if __name__ == "__main__":
    main()
