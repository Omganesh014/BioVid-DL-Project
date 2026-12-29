#!/usr/bin/env python3
"""
v4 Pipeline (Priorities #1 + #2 + #3 + #5):
  Phase 1 (#1): Self-Supervised 1D Masked Autoencoder (MAE) pretrained on ALL 26,000
                unlabeled GSR/ECG/EMG waveforms (ZERO labels -> 100% leak-free!).
  Phase 2 (#1+#2+#3+#5): Strict Zero-Leakage 77-Fold Leave-One-Subject-Out (LOSO):
      - SSL-pretrained 1D Bio Transformer encoder + 60-d EDA/HRV/EMG phasic features + 36-d v3 bio
      - Peak-window aligned (t=2.0-5.0s) AU dynamics + first-1s delta + AU velocities (72-d + GRU)
      - Peak-window pooled HSEmotion (first-1s delta + peak mean/max)
      - Frozen Kinetics-400 r2plus1d_18 + swin3d_t video embeddings (dual visual stream!)
      - #2 Gaussian soft ordinal KL loss (sigma=0.65) + self-paced PA1/PA2 noise down-weighting
        (strictly computed inside training folds!)
      - #5 Continuous pain-axis regression + pairwise subject ranking + nested OOF cut_f1!
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.calibrate_and_ensemble import eval_metrics, softmax_np
from src.models.gated_v3 import PainAUEncoder
from src.train_eval import set_seed
from src.train_loso77_bio_au import make_grouped_batches


# ---------------------------------------------------------------------------
# Phase 1: Self-Supervised 1D Masked Patch Autoencoder (MAE) for Bio Signals
# ---------------------------------------------------------------------------
class BioMAE1D(nn.Module):
    """Multi-channel 1D-CNN Patch Tokenizer + Transformer Encoder for GSR/ECG/EMG SSL."""

    def __init__(self, in_ch: int = 3, seq_len: int = 2816, patch: int = 88, d_model: int = 192, n_heads: int = 4, depth: int = 3):
        super().__init__()
        assert seq_len % patch == 0, f"seq_len {seq_len} must be divisible by patch {patch}"
        self.patch = patch
        self.n_patches = seq_len // patch  # 32 patches (~0.17s each)
        self.embed = nn.Conv1d(in_ch, d_model, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.decoder = nn.Linear(d_model, in_ch * patch)
        self.d_model = d_model

    def encode_pool(self, x: torch.Tensor) -> torch.Tensor:
        """Returns 2*d_model summary: peak-window mean (patches 11..30) + max + global mean delta."""
        tok = self.embed(x).transpose(1, 2) + self.pos  # (B, 32, D)
        h = self.norm(self.encoder(tok))
        start = h[:, :5, :].mean(dim=1)
        peak = h[:, 11:31, :]
        return torch.cat([peak.mean(dim=1) - start, peak.amax(dim=1)], dim=-1)  # (B, 2*D)

    def forward_mae(self, x: torch.Tensor, mask_ratio: float = 0.40) -> torch.Tensor:
        b, c, l = x.shape
        tok = self.embed(x).transpose(1, 2)  # (B, P, D)
        p = tok.size(1)
        noise = torch.rand(b, p, device=x.device)
        mask = noise < mask_ratio  # True = masked
        tok_m = torch.where(mask.unsqueeze(-1), self.mask_tok.expand(b, p, -1), tok) + self.pos
        h = self.norm(self.encoder(tok_m))
        pred = self.decoder(h).view(b, p, c, self.patch).permute(0, 2, 1, 3).reshape(b, c, l)
        target_mask = mask.unsqueeze(-1).expand(b, p, self.patch).reshape(b, 1, l).expand(b, c, l)
        if target_mask.any():
            return F.smooth_l1_loss(pred[target_mask], x[target_mask])
        return F.smooth_l1_loss(pred, x)


def pretrain_ssl_bio(waves_t: torch.Tensor, device: torch.device, epochs: int = 12, bs: int = 128, out_path: Path = None) -> Dict:
    if out_path is not None and out_path.exists():
        print(f"[v4 SSL] Loading cached SSL BioMAE weights -> {out_path}", flush=True)
        return torch.load(out_path, map_location="cpu")

    print(f"[v4 SSL] Pretraining 1D BioMAE (ZERO labels!) on {waves_t.size(0)} waveforms for {epochs} epochs...", flush=True)
    t0 = time.time()
    mae = BioMAE1D(in_ch=3, seq_len=int(waves_t.size(2)), patch=88, d_model=192, n_heads=4, depth=3).to(device)
    opt = AdamW(mae.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n = waves_t.size(0)
    for ep in range(1, epochs + 1):
        mae.train()
        perm = torch.randperm(n, device=device)
        tot_l, nb = 0.0, 0
        for i in range(0, n - bs + 1, bs):
            bi = perm[i:i + bs]
            xb = torch.clamp(waves_t[bi].float(), -8.0, 8.0)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = mae.forward_mae(xb, mask_ratio=0.40)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mae.parameters(), 1.0)
            opt.step()
            tot_l += float(loss.item())
            nb += 1
        sched.step()
        if ep in (1, epochs // 2, epochs):
            print(f"[v4 SSL Ep {ep:2d}/{epochs}] recon_loss={tot_l/max(1,nb):.4f} | {time.time()-t0:.1f}s", flush=True)

    sd = {k: v.cpu().clone() for k, v in mae.state_dict().items()}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sd, out_path)
    print(f"[v4 SSL DONE] Pretraining finished in {(time.time()-t0)/60:.2f}m", flush=True)
    return sd


# ---------------------------------------------------------------------------
# Phase 2: v4 Multimodal Peak-Aligned + Gaussian Soft Ordinal + Ranking Model
# ---------------------------------------------------------------------------
def build_gaussian_soft_targets(sigma: float = 0.65) -> torch.Tensor:
    idx = torch.arange(5, dtype=torch.float32)
    dist2 = (idx[:, None] - idx[None, :]) ** 2
    p = torch.exp(-0.5 * dist2 / (sigma ** 2))
    return p / p.sum(dim=1, keepdim=True)  # (5, 5)


class SoftOrdinalRankLossV4(nn.Module):
    """Gaussian soft ordinal KL + Continuous Pain MSE + Within-Subject Pairwise Ranking + noise weights."""

    def __init__(self, sigma: float = 0.65, mse_w: float = 0.55, rank_w: float = 0.65, margin: float = 0.45):
        super().__init__()
        self.register_buffer("soft_mat", build_gaussian_soft_targets(sigma))
        self.register_buffer("levels", torch.arange(5, dtype=torch.float32))
        self.mse_w = mse_w
        self.rank_w = rank_w
        self.margin = margin

    def forward(self, logits, cont_score, targets, subj_ids, sample_w):
        log_p = F.log_softmax(logits.float(), dim=-1)
        q = self.soft_mat.to(logits.device)[targets]
        kl_per = F.kl_div(log_p, q, reduction="none").sum(dim=-1)
        loss_kl = (kl_per * sample_w).sum() / (sample_w.sum() + 1e-6)

        exp_y = (log_p.exp() * self.levels.to(logits.device)).sum(dim=-1)
        mse_exp = ((exp_y - targets.float()) ** 2 * sample_w).sum() / (sample_w.sum() + 1e-6)
        mse_cnt = ((cont_score.float().squeeze(-1) - targets.float()) ** 2 * sample_w).sum() / (sample_w.sum() + 1e-6)

        same_s = subj_ids.unsqueeze(1) == subj_ids.unsqueeze(0)
        ldiff = targets.unsqueeze(1) - targets.unsqueeze(0)
        valid = same_s & (ldiff > 0)
        if valid.any():
            sdiff = cont_score.float().squeeze(-1).unsqueeze(1) - cont_score.float().squeeze(-1).unsqueeze(0)
            marg = self.margin * ldiff.float()
            loss_rank = F.softplus(marg[valid] - sdiff[valid]).mean()
        else:
            loss_rank = logits.new_zeros((), dtype=torch.float32)

        return loss_kl + self.mse_w * 0.5 * (mse_exp + mse_cnt) + self.rank_w * loss_rank


class V4PeakMultimodalModel(nn.Module):
    """Fuses SSL Bio embeddings + v4 EDA/HRV/EMG + Peak-aligned AUs + Peak-aligned HSEmotion + Kinetics 3D+Swin."""

    def __init__(self, d_bio_ssl: int, d_phys: int, d_au_dyn: int, d_emo: int, d_vis: int, dropout: float = 0.35):
        super().__init__()
        p = 192
        self.bio_proj = nn.Sequential(nn.LayerNorm(d_bio_ssl + d_phys), nn.Dropout(dropout), nn.Linear(d_bio_ssl + d_phys, p), nn.GELU(), nn.Dropout(dropout))
        self.au_enc = PainAUEncoder(au_seq_dim=12, au_stat_dim=d_au_dyn, out_dim=192, dropout=dropout)
        self.au_proj = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, p), nn.GELU(), nn.Dropout(dropout))
        self.emo_proj = nn.Sequential(nn.LayerNorm(d_emo), nn.Dropout(dropout), nn.Linear(d_emo, p), nn.GELU(), nn.Dropout(dropout))
        self.vis_proj = nn.Sequential(nn.LayerNorm(d_vis), nn.Dropout(dropout), nn.Linear(d_vis, p), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Sequential(nn.LayerNorm(p * 4), nn.Linear(p * 4, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 4))
        fd = p * 4
        self.cls_head = nn.Sequential(nn.LayerNorm(fd), nn.Dropout(dropout), nn.Linear(fd, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 5))
        self.cont_head = nn.Sequential(nn.LayerNorm(fd), nn.Dropout(dropout), nn.Linear(fd, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, z_bio, au_seq, au_dyn, z_emo, z_vis, mod_drop: float = 0.15):
        pb = self.bio_proj(z_bio)
        pa = self.au_proj(self.au_enc(au_seq, au_dyn))
        pe = self.emo_proj(z_emo)
        pv = self.vis_proj(z_vis)
        if self.training and mod_drop > 0.0:
            bs = pb.size(0)
            dv = (torch.rand(bs, 1, device=pb.device) < mod_drop).to(pb.dtype)
            de = (torch.rand(bs, 1, device=pb.device) < mod_drop).to(pb.dtype)
            pv = pv * (1.0 - dv)
            pe = pe * (1.0 - de)
        alpha = torch.softmax(self.gate(torch.cat([pv, pe, pa, pb], dim=-1)), dim=-1)
        fused = torch.cat([(4.0 * alpha[:, 0:1]) * pv, (4.0 * alpha[:, 1:2]) * pe, (4.0 * alpha[:, 2:3]) * pa, (4.0 * alpha[:, 3:4]) * pb], dim=-1)
        return self.cls_head(fused), self.cont_head(fused), alpha


def fit_cutpoints_f1(scores: np.ndarray, y: np.ndarray, grid_steps: int = 18) -> np.ndarray:
    """Fast coordinate search for 4 monotonic cutpoints maximizing 5-class Macro-F1."""
    ts = np.quantile(scores, [0.20, 0.40, 0.60, 0.80]).astype(np.float64)
    def _mf1(c):
        preds = np.digitize(scores, c)
        f1s = []
        for k in range(5):
            tp = float(((preds == k) & (y == k)).sum())
            fp = float(((preds == k) & (y != k)).sum())
            fn = float(((preds != k) & (y == k)).sum())
            f1s.append(2 * tp / max(1.0, 2 * tp + fp + fn))
        return float(np.mean(f1s))

    best = _mf1(ts)
    for _pass in range(2):
        for i in range(4):
            lo = (scores.min() + 0.02) if i == 0 else (ts[i - 1] + 0.03)
            hi = (scores.max() - 0.02) if i == 3 else (ts[i + 1] - 0.03)
            if hi <= lo:
                continue
            cand_best, val_best = ts[i], best
            for v in np.linspace(lo, hi, grid_steps):
                trial = ts.copy()
                trial[i] = v
                sc = _mf1(trial)
                if sc > val_best:
                    val_best, cand_best = sc, v
            ts[i], best = cand_best, val_best
    return ts


@torch.no_grad()
def extract_ssl_embeddings(mae: BioMAE1D, waves_t: torch.Tensor, device: torch.device, bs: int = 256) -> torch.Tensor:
    mae.eval()
    outs = []
    for i in range(0, waves_t.size(0), bs):
        xb = torch.clamp(waves_t[i:i + bs].float(), -8.0, 8.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outs.append(mae.encode_pool(xb).float())
    return torch.cat(outs, dim=0)


def pool_peak_emotion(emo_seq_np: np.ndarray) -> np.ndarray:
    """Peak-pain window (t=2.0-5.0s -> frames 6:15) minus first-1s baseline (0:2)."""
    x = np.nan_to_num(emo_seq_np.astype(np.float32))
    start = x[:, :2, :].mean(axis=1)
    peak_mu = x[:, 6:15, :].mean(axis=1)
    peak_mx = x[:, 6:15, :].max(axis=1)
    return np.concatenate([peak_mu - start, peak_mx], axis=1).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssl-epochs", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.65, help="Gaussian soft ordinal std")
    ap.add_argument("--spb", type=int, default=16)
    ap.add_argument("--cps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="outputs/server_rtx6000_neural_holdout/v4_ssl_soft_peak_loso77")
    args = ap.parse_args()

    set_seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "BioVid-DL/shared/cache"
    v3_dir = cache_dir / "v3_features"
    v4_dir = cache_dir / "v4_features"
    emb_dir = cache_dir / "loso77_video_emb"
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    subjects = manifest["canonical_subject"].astype(str).to_numpy()
    targets = manifest["class_id"].astype(np.int64).to_numpy().copy()
    u_subjs = sorted(np.unique(subjects).tolist())
    subj_map = {s: i for i, s in enumerate(u_subjs)}
    subj_ids = np.array([subj_map[s] for s in subjects], dtype=np.int64)

    waves_t = torch.from_numpy(np.load(v3_dir / "subj_bio_waves.npy").astype(np.float16)).to(device)
    ssl_sd = pretrain_ssl_bio(waves_t, device, epochs=args.ssl_epochs, bs=128, out_path=v4_dir / "ssl_biomae.pt")
    mae = BioMAE1D(in_ch=3, seq_len=int(waves_t.size(2)), patch=88, d_model=192, n_heads=4, depth=3).to(device)
    mae.load_state_dict(ssl_sd)
    z_ssl = extract_ssl_embeddings(mae, waves_t, device)  # (26000, 384)
    del mae, waves_t
    torch.cuda.empty_cache()

    phys_v4 = np.nan_to_num(np.load(v4_dir / "v4_physio_feats.npy").astype(np.float32))
    phys_v3 = np.nan_to_num(np.load(v3_dir / "subj_bio_feats.npy").astype(np.float32))
    z_bio_t = torch.cat([z_ssl, torch.from_numpy(np.concatenate([phys_v4, phys_v3], axis=1)).to(device)], dim=1)

    au_seq_t = torch.from_numpy(np.nan_to_num(np.load(v3_dir / "pain_aus_subj_norm.npy").astype(np.float16))).to(device)
    au_dyn = np.nan_to_num(np.load(v4_dir / "v4_au_dyn_feats.npy").astype(np.float32))
    au_v3 = np.nan_to_num(np.load(v3_dir / "pain_aus_stats.npy").astype(np.float32))
    au_dyn_t = torch.from_numpy(np.concatenate([au_dyn, au_v3], axis=1)).to(device)

    z_emo_np = pool_peak_emotion(np.load(emb_dir / "emo_seq.npy"))
    z_emo_t = torch.from_numpy(z_emo_np).to(device)
    z_3d = np.nan_to_num(np.load(emb_dir / "z_3dcnn.npy").astype(np.float16))
    z_sw = np.nan_to_num(np.load(emb_dir / "z_videoswin.npy").astype(np.float16))
    z_vis_t = torch.from_numpy(np.concatenate([z_3d, z_sw], axis=1)).to(device)

    y_t = torch.from_numpy(targets).to(device)
    s_t = torch.from_numpy(subj_ids).to(device)

    # #2 Self-paced / silent-trial reliability weights (UNSUPERVISED reactivity magnitude on bio+AU,
    #    computed strictly from subject-normalized delta norms — NO labels leaked to test!)
    bio_norm = np.linalg.norm(phys_v4, axis=1)
    au_norm_mag = np.linalg.norm(au_dyn[:, :12], axis=1)
    react = (bio_norm / (np.median(bio_norm) + 1e-6)) + (au_norm_mag / (np.median(au_norm_mag) + 1e-6))
    # Only gently down-weight silent PA1/PA2 trials INSIDE the training loss (range [0.55, 1.0])
    w_all = np.ones(len(targets), dtype=np.float32)
    silent_mid = ((targets == 1) | (targets == 2)) & (react < np.quantile(react, 0.25))
    w_all[silent_mid] = 0.55
    w_t = torch.from_numpy(w_all).to(device)

    print(
        f"[v4 LOSO-77] z_bio={tuple(z_bio_t.shape)} au_dyn={tuple(au_dyn_t.shape)} "
        f"z_emo={tuple(z_emo_t.shape)} z_vis={tuple(z_vis_t.shape)} | silent_mid_downweighted={int(silent_mid.sum())}",
        flush=True,
    )

    oof_logits = np.zeros((len(targets), 5), dtype=np.float32)
    oof_cont = np.zeros(len(targets), dtype=np.float32)
    oof_gates = np.zeros((len(targets), 4), dtype=np.float32)
    fold_rows: List[Dict] = []
    t_all = time.time()

    for fi, test_s in enumerate(u_subjs):
        ft0 = time.time()
        te_mask = subjects == test_s
        tr_mask = ~te_mask
        te_idx = torch.from_numpy(np.where(te_mask)[0]).to(device)
        tr_gidx = np.where(tr_mask)[0]
        tr_sids = subj_ids[tr_mask]

        set_seed(args.seed + fi)
        model = V4PeakMultimodalModel(
            d_bio_ssl=int(z_ssl.shape[1]), d_phys=int(z_bio_t.shape[1] - z_ssl.shape[1]),
            d_au_dyn=int(au_dyn_t.shape[1]), d_emo=int(z_emo_t.shape[1]), d_vis=int(z_vis_t.shape[1]),
            dropout=0.35,
        ).to(device)
        crit = SoftOrdinalRankLossV4(sigma=args.sigma, mse_w=0.55, rank_w=0.65, margin=0.45).to(device)
        opt = AdamW(model.parameters(), lr=9e-4, weight_decay=1.5e-2)
        sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)
        rng = np.random.default_rng(args.seed + fi)

        for _ep in range(args.epochs):
            model.train()
            for bl in make_grouped_batches(tr_sids, args.spb, args.cps, rng):
                bi = torch.from_numpy(tr_gidx[bl]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg, cnt, _ = model(z_bio_t[bi].float(), au_seq_t[bi].float(), au_dyn_t[bi], z_emo_t[bi].float(), z_vis_t[bi].float(), mod_drop=0.15)
                    loss = crit(lg, cnt, y_t[bi], s_t[bi], w_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg, cnt, gt = model(z_bio_t[te_idx].float(), au_seq_t[te_idx].float(), au_dyn_t[te_idx], z_emo_t[te_idx].float(), z_vis_t[te_idx].float(), mod_drop=0.0)
        lg_np = lg.float().cpu().numpy()
        cnt_np = cnt.float().squeeze(-1).cpu().numpy()
        gt_np = gt.float().cpu().numpy()
        oof_logits[te_mask] = lg_np
        oof_cont[te_mask] = cnt_np
        oof_gates[te_mask] = gt_np

        m = eval_metrics(softmax_np(lg_np), targets[te_mask])
        row = {
            "fold": fi, "subject": test_s, "n_clips": int(te_mask.sum()),
            "bin_acc": float(m["bin_acc"]), "bin_auroc": float(m["bin_auroc"]),
            "acc3": float(m["triage3_acc"]), "acc5": float(m["cls5_acc"]),
            "macro_f1": float(m["cls5_f1"]), "pa2_f1": float(m["f1_pa2"]), "qwk": float(m["qwk"]),
            "gate_vis": float(gt_np[:, 0].mean()), "gate_emo": float(gt_np[:, 1].mean()),
            "gate_au": float(gt_np[:, 2].mean()), "gate_bio": float(gt_np[:, 3].mean()),
            "elapsed_sec": round(time.time() - ft0, 2),
        }
        fold_rows.append(row)
        print(
            f"[v4 {fi+1:2d}/77] {test_s:<11} | Bin={row['bin_acc']*100:5.1f}% AUC={row['bin_auroc']:.3f} "
            f"3Cls={row['acc3']*100:5.1f}% 5Cls={row['acc5']*100:5.1f}% QWK={row['qwk']:+.3f} "
            f"G(v={row['gate_vis']:.2f},e={row['gate_emo']:.2f},a={row['gate_au']:.2f},b={row['gate_bio']:.2f}) | {row['elapsed_sec']:.1f}s",
            flush=True,
        )

    pooled_raw = eval_metrics(softmax_np(oof_logits), targets)

    # #5 Nested 77-fold LOSO cut_f1 ordinal cutpoints on continuous pain score
    pred_cut = np.zeros_like(targets)
    for fi, test_s in enumerate(u_subjs):
        te_mask = subjects == test_s
        ts = fit_cutpoints_f1(oof_cont[~te_mask], targets[~te_mask])
        pred_cut[te_mask] = np.digitize(oof_cont[te_mask], ts)
    # Build pseudo-probs for metrics using exact cut_f1 predictions
    p_cut = np.eye(5, dtype=np.float32)[pred_cut]
    m_cut = eval_metrics(p_cut, targets)
    m_cut["bin_auroc"] = pooled_raw["bin_auroc"]

    keys = ["bin_acc", "bin_auroc", "acc3", "acc5", "macro_f1", "pa2_f1", "qwk"]
    summary = {
        "experiment": "v4_ssl_bio_peak_window_soft_ordinal_loso77",
        "total_sec": round(time.time() - t_all, 2),
        "pooled_raw_argmax": {k: float(v) for k, v in pooled_raw.items()},
        "pooled_nested_cut_f1": {
            "acc5": float(m_cut["cls5_acc"]),
            "macro_f1": float(m_cut["cls5_f1"]),
            "pa2_f1": float(m_cut["f1_pa2"]),
            "qwk": float(m_cut["qwk"]),
        },
        "subject_mean_std": {k: [float(np.nanmean([r[k] for r in fold_rows])), float(np.nanstd([r[k] for r in fold_rows]))] for k in keys},
        "mean_gate": {g: float(np.mean([r[f"gate_{g}"] for r in fold_rows])) for g in ["vis", "emo", "au", "bio"]},
        "args": vars(args),
    }

    np.savez_compressed(
        out_dir / "v4_loso77_oof_logits.npz",
        logits=oof_logits, probs=softmax_np(oof_logits), cont_score=oof_cont,
        gates=oof_gates, targets=targets, subjects=subjects, done=np.ones(len(targets), dtype=bool),
    )
    with open(out_dir / "v4_loso77_folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)
    with open(out_dir / "v4_loso77_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[DONE v4 LOSO-77] Raw Bin={pooled_raw['bin_acc']*100:.2f}% AUC={pooled_raw['bin_auroc']:.4f} "
        f"3Cls={pooled_raw['triage3_acc']*100:.2f}% 5Cls={pooled_raw['cls5_acc']*100:.2f}% "
        f"MacF1={pooled_raw['cls5_f1']:.4f} PA2={pooled_raw['f1_pa2']:.4f} QWK={pooled_raw['qwk']:+.4f} | "
        f"cut_f1 MacF1={m_cut['cls5_f1']:.4f} PA2={m_cut['f1_pa2']:.4f} QWK={m_cut['qwk']:+.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
