#!/usr/bin/env python3
"""
v5 Priorities #1 + #3 + #4:
  - Full v4 Ablation Study (exact isolated contribution of each upgrade, 77-fold LOSO!)
      * ablate_ce_only          (flat CE, no soft ordinal, no ranking, no silent weight)
      * ablate_no_ssl           (drops SSL BioMAE embeddings)
      * ablate_no_physio_v4     (drops 60-d EDA/HRV/EMG phasic features)
      * ablate_no_au_peak       (drops 72-d peak-window AU dynamics)
      * ablate_sigma_050        (Gaussian soft ordinal sigma=0.50)
      * ablate_sigma_085        (Gaussian soft ordinal sigma=0.85)
  - Multi-Seed v4 (seeds 101, 202, 303 averaged -> variance reduction!)
  - v5_dinov2_gated (#1): augments/replaces weak Kinetics branch with frozen DINOv2-base peak embeddings
  - v5_crossattn_transformer (#4): FT-Transformer-style Cross-Modal Self-Attention over
    5 modality tokens [bio_ssl+phys, au_peak, emo_peak, dinov2_peak, kinetics_3d_swin]
"""
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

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
from src.train_v4_ssl_soft_loso77 import (
    BioMAE1D,
    SoftOrdinalRankLossV4,
    V4PeakMultimodalModel,
    extract_ssl_embeddings,
    fit_cutpoints_f1,
    pool_peak_emotion,
)


class V5CrossAttnFusionModel(nn.Module):
    """5-token Multimodal Self-Attention Transformer (bio, au, emo, dinov2, kinetics)."""

    def __init__(self, d_bio: int, d_au_dyn: int, d_emo: int, d_dino: int, d_kin: int, d_tok: int = 192, dropout: float = 0.35):
        super().__init__()
        self.tok_bio = nn.Sequential(nn.LayerNorm(d_bio), nn.Dropout(dropout), nn.Linear(d_bio, d_tok), nn.GELU())
        self.au_enc = PainAUEncoder(au_seq_dim=12, au_stat_dim=d_au_dyn, out_dim=192, dropout=dropout)
        self.tok_au = nn.Sequential(nn.LayerNorm(192), nn.Dropout(dropout), nn.Linear(192, d_tok), nn.GELU())
        self.tok_emo = nn.Sequential(nn.LayerNorm(d_emo), nn.Dropout(dropout), nn.Linear(d_emo, d_tok), nn.GELU())
        self.tok_dino = nn.Sequential(nn.LayerNorm(d_dino), nn.Dropout(dropout), nn.Linear(d_dino, d_tok), nn.GELU())
        self.tok_kin = nn.Sequential(nn.LayerNorm(d_kin), nn.Dropout(dropout), nn.Linear(d_kin, d_tok), nn.GELU())
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_tok) * 0.02)
        self.mod_pos = nn.Parameter(torch.randn(1, 6, d_tok) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_tok, nhead=4, dim_feedforward=d_tok * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.attn = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_tok * 2)
        self.cls_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_tok * 2, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 5))
        self.cont_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_tok * 2, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, z_bio, au_seq, au_dyn, z_emo, z_dino, z_kin, mod_drop: float = 0.15):
        b = z_bio.size(0)
        tb = self.tok_bio(z_bio)
        ta = self.tok_au(self.au_enc(au_seq, au_dyn))
        te = self.tok_emo(z_emo)
        td = self.tok_dino(z_dino)
        tk = self.tok_kin(z_kin)
        if self.training and mod_drop > 0.0:
            for tens in (te, td, tk):
                m = (torch.rand(b, device=tens.device) < mod_drop).to(tens.dtype).view(b, 1)
                tens.mul_(1.0 - m)
        cls = self.cls_tok.expand(b, -1, -1)
        seq = torch.cat([cls, torch.stack([tb, ta, te, td, tk], dim=1)], dim=1) + self.mod_pos
        h = self.attn(seq)
        # Concatenate [CLS] token + mean over modality tokens
        pooled = self.norm(torch.cat([h[:, 0, :], h[:, 1:, :].mean(dim=1)], dim=-1))
        return self.cls_head(pooled), self.cont_head(pooled)


def run_v4_variant(
    tag: str,
    z_bio_t: torch.Tensor,
    d_bio_ssl: int,
    au_seq_t: torch.Tensor,
    au_dyn_t: torch.Tensor,
    z_emo_t: torch.Tensor,
    z_vis_t: torch.Tensor,
    y_t: torch.Tensor,
    s_t: torch.Tensor,
    w_t: torch.Tensor,
    targets: np.ndarray,
    subjects: np.ndarray,
    subj_ids: np.ndarray,
    u_subjs: List[str],
    out_dir: Path,
    device: torch.device,
    epochs: int = 10,
    sigma: float = 0.65,
    ce_only: bool = False,
    seed: int = 42,
    save_npz: bool = True,
) -> Dict:
    t0 = time.time()
    oof_lg = np.zeros((len(targets), 5), dtype=np.float32)
    oof_cnt = np.zeros(len(targets), dtype=np.float32)
    oof_gates = np.zeros((len(targets), 4), dtype=np.float32)
    d_phys = int(z_bio_t.shape[1] - d_bio_ssl)
    d_bio_ssl_eff = max(0, d_bio_ssl)
    if d_bio_ssl_eff == 0:
        d_phys = int(z_bio_t.shape[1])

    for fi, test_s in enumerate(u_subjs):
        te = subjects == test_s
        tr = ~te
        te_idx = torch.from_numpy(np.where(te)[0]).to(device)
        tr_gidx = np.where(tr)[0]
        tr_sids = subj_ids[tr]
        set_seed(seed + fi)
        model = V4PeakMultimodalModel(
            d_bio_ssl=d_bio_ssl_eff, d_phys=d_phys,
            d_au_dyn=int(au_dyn_t.shape[1]), d_emo=int(z_emo_t.shape[1]), d_vis=int(z_vis_t.shape[1]),
            dropout=0.35,
        ).to(device)
        crit = SoftOrdinalRankLossV4(sigma=sigma, mse_w=0.55, rank_w=0.65, margin=0.45).to(device)
        opt = AdamW(model.parameters(), lr=9e-4, weight_decay=1.5e-2)
        sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        rng = np.random.default_rng(seed + fi)
        for _ep in range(epochs):
            model.train()
            for bl in make_grouped_batches(tr_sids, 16, 8, rng):
                bi = torch.from_numpy(tr_gidx[bl]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg, cnt, _ = model(z_bio_t[bi].float(), au_seq_t[bi].float(), au_dyn_t[bi], z_emo_t[bi].float(), z_vis_t[bi].float(), mod_drop=0.15)
                    if ce_only:
                        loss = F.cross_entropy(lg, y_t[bi])
                    else:
                        loss = crit(lg, cnt, y_t[bi], s_t[bi], w_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg, cnt, gt = model(z_bio_t[te_idx].float(), au_seq_t[te_idx].float(), au_dyn_t[te_idx], z_emo_t[te_idx].float(), z_vis_t[te_idx].float(), mod_drop=0.0)
        oof_lg[te] = lg.float().cpu().numpy()
        oof_cnt[te] = cnt.float().squeeze(-1).cpu().numpy()
        oof_gates[te] = gt.float().cpu().numpy()

    m = eval_metrics(softmax_np(oof_lg), targets)
    # Nested cut_f1 on cont_score (skip for ce_only where cont_head is untrained)
    if not ce_only:
        pc = np.zeros_like(targets)
        for test_s in u_subjs:
            te = subjects == test_s
            ts = fit_cutpoints_f1(oof_cnt[~te], targets[~te])
            pc[te] = np.digitize(oof_cnt[te], ts)
        mc = eval_metrics(np.eye(5, dtype=np.float32)[pc], targets)
        cut_info = {"acc5": float(mc["cls5_acc"]), "macro_f1": float(mc["cls5_f1"]), "pa2_f1": float(mc["f1_pa2"]), "qwk": float(mc["qwk"])}
    else:
        cut_info = {}

    if save_npz:
        np.savez_compressed(
            out_dir / f"{tag}_oof_logits.npz",
            logits=oof_lg, probs=softmax_np(oof_lg), cont_score=oof_cnt,
            gates=oof_gates, targets=targets, subjects=subjects, done=np.ones(len(targets), dtype=bool),
        )
    dt = time.time() - t0
    print(
        f"[{tag:<24}] Bin={m['bin_acc']*100:5.2f}% AUC={m['bin_auroc']:.4f} 3Cls={m['triage3_acc']*100:5.2f}% "
        f"5Cls={m['cls5_acc']*100:5.2f}% MacF1={m['cls5_f1']:.4f} QWK={m['qwk']:+.4f} "
        + (f"| cutQWK={cut_info['qwk']:+.4f} cutPA2={cut_info['pa2_f1']:.4f} " if cut_info else "")
        + f"| {dt/60:.1f}m",
        flush=True,
    )
    return {"tag": tag, "elapsed_sec": round(dt, 1), "raw": {k: float(v) for k, v in m.items()}, "nested_cut_f1": cut_info}


def run_crossattn_variant(
    tag: str,
    z_bio_t: torch.Tensor,
    au_seq_t: torch.Tensor,
    au_dyn_t: torch.Tensor,
    z_emo_t: torch.Tensor,
    z_dino_t: torch.Tensor,
    z_kin_t: torch.Tensor,
    y_t: torch.Tensor,
    s_t: torch.Tensor,
    w_t: torch.Tensor,
    targets: np.ndarray,
    subjects: np.ndarray,
    subj_ids: np.ndarray,
    u_subjs: List[str],
    out_dir: Path,
    device: torch.device,
    epochs: int = 12,
    seed: int = 42,
) -> Dict:
    t0 = time.time()
    oof_lg = np.zeros((len(targets), 5), dtype=np.float32)
    oof_cnt = np.zeros(len(targets), dtype=np.float32)
    for fi, test_s in enumerate(u_subjs):
        te = subjects == test_s
        tr = ~te
        te_idx = torch.from_numpy(np.where(te)[0]).to(device)
        tr_gidx = np.where(tr)[0]
        tr_sids = subj_ids[tr]
        set_seed(seed + fi)
        model = V5CrossAttnFusionModel(
            d_bio=int(z_bio_t.shape[1]), d_au_dyn=int(au_dyn_t.shape[1]),
            d_emo=int(z_emo_t.shape[1]), d_dino=int(z_dino_t.shape[1]), d_kin=int(z_kin_t.shape[1]),
            d_tok=192, dropout=0.35,
        ).to(device)
        crit = SoftOrdinalRankLossV4(sigma=0.65, mse_w=0.55, rank_w=0.65, margin=0.45).to(device)
        opt = AdamW(model.parameters(), lr=7e-4, weight_decay=2e-2)
        sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=4e-5)
        rng = np.random.default_rng(seed + fi)
        for _ep in range(epochs):
            model.train()
            for bl in make_grouped_batches(tr_sids, 16, 8, rng):
                bi = torch.from_numpy(tr_gidx[bl]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg, cnt = model(
                        z_bio_t[bi].float(), au_seq_t[bi].float(), au_dyn_t[bi],
                        z_emo_t[bi].float(), z_dino_t[bi].float(), z_kin_t[bi].float(), mod_drop=0.15,
                    )
                    loss = crit(lg, cnt, y_t[bi], s_t[bi], w_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lg, cnt = model(
                z_bio_t[te_idx].float(), au_seq_t[te_idx].float(), au_dyn_t[te_idx],
                z_emo_t[te_idx].float(), z_dino_t[te_idx].float(), z_kin_t[te_idx].float(), mod_drop=0.0,
            )
        oof_lg[te] = lg.float().cpu().numpy()
        oof_cnt[te] = cnt.float().squeeze(-1).cpu().numpy()

    m = eval_metrics(softmax_np(oof_lg), targets)
    pc = np.zeros_like(targets)
    for test_s in u_subjs:
        te = subjects == test_s
        ts = fit_cutpoints_f1(oof_cnt[~te], targets[~te])
        pc[te] = np.digitize(oof_cnt[te], ts)
    mc = eval_metrics(np.eye(5, dtype=np.float32)[pc], targets)
    np.savez_compressed(
        out_dir / f"{tag}_oof_logits.npz",
        logits=oof_lg, probs=softmax_np(oof_lg), cont_score=oof_cnt,
        targets=targets, subjects=subjects, done=np.ones(len(targets), dtype=bool),
    )
    dt = time.time() - t0
    print(
        f"[{tag:<24}] Bin={m['bin_acc']*100:5.2f}% AUC={m['bin_auroc']:.4f} 3Cls={m['triage3_acc']*100:5.2f}% "
        f"5Cls={m['cls5_acc']*100:5.2f}% MacF1={m['cls5_f1']:.4f} QWK={m['qwk']:+.4f} "
        f"| cutQWK={mc['qwk']:+.4f} cutPA2={mc['f1_pa2']:.4f} | {dt/60:.1f}m",
        flush=True,
    )
    return {
        "tag": tag, "elapsed_sec": round(dt, 1),
        "raw": {k: float(v) for k, v in m.items()},
        "nested_cut_f1": {"acc5": float(mc["cls5_acc"]), "macro_f1": float(mc["cls5_f1"]), "pa2_f1": float(mc["f1_pa2"]), "qwk": float(mc["qwk"])},
    }


def main():
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "BioVid-DL/shared/cache"
    v3_dir, v4_dir, v5_dir, emb_dir = cache_dir / "v3_features", cache_dir / "v4_features", cache_dir / "v5_features", cache_dir / "loso77_video_emb"
    out_dir = root / "outputs/server_rtx6000_v5_upgrade/models_loso77"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    subjects = manifest["canonical_subject"].astype(str).to_numpy()
    targets = manifest["class_id"].astype(np.int64).to_numpy().copy()
    u_subjs = sorted(np.unique(subjects).tolist())
    subj_map = {s: i for i, s in enumerate(u_subjs)}
    subj_ids = np.array([subj_map[s] for s in subjects], dtype=np.int64)

    # Load SSL BioMAE embeddings
    waves_t = torch.from_numpy(np.load(v3_dir / "subj_bio_waves.npy").astype(np.float16)).to(device)
    mae = BioMAE1D(in_ch=3, seq_len=int(waves_t.size(2)), patch=88, d_model=192, n_heads=4, depth=3).to(device)
    mae.load_state_dict(torch.load(v4_dir / "ssl_biomae.pt", map_location="cpu"))
    z_ssl = extract_ssl_embeddings(mae, waves_t, device)
    del mae, waves_t
    torch.cuda.empty_cache()

    phys_v4 = np.nan_to_num(np.load(v4_dir / "v4_physio_feats.npy").astype(np.float32))
    phys_v3 = np.nan_to_num(np.load(v3_dir / "subj_bio_feats.npy").astype(np.float32))
    au_dyn = np.nan_to_num(np.load(v4_dir / "v4_au_dyn_feats.npy").astype(np.float32))
    au_v3 = np.nan_to_num(np.load(v3_dir / "pain_aus_stats.npy").astype(np.float32))
    z_bio_full = torch.cat([z_ssl, torch.from_numpy(np.concatenate([phys_v4, phys_v3], axis=1)).to(device)], dim=1)
    z_bio_nossl = torch.from_numpy(np.concatenate([phys_v4, phys_v3], axis=1)).to(device)
    z_bio_nopv4 = torch.cat([z_ssl, torch.from_numpy(phys_v3).to(device)], dim=1)

    au_seq_t = torch.from_numpy(np.nan_to_num(np.load(v3_dir / "pain_aus_subj_norm.npy").astype(np.float16))).to(device)
    au_dyn_full = torch.from_numpy(np.concatenate([au_dyn, au_v3], axis=1)).to(device)
    au_dyn_nopeak = torch.from_numpy(au_v3).to(device)

    z_emo_t = torch.from_numpy(pool_peak_emotion(np.load(emb_dir / "emo_seq.npy"))).to(device)
    z_kin_t = torch.from_numpy(np.concatenate([
        np.nan_to_num(np.load(emb_dir / "z_3dcnn.npy").astype(np.float16)),
        np.nan_to_num(np.load(emb_dir / "z_videoswin.npy").astype(np.float16)),
    ], axis=1)).to(device)
    z_dino_t = torch.from_numpy(np.nan_to_num(np.load(v5_dir / "z_dinov2_peak.npy").astype(np.float16))).to(device)
    z_vis_dino_kin = torch.cat([z_dino_t, z_kin_t], dim=1)

    y_t = torch.from_numpy(targets).to(device)
    s_t = torch.from_numpy(subj_ids).to(device)
    bn = np.linalg.norm(phys_v4, axis=1)
    an = np.linalg.norm(au_dyn[:, :12], axis=1)
    react = (bn / (np.median(bn) + 1e-6)) + (an / (np.median(an) + 1e-6))
    w_arr = np.ones(len(targets), dtype=np.float32)
    w_arr[((targets == 1) | (targets == 2)) & (react < np.quantile(react, 0.25))] = 0.55
    w_t = torch.from_numpy(w_arr).to(device)
    w_ones = torch.ones_like(w_t)

    all_res = []
    # --- A. Ablations ---
    print("\n=== [v5A] SYSTEMATIC v4 ABLATION SUITE (77-Fold LOSO) ===", flush=True)
    all_res.append(run_v4_variant("ablate_ce_only", z_bio_full, 384, au_seq_t, au_dyn_full, z_emo_t, z_kin_t, y_t, s_t, w_ones, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=10, ce_only=True, save_npz=False))
    all_res.append(run_v4_variant("ablate_no_ssl", z_bio_nossl, 0, au_seq_t, au_dyn_full, z_emo_t, z_kin_t, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=10, save_npz=False))
    all_res.append(run_v4_variant("ablate_no_physio_v4", z_bio_nopv4, 384, au_seq_t, au_dyn_full, z_emo_t, z_kin_t, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=10, save_npz=False))
    all_res.append(run_v4_variant("ablate_no_au_peak", z_bio_full, 384, au_seq_t, au_dyn_nopeak, z_emo_t, z_kin_t, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=10, save_npz=False))
    all_res.append(run_v4_variant("ablate_sigma_050", z_bio_full, 384, au_seq_t, au_dyn_full, z_emo_t, z_kin_t, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=10, sigma=0.50, save_npz=False))
    all_res.append(run_v4_variant("ablate_sigma_085", z_bio_full, 384, au_seq_t, au_dyn_full, z_emo_t, z_kin_t, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=10, sigma=0.85, save_npz=False))

    # --- B. Multi-Seed v4 (3 seeds averaged) ---
    print("\n=== [v5B] MULTI-SEED v4 (seeds 101, 202, 303) ===", flush=True)
    seed_lgs, seed_cnts = [], []
    for sd in [101, 202, 303]:
        tag = f"v4_seed{sd}"
        all_res.append(run_v4_variant(tag, z_bio_full, 384, au_seq_t, au_dyn_full, z_emo_t, z_kin_t, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=12, seed=sd, save_npz=True))
        d = np.load(out_dir / f"{tag}_oof_logits.npz")
        seed_lgs.append(d["logits"])
        seed_cnts.append(d["cont_score"])
    lg_ms = np.mean(seed_lgs, axis=0)
    cnt_ms = np.mean(seed_cnts, axis=0)
    np.savez_compressed(out_dir / "v4_multiseed3_oof_logits.npz", logits=lg_ms, probs=softmax_np(lg_ms), cont_score=cnt_ms, targets=targets, subjects=subjects, done=np.ones(len(targets), dtype=bool))
    mms = eval_metrics(softmax_np(lg_ms), targets)
    print(f"[v4_multiseed3           ] Bin={mms['bin_acc']*100:5.2f}% AUC={mms['bin_auroc']:.4f} 3Cls={mms['triage3_acc']*100:5.2f}% 5Cls={mms['cls5_acc']*100:5.2f}% MacF1={mms['cls5_f1']:.4f} QWK={mms['qwk']:+.4f}", flush=True)

    # --- C. v5 DINOv2-base Gated (replaces/augments Kinetics vis) ---
    print("\n=== [v5C] DINOv2-BASE PEAK-WINDOW GATED LOSO-77 ===", flush=True)
    all_res.append(run_v4_variant("v5_dinov2_only_gated", z_bio_full, 384, au_seq_t, au_dyn_full, z_emo_t, z_dino_t, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=12, seed=42, save_npz=True))
    all_res.append(run_v4_variant("v5_dino_kin_gated", z_bio_full, 384, au_seq_t, au_dyn_full, z_emo_t, z_vis_dino_kin, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=12, seed=42, save_npz=True))

    # --- D. v5 Cross-Attention FT-Transformer ---
    print("\n=== [v5D] CROSS-ATTENTION 5-TOKEN TRANSFORMER LOSO-77 ===", flush=True)
    all_res.append(run_crossattn_variant("v5_crossattn_5tok", z_bio_full, au_seq_t, au_dyn_full, z_emo_t, z_dino_t, z_kin_t, y_t, s_t, w_t, targets, subjects, subj_ids, u_subjs, out_dir, device, epochs=12, seed=42))

    with open(out_dir / "v5_ablations_and_models_summary.json", "w") as f:
        json.dump(all_res, f, indent=2)
    with open(out_dir / "v5_ablations_and_models.csv", "w", newline="") as f:
        flat = []
        for r in all_res:
            flat.append({
                "tag": r["tag"], "min": round(r["elapsed_sec"] / 60.0, 2),
                "bin_acc": round(r["raw"]["bin_acc"] * 100, 2),
                "auroc": round(r["raw"]["bin_auroc"], 4),
                "acc3": round(r["raw"]["triage3_acc"] * 100, 2),
                "acc5": round(r["raw"]["cls5_acc"] * 100, 2),
                "macro_f1": round(r["raw"]["cls5_f1"], 4),
                "pa2_f1": round(r["raw"]["f1_pa2"], 4),
                "qwk": round(r["raw"]["qwk"], 4),
                "cut_qwk": round(r["nested_cut_f1"].get("qwk", float("nan")), 4),
                "cut_pa2": round(r["nested_cut_f1"].get("pa2_f1", float("nan")), 4),
            })
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    print(f"\n[DONE v5 Suite] Saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
