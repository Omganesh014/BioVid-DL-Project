#!/usr/bin/env python3
"""
Option A — Strict Zero-Leakage 77-Fold Leave-One-Subject-Out (LOSO) for
3D_CNN (r2plus1d_18) and videoSwin (swin3d_t) using frozen Kinetics-400 embeddings
+ full trainable EmotionFeatureEncoder (BiGRU) + PainAUEncoder (BiGRU+stats)
+ Sensory3x1DCNN (GSR/ECG/EMG) + 4-way ModalityReliabilityGate4
+ SubjectPairwiseRankingLossV3.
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
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.calibrate_and_ensemble import eval_metrics, softmax_np
from src.models.gated_v3 import ModalityReliabilityGate4, PainAUEncoder, SubjectPairwiseRankingLossV3
from src.models.sensory_1dcnn import EmotionFeatureEncoder, Sensory3x1DCNN
from src.train_eval import set_seed
from src.train_loso77_bio_au import make_grouped_batches


class FrozenVideoGatedV3(nn.Module):
    """Exact GatedOrdinalV3 fusion architecture operating on frozen Kinetics video embeddings."""

    def __init__(self, vis_dim: int, emo_dim_in: int = 1290, num_classes: int = 5, dropout: float = 0.35):
        super().__init__()
        self.emotion_encoder = EmotionFeatureEncoder(in_dim=emo_dim_in, out_dim=256, dropout=dropout)
        self.au_encoder = PainAUEncoder(au_seq_dim=12, au_stat_dim=36, out_dim=192, dropout=dropout)
        self.sensory_encoder = Sensory3x1DCNN(per_channel_dim=64, dropout=min(0.4, dropout))
        self.bio_stats_proj = nn.Sequential(
            nn.LayerNorm(36),
            nn.Linear(36, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        bio_dim = self.sensory_encoder.out_dim + 128  # 320
        self.fusion_gate = ModalityReliabilityGate4(
            vis_dim=vis_dim, emo_dim=256, au_dim=192, bio_dim=bio_dim, proj_dim=192, dropout=dropout
        )
        fd = self.fusion_gate.out_dim  # 768
        self.cls_head = nn.Sequential(
            nn.LayerNorm(fd), nn.Dropout(dropout), nn.Linear(fd, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, num_classes)
        )
        self.ord_head = nn.Sequential(nn.LayerNorm(fd), nn.Dropout(dropout), nn.Linear(fd, 128), nn.GELU(), nn.Linear(128, 4))
        self.bio_aux = nn.Sequential(nn.LayerNorm(bio_dim), nn.Dropout(dropout), nn.Linear(bio_dim, num_classes))
        self.au_aux = nn.Sequential(nn.LayerNorm(192), nn.Dropout(dropout), nn.Linear(192, num_classes))

    def forward(self, z_vis, f_emo, au_seq, au_stats, bio_wave, bio_stats, modality_dropout: float = 0.0):
        z_emo = self.emotion_encoder(f_emo)
        z_au = self.au_encoder(au_seq, au_stats)
        z_bio = torch.cat([self.sensory_encoder(bio_wave), self.bio_stats_proj(bio_stats)], dim=-1)

        if self.training and modality_dropout > 0.0:
            bsz = z_vis.size(0)
            drop_v = (torch.rand(bsz, 1, device=z_vis.device) < modality_dropout).to(z_vis.dtype)
            drop_b = (torch.rand(bsz, 1, device=z_bio.device) < modality_dropout).to(z_bio.dtype)
            both = (drop_v > 0.5) & (drop_b > 0.5)
            drop_b = torch.where(both, torch.zeros_like(drop_b), drop_b)
            z_vis_f = z_vis * (1.0 - drop_v)
            z_bio_f = z_bio * (1.0 - drop_b)
        else:
            z_vis_f, z_bio_f = z_vis, z_bio

        fused, gates = self.fusion_gate(z_vis_f, z_emo, z_au, z_bio_f)
        return {
            "logits": self.cls_head(fused),
            "ordinal_logits": self.ord_head(fused),
            "bio_logits": self.bio_aux(z_bio),
            "au_logits": self.au_aux(z_au),
            "gates": gates,
        }


def run_loso_for_backbone(
    backbone: str,
    z_vis_t: torch.Tensor,
    emo_t: torch.Tensor,
    au_s_t: torch.Tensor,
    au_f_t: torch.Tensor,
    bio_w_t: torch.Tensor,
    bio_f_t: torch.Tensor,
    y_t: torch.Tensor,
    s_t: torch.Tensor,
    targets: np.ndarray,
    subjects: np.ndarray,
    subj_ids: np.ndarray,
    u_subjs: List[str],
    args,
    out_dir: Path,
    device: torch.device,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dim = int(z_vis_t.shape[1])
    emo_dim_in = int(emo_t.shape[2])
    n_folds = len(u_subjs) if args.max_folds <= 0 else min(args.max_folds, len(u_subjs))

    oof_logits = np.zeros((len(targets), 5), dtype=np.float32)
    oof_gates = np.zeros((len(targets), 4), dtype=np.float32)
    oof_done = np.zeros(len(targets), dtype=bool)
    fold_rows: List[Dict] = []

    print(
        f"\n{'='*86}\n[LOSO-77 {backbone}] vis_dim={vis_dim} emo={tuple(emo_t.shape[1:])} "
        f"| epochs={args.epochs} bs={args.spb*args.cps} lr={args.lr} folds={n_folds}\n{'='*86}",
        flush=True,
    )
    t_all = time.time()
    for fi in range(n_folds):
        ft0 = time.time()
        test_s = u_subjs[fi]
        te_mask_np = subjects == test_s
        tr_mask_np = ~te_mask_np
        te_idx = torch.from_numpy(np.where(te_mask_np)[0]).to(device)
        tr_global_idx = np.where(tr_mask_np)[0]
        tr_subj_ids = subj_ids[tr_mask_np]

        set_seed(args.seed + fi)
        model = FrozenVideoGatedV3(vis_dim=vis_dim, emo_dim_in=emo_dim_in, dropout=args.dropout).to(device)
        crit = SubjectPairwiseRankingLossV3(label_smoothing=0.05, mse_weight=0.5, coral_weight=0.3, rank_weight=0.6).to(device)
        aux_ce = nn.CrossEntropyLoss(label_smoothing=0.05)
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)
        rng = np.random.default_rng(args.seed + fi)

        for _ep in range(args.epochs):
            model.train()
            for b_local in make_grouped_batches(tr_subj_ids, args.spb, args.cps, rng):
                bi = torch.from_numpy(tr_global_idx[b_local]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(
                        z_vis_t[bi].float(), emo_t[bi].float(), au_s_t[bi].float(),
                        au_f_t[bi], bio_w_t[bi].float(), bio_f_t[bi],
                        modality_dropout=args.modality_dropout,
                    )
                    lm, _ = crit(out["logits"], out["ordinal_logits"], y_t[bi], s_t[bi])
                    loss = lm + 0.20 * aux_ce(out["bio_logits"], y_t[bi]) + 0.15 * aux_ce(out["au_logits"], y_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_te = model(
                z_vis_t[te_idx].float(), emo_t[te_idx].float(), au_s_t[te_idx].float(),
                au_f_t[te_idx], bio_w_t[te_idx].float(), bio_f_t[te_idx],
            )
        lg = out_te["logits"].float().cpu().numpy()
        gt = out_te["gates"].float().cpu().numpy()
        oof_logits[te_mask_np] = lg
        oof_gates[te_mask_np] = gt
        oof_done[te_mask_np] = True

        m = eval_metrics(softmax_np(lg), targets[te_mask_np])
        row = {
            "fold": fi,
            "subject": test_s,
            "n_clips": int(te_mask_np.sum()),
            "bin_acc": float(m["bin_acc"]),
            "bin_auroc": float(m["bin_auroc"]),
            "acc3": float(m["triage3_acc"]),
            "acc5": float(m["cls5_acc"]),
            "macro_f1": float(m["cls5_f1"]),
            "pa2_f1": float(m["f1_pa2"]),
            "qwk": float(m["qwk"]),
            "gate_vis": float(gt[:, 0].mean()),
            "gate_emo": float(gt[:, 1].mean()),
            "gate_au": float(gt[:, 2].mean()),
            "gate_bio": float(gt[:, 3].mean()),
            "elapsed_sec": round(time.time() - ft0, 2),
        }
        fold_rows.append(row)
        print(
            f"[{backbone} {fi+1:2d}/{n_folds}] {test_s:<11} | Bin={row['bin_acc']*100:5.1f}% AUC={row['bin_auroc']:.3f} "
            f"3Cls={row['acc3']*100:5.1f}% 5Cls={row['acc5']*100:5.1f}% QWK={row['qwk']:+.3f} "
            f"G(v={row['gate_vis']:.2f},e={row['gate_emo']:.2f},a={row['gate_au']:.2f},b={row['gate_bio']:.2f}) | {row['elapsed_sec']:.1f}s",
            flush=True,
        )

    pooled = eval_metrics(softmax_np(oof_logits[oof_done]), targets[oof_done])
    keys = ["bin_acc", "bin_auroc", "acc3", "acc5", "macro_f1", "pa2_f1", "qwk"]
    summary = {
        "experiment": f"loso77_frozen_{backbone}",
        "n_folds": n_folds,
        "clips_evaluated": int(oof_done.sum()),
        "total_sec": round(time.time() - t_all, 2),
        "pooled_oof": {k: float(v) for k, v in pooled.items()},
        "subject_mean_std": {k: [float(np.nanmean([r[k] for r in fold_rows])), float(np.nanstd([r[k] for r in fold_rows]))] for k in keys},
        "mean_gate": {
            "vis": float(np.mean([r["gate_vis"] for r in fold_rows])),
            "emo": float(np.mean([r["gate_emo"] for r in fold_rows])),
            "au": float(np.mean([r["gate_au"] for r in fold_rows])),
            "bio": float(np.mean([r["gate_bio"] for r in fold_rows])),
        },
        "args": vars(args),
    }

    np.savez_compressed(
        out_dir / f"loso77_{backbone}_oof_logits.npz",
        logits=oof_logits, probs=softmax_np(oof_logits), gates=oof_gates,
        targets=targets, subjects=subjects, done=oof_done,
    )
    with open(out_dir / f"loso77_{backbone}_folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)
    with open(out_dir / f"loso77_{backbone}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[DONE LOSO-77 {backbone}] {n_folds} folds in {summary['total_sec']/60:.1f}m | "
        f"Pooled Bin={pooled['bin_acc']*100:.2f}% AUC={pooled['bin_auroc']:.4f} "
        f"3Cls={pooled['triage3_acc']*100:.2f}% 5Cls={pooled['cls5_acc']*100:.2f}% "
        f"MacF1={pooled['cls5_f1']:.4f} PA2={pooled['f1_pa2']:.4f} QWK={pooled['qwk']:+.4f}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["3D_CNN", "videoSwin", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--modality-dropout", type=float, default=0.15)
    ap.add_argument("--spb", type=int, default=16)
    ap.add_argument("--cps", type=int, default=8)
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="outputs/server_rtx6000_neural_holdout/loso77_frozen_video")
    args = ap.parse_args()

    set_seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = root / "BioVid-DL/shared/cache"
    v3_dir = cache_dir / "v3_features"
    emb_dir = cache_dir / "loso77_video_emb"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    subjects = manifest["canonical_subject"].astype(str).to_numpy()
    targets = manifest["class_id"].astype(np.int64).to_numpy().copy()
    u_subjs = sorted(np.unique(subjects).tolist())
    subj_to_id = {s: i for i, s in enumerate(u_subjs)}
    subj_ids = np.array([subj_to_id[s] for s in subjects], dtype=np.int64)

    t0 = time.time()
    bio_w_t = torch.from_numpy(np.load(v3_dir / "subj_bio_waves.npy").astype(np.float16)).to(device)
    bio_f_t = torch.from_numpy(np.nan_to_num(np.load(v3_dir / "subj_bio_feats.npy").astype(np.float32))).to(device)
    au_s_t = torch.from_numpy(np.nan_to_num(np.load(v3_dir / "pain_aus_subj_norm.npy").astype(np.float16))).to(device)
    au_f_t = torch.from_numpy(np.nan_to_num(np.load(v3_dir / "pain_aus_stats.npy").astype(np.float32))).to(device)
    emo_t = torch.from_numpy(np.nan_to_num(np.load(emb_dir / "emo_seq.npy").astype(np.float16))).to(device)
    y_t = torch.from_numpy(targets).to(device)
    s_t = torch.from_numpy(subj_ids).to(device)
    print(f"[LOSO-77 Video] Preloaded shared modalities onto {device} in {time.time()-t0:.2f}s", flush=True)

    run_list = ["3D_CNN", "videoSwin"] if args.backbone == "both" else [args.backbone]
    for bb in run_list:
        fname = "z_3dcnn.npy" if bb == "3D_CNN" else "z_videoswin.npy"
        z_vis_t = torch.from_numpy(np.nan_to_num(np.load(emb_dir / fname).astype(np.float16))).to(device)
        run_loso_for_backbone(
            bb, z_vis_t, emo_t, au_s_t, au_f_t, bio_w_t, bio_f_t, y_t, s_t,
            targets, subjects, subj_ids, u_subjs, args, out_dir, device,
        )
        del z_vis_t
        torch.cuda.empty_cache()

    if len(run_list) == 2:
        d3 = np.load(out_dir / "loso77_3D_CNN_oof_logits.npz", allow_pickle=True)
        ds = np.load(out_dir / "loso77_videoSwin_oof_logits.npz", allow_pickle=True)
        done = d3["done"] & ds["done"]
        ens_lg = 0.5 * (d3["logits"][done] + ds["logits"][done])
        ens_m = eval_metrics(softmax_np(ens_lg), d3["targets"][done])
        ens_sum = {"experiment": "loso77_frozen_3D_plus_videoSwin_ens", "clips": int(done.sum()), "pooled_oof": {k: float(v) for k, v in ens_m.items()}}
        with open(out_dir / "loso77_ensemble_summary.json", "w") as f:
            json.dump(ens_sum, f, indent=2)
        print(
            f"\n[DONE LOSO-77 ENSEMBLE 3D_CNN+videoSwin] Bin={ens_m['bin_acc']*100:.2f}% "
            f"AUC={ens_m['bin_auroc']:.4f} 3Cls={ens_m['triage3_acc']*100:.2f}% "
            f"5Cls={ens_m['cls5_acc']*100:.2f}% MacF1={ens_m['cls5_f1']:.4f} QWK={ens_m['qwk']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
