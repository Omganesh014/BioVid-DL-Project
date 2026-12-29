#!/usr/bin/env python3
"""
Experiment #3: True 77-Fold Leave-One-Subject-Out (LOSO) on cached v3 features.
Architecture: Sensory3x1DCNN (GSR/ECG/EMG waveforms) + bio_stats MLP + PainAUEncoder (GRU+stats)
              + 2-way reliability gate + SubjectPairwiseRankingLossV3.
All 26,000 clips fit in GPU/RAM (~445 MB float16/float32), so 77 folds run in ~12-20 min on RTX 6000 Ada.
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
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.calibrate_and_ensemble import eval_metrics, softmax_np
from src.models.gated_v3 import PainAUEncoder, SubjectPairwiseRankingLossV3
from src.models.sensory_1dcnn import Sensory3x1DCNN
from src.train_eval import set_seed


class BioAULOSOHead(nn.Module):
    """Fast GPU multimodal architecture over cached subject-baseline bio waves/stats + MediaPipe Pain AUs."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.35):
        super().__init__()
        self.sensory_encoder = Sensory3x1DCNN(per_channel_dim=64, dropout=min(0.4, dropout))
        self.bio_stats_proj = nn.Sequential(
            nn.LayerNorm(36),
            nn.Linear(36, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.au_encoder = PainAUEncoder(au_seq_dim=12, au_stat_dim=36, out_dim=192, dropout=dropout)

        bio_dim = self.sensory_encoder.out_dim + 128  # 320
        proj = 192
        self.bio_proj = nn.Sequential(nn.LayerNorm(bio_dim), nn.Linear(bio_dim, proj), nn.GELU(), nn.Dropout(dropout))
        self.au_proj = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, proj), nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Sequential(nn.LayerNorm(proj * 2), nn.Linear(proj * 2, 64), nn.GELU(), nn.Linear(64, 2))
        self.cls_head = nn.Sequential(
            nn.LayerNorm(proj * 2),
            nn.Dropout(dropout),
            nn.Linear(proj * 2, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )
        self.ord_head = nn.Sequential(nn.LayerNorm(proj * 2), nn.Linear(proj * 2, 64), nn.GELU(), nn.Linear(64, 4))
        self.bio_aux = nn.Sequential(nn.LayerNorm(bio_dim), nn.Dropout(dropout), nn.Linear(bio_dim, num_classes))
        self.au_aux = nn.Sequential(nn.LayerNorm(192), nn.Dropout(dropout), nn.Linear(192, num_classes))

    def forward(self, bio_wave, bio_stats, au_seq, au_stats):
        z_bio = torch.cat([self.sensory_encoder(bio_wave), self.bio_stats_proj(bio_stats)], dim=-1)
        z_au = self.au_encoder(au_seq, au_stats)
        pb = self.bio_proj(z_bio)
        pa = self.au_proj(z_au)
        alpha = torch.softmax(self.gate(torch.cat([pb, pa], dim=-1)), dim=-1)
        fused = torch.cat([(2.0 * alpha[:, 0:1]) * pb, (2.0 * alpha[:, 1:2]) * pa], dim=-1)
        return {
            "logits": self.cls_head(fused),
            "ordinal_logits": self.ord_head(fused),
            "bio_logits": self.bio_aux(z_bio),
            "au_logits": self.au_aux(z_au),
            "gates": alpha,
        }


def make_grouped_batches(subj_ids: np.ndarray, spb: int, cps: int, rng: np.random.Generator) -> List[np.ndarray]:
    by_s: Dict[int, np.ndarray] = {}
    for s in np.unique(subj_ids):
        by_s[int(s)] = rng.permutation(np.where(subj_ids == s)[0])
    subjs = list(by_s.keys())
    ptrs = {s: 0 for s in subjs}
    bs = spb * cps
    n_batches = max(1, len(subj_ids) // bs)
    batches = []
    for _ in range(n_batches):
        chosen = rng.choice(subjs, size=min(spb, len(subjs)), replace=False)
        idx = []
        for s in chosen:
            s = int(s)
            pool = by_s[s]
            for _k in range(cps):
                if ptrs[s] >= len(pool):
                    pool = rng.permutation(pool)
                    by_s[s] = pool
                    ptrs[s] = 0
                idx.append(pool[ptrs[s]])
                ptrs[s] += 1
        batches.append(np.array(idx, dtype=np.int64))
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--spb", type=int, default=16, help="Subjects per batch")
    ap.add_argument("--cps", type=int, default=8, help="Clips per subject per batch (bs=spb*cps)")
    ap.add_argument("--max-folds", type=int, default=0, help="0=all 77 folds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="outputs/server_rtx6000_neural_holdout/loso77_bio_au")
    args = ap.parse_args()

    set_seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = root / "BioVid-DL/shared/cache"
    v3_dir = cache_dir / "v3_features"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LOSO-77 Bio+AU] device={device} | epochs={args.epochs} bs={args.spb*args.cps} lr={args.lr}", flush=True)

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    subjects = manifest["canonical_subject"].astype(str).to_numpy()
    targets = manifest["class_id"].astype(np.int64).to_numpy()
    u_subjs = sorted(np.unique(subjects).tolist())
    subj_to_id = {s: i for i, s in enumerate(u_subjs)}
    subj_ids = np.array([subj_to_id[s] for s in subjects], dtype=np.int64)

    t0 = time.time()
    bio_w = torch.from_numpy(np.load(v3_dir / "subj_bio_waves.npy").astype(np.float16)).to(device)
    bio_f = torch.from_numpy(np.nan_to_num(np.load(v3_dir / "subj_bio_feats.npy").astype(np.float32))).to(device)
    au_s = torch.from_numpy(np.nan_to_num(np.load(v3_dir / "pain_aus_subj_norm.npy").astype(np.float32))).to(device)
    au_f = torch.from_numpy(np.nan_to_num(np.load(v3_dir / "pain_aus_stats.npy").astype(np.float32))).to(device)
    y_t = torch.from_numpy(targets).to(device)
    s_t = torch.from_numpy(subj_ids).to(device)
    print(f"[LOSO-77 Bio+AU] Preloaded {len(targets)} clips onto {device} in {time.time()-t0:.2f}s", flush=True)

    n_folds = len(u_subjs) if args.max_folds <= 0 else min(args.max_folds, len(u_subjs))
    oof_logits = np.zeros((len(targets), 5), dtype=np.float32)
    oof_gates = np.zeros((len(targets), 2), dtype=np.float32)
    oof_done = np.zeros(len(targets), dtype=bool)
    fold_rows: List[Dict] = []

    t_all = time.time()
    for fi in range(n_folds):
        ft0 = time.time()
        test_s = u_subjs[fi]
        te_mask_np = subjects == test_s
        tr_mask_np = ~te_mask_np
        te_idx = torch.from_numpy(np.where(te_mask_np)[0]).to(device)

        set_seed(args.seed + fi)
        model = BioAULOSOHead(num_classes=5, dropout=args.dropout).to(device)
        crit = SubjectPairwiseRankingLossV3(label_smoothing=0.05, mse_weight=0.5, coral_weight=0.3, rank_weight=0.6).to(device)
        aux_ce = nn.CrossEntropyLoss(label_smoothing=0.05)
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)
        rng = np.random.default_rng(args.seed + fi)

        tr_subj_ids = subj_ids[tr_mask_np]
        tr_global_idx = np.where(tr_mask_np)[0]

        for _ep in range(args.epochs):
            model.train()
            batches = make_grouped_batches(tr_subj_ids, args.spb, args.cps, rng)
            for b_local in batches:
                bi = torch.from_numpy(tr_global_idx[b_local]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(bio_w[bi].float(), bio_f[bi], au_s[bi], au_f[bi])
                    loss_main, _ = crit(out["logits"], out["ordinal_logits"], y_t[bi], s_t[bi])
                    loss = loss_main + 0.20 * aux_ce(out["bio_logits"], y_t[bi]) + 0.15 * aux_ce(out["au_logits"], y_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_te = model(bio_w[te_idx].float(), bio_f[te_idx], au_s[te_idx], au_f[te_idx])
        lg = out_te["logits"].float().cpu().numpy()
        gt = out_te["gates"].float().cpu().numpy()
        oof_logits[te_mask_np] = lg
        oof_gates[te_mask_np] = gt
        oof_done[te_mask_np] = True

        pr = softmax_np(lg)
        m = eval_metrics(pr, targets[te_mask_np])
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
            "gate_bio": float(gt[:, 0].mean()),
            "gate_au": float(gt[:, 1].mean()),
            "elapsed_sec": round(time.time() - ft0, 2),
        }
        fold_rows.append(row)
        print(
            f"[Fold {fi+1:2d}/{n_folds}] {test_s:<12} | Bin={row['bin_acc']*100:5.1f}% AUC={row['bin_auroc']:.3f} "
            f"3Cls={row['acc3']*100:5.1f}% 5Cls={row['acc5']*100:5.1f}% QWK={row['qwk']:+.3f} "
            f"Gate(bio={row['gate_bio']:.2f},au={row['gate_au']:.2f}) | {row['elapsed_sec']:.1f}s",
            flush=True,
        )

    done_probs = softmax_np(oof_logits[oof_done])
    pooled = eval_metrics(done_probs, targets[oof_done])
    keys = ["bin_acc", "bin_auroc", "acc3", "acc5", "macro_f1", "pa2_f1", "qwk"]
    summary = {
        "experiment": "loso77_bio_au_neural",
        "n_folds": n_folds,
        "clips_evaluated": int(oof_done.sum()),
        "total_sec": round(time.time() - t_all, 2),
        "pooled_oof": {k: float(v) for k, v in pooled.items() if isinstance(v, (int, float, np.floating, np.integer))},
        "subject_mean_std": {k: [float(np.nanmean([r[k] for r in fold_rows])), float(np.nanstd([r[k] for r in fold_rows]))] for k in keys},
        "mean_gate": {
            "bio": float(np.mean([r["gate_bio"] for r in fold_rows])),
            "au": float(np.mean([r["gate_au"] for r in fold_rows])),
        },
        "args": vars(args),
    }

    np.savez_compressed(
        out_dir / "loso77_oof_logits.npz",
        logits=oof_logits,
        probs=softmax_np(oof_logits),
        gates=oof_gates,
        targets=targets,
        subjects=subjects,
        done=oof_done,
    )
    with open(out_dir / "loso77_folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)
    with open(out_dir / "loso77_bio_au_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[DONE LOSO-77] {n_folds} folds in {summary['total_sec']:.1f}s | "
        f"Pooled Bin={pooled['bin_acc']*100:.2f}% AUC={pooled['bin_auroc']:.4f} "
        f"3Cls={pooled['triage3_acc']*100:.2f}% 5Cls={pooled['cls5_acc']*100:.2f}% "
        f"MacF1={pooled['cls5_f1']:.4f} QWK={pooled['qwk']:+.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
