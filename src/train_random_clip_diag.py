#!/usr/bin/env python3
"""
Experiment #5: IDENTITY_LEAKAGE_DIAGNOSTIC_ONLY — NOT VALID ACCURACY!
Trains 1x Multimodal_CNN (GatedOrdinalV3 on raw RGB + HSEmotion + bio + MediaPipe AUs)
on a LEAKY random 80/10/10 CLIP split (same subjects in train, val, and test!) to
quantitatively measure deep-network face/identity memorization inflation vs our true
zero-leakage subject-independent Multimodal_CNN_v3 benchmark.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.calibrate_and_ensemble import eval_metrics, softmax_np
from src.config import LocalPipelineConfig
from src.models.gated_v3 import GatedOrdinalV3, SubjectPairwiseRankingLossV3
from src.train_eval import _prepare_frames, set_seed
from src.train_v3_subj_rank import V3BioVidDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="outputs/server_rtx6000_neural_holdout/random_clip_IDENTITY_LEAKAGE_DIAG")
    args = ap.parse_args()

    set_seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = LocalPipelineConfig(project_root=root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(root / "BioVid-DL/shared/cache/aligned_abc_full_16f_manifest.csv")
    n = len(manifest)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_tr = int(0.80 * n)
    n_va = int(0.10 * n)
    tr_idx, va_idx, te_idx = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]

    subjs = sorted(manifest["canonical_subject"].astype(str).unique())
    smap = {s: i for i, s in enumerate(subjs)}
    tr_s = set(manifest.iloc[tr_idx]["canonical_subject"].astype(str))
    te_s = set(manifest.iloc[te_idx]["canonical_subject"].astype(str))
    overlap = len(tr_s & te_s)
    print(
        f"[LEAKY Random-Clip DIAG] train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)} | "
        f"SUBJECT OVERLAP={overlap}/{len(te_s)} (DELIBERATELY LEAKY DIAGNOSTIC!)",
        flush=True,
    )

    tr_ds = V3BioVidDataset(manifest.iloc[tr_idx], tr_idx, smap, root)
    va_ds = V3BioVidDataset(manifest.iloc[va_idx], va_idx, smap, root)
    te_ds = V3BioVidDataset(manifest.iloc[te_idx], te_idx, smap, root)
    nw = min(10, cfg.num_workers)
    kw = {"num_workers": nw, "pin_memory": True, "persistent_workers": nw > 0}
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, **kw)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, **kw)

    model = GatedOrdinalV3(backbone_type="Multimodal_CNN", num_classes=5, dropout=0.30, pretrained=True).to(device)
    crit = SubjectPairwiseRankingLossV3(label_smoothing=0.05, mse_weight=0.5, coral_weight=0.3, rank_weight=0.3).to(device)
    aux_ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-6)

    t_all = time.time()
    best_val_acc = -1.0
    best_ckpt = out_dir / "leaky_random_clip_best.pt"
    history = []

    for ep in range(1, args.epochs + 1):
        et0 = time.time()
        model.train()
        tr_corr, tr_n, tr_loss = 0, 0, 0.0
        for batch in tr_loader:
            frames = _prepare_frames(batch["frames"], device, is_training=True)
            f_emo = batch["f_emotion"].to(device, non_blocking=True)
            au_seq = batch["au_seq"].to(device, non_blocking=True)
            au_st = batch["au_stats"].to(device, non_blocking=True)
            bw = batch["bio_wave"].to(device, non_blocking=True)
            bs = batch["bio_stats"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            sid = batch["subj_id"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(frames, f_emo, au_seq, au_st, bw, bs, modality_dropout=0.0, return_aux=True)
                lm, _ = crit(out["logits"], out["ordinal_logits"], y, sid)
                loss = lm + 0.2 * aux_ce(out["bio_logits"], y) + 0.15 * aux_ce(out["au_logits"], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_loss += float(loss.item()) * y.size(0)
            tr_corr += int((out["logits"].argmax(1) == y).sum().item())
            tr_n += y.size(0)
        sched.step()

        model.eval()
        vp, vy = [], []
        with torch.no_grad():
            for batch in va_loader:
                frames = _prepare_frames(batch["frames"], device, is_training=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg = model(
                        frames,
                        batch["f_emotion"].to(device, non_blocking=True),
                        batch["au_seq"].to(device, non_blocking=True),
                        batch["au_stats"].to(device, non_blocking=True),
                        batch["bio_wave"].to(device, non_blocking=True),
                        batch["bio_stats"].to(device, non_blocking=True),
                    )
                vp.append(softmax_np(lg.float().cpu().numpy()))
                vy.append(batch["label"].numpy())
        vm = eval_metrics(np.concatenate(vp), np.concatenate(vy))
        tr_acc = tr_corr / max(1, tr_n)
        if vm["cls5_acc"] > best_val_acc:
            best_val_acc = float(vm["cls5_acc"])
            torch.save(model.state_dict(), best_ckpt)
        row = {
            "epoch": ep,
            "train_loss": tr_loss / max(1, tr_n),
            "train_acc5": tr_acc,
            "val_acc5": float(vm["cls5_acc"]),
            "val_bin_acc": float(vm["bin_acc"]),
            "val_auroc": float(vm["bin_auroc"]),
            "sec": round(time.time() - et0, 1),
        }
        history.append(row)
        print(
            f"[LEAKY Ep {ep:2d}/{args.epochs}] Train5={tr_acc*100:5.2f}% | "
            f"ValBin={vm['bin_acc']*100:5.2f}% ValAUC={vm['bin_auroc']:.4f} Val5={vm['cls5_acc']*100:5.2f}% | {row['sec']:.1f}s",
            flush=True,
        )

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    model.eval()
    tp, ty = [], []
    with torch.no_grad():
        for batch in te_loader:
            frames = _prepare_frames(batch["frames"], device, is_training=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = model(
                    frames,
                    batch["f_emotion"].to(device, non_blocking=True),
                    batch["au_seq"].to(device, non_blocking=True),
                    batch["au_stats"].to(device, non_blocking=True),
                    batch["bio_wave"].to(device, non_blocking=True),
                    batch["bio_stats"].to(device, non_blocking=True),
                )
            tp.append(softmax_np(lg.float().cpu().numpy()))
            ty.append(batch["label"].numpy())
    tm = eval_metrics(np.concatenate(tp), np.concatenate(ty))
    summary = {
        "flag": "IDENTITY_LEAKAGE_DIAGNOSTIC_ONLY_NOT_VALID_ACCURACY",
        "subject_overlap": f"{overlap}/{len(te_s)}",
        "total_sec": round(time.time() - t_all, 2),
        "test_metrics_LEAKY": {k: float(v) for k, v in tm.items() if isinstance(v, (int, float, np.floating, np.integer))},
        "history": history,
        "valid_zero_leakage_ref_cv5_Multimodal_CNN_v3": {
            "bin_acc": 0.7398,
            "bin_auroc": 0.8280,
            "acc3": 0.5203,
            "acc5": 0.3135,
        },
    }
    with open(out_dir / "leaky_random_clip_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n[DONE LEAKY DIAG] Test Bin={tm['bin_acc']*100:.2f}% AUC={tm['bin_auroc']:.4f} "
        f"3Cls={tm['triage3_acc']*100:.2f}% 5Cls={tm['cls5_acc']*100:.2f}% QWK={tm['qwk']:+.4f} "
        f"(vs Valid Zero-Leakage MM_v3 CV5: 73.98% / 0.8280 / 31.35%) | {summary['total_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
