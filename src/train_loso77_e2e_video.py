#!/usr/bin/env python3
"""
TRUE END-TO-END RAW-VIDEO 77-Fold Leave-One-Subject-Out (LOSO) for 3D_CNN & videoSwin.
Uses full trainable GatedOrdinalV3 (r2plus1d_18 or swin3d_t + HSEmotion BiGRU + Pain AUs
+ Sensory3x1DCNN + 4-way gate + SubjectPairwiseRankingLossV3).

Engineering safeguards for multi-day execution:
  - Resumable fold-by-fold: skips any fold whose per-fold .json/.npz already exists.
  - Zero test-subject peeking: trains on all 76 remaining subjects with 2-stage schedule
    (freeze warmup -> low-LR cosine decay + modality dropout) and evaluates on test subject ONCE.
  - Lightweight disk footprint: saves per-fold logits, gates, and metrics (<50 MB total).
  - Live rolling summary updated after every single fold.
"""
import argparse
import csv
import gc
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
from torch.utils.data import DataLoader

from src.calibrate_and_ensemble import eval_metrics, softmax_np
from src.models.gated_v3 import GatedOrdinalV3, SubjectPairwiseRankingLossV3
from src.train_eval import _prepare_frames, set_seed
from src.train_v3_subj_rank import SubjectGroupedBatchSampler, V3BioVidDataset


def make_optimizer(model: GatedOrdinalV3, head_lr: float, bb_lr: float, wd: float, freeze_bb: bool):
    model.set_backbone_trainable(not freeze_bb)
    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("video_backbone."):
            bb_params.append(p)
        else:
            head_params.append(p)
    groups = [{"params": head_params, "lr": head_lr, "weight_decay": wd}]
    if bb_params:
        groups.append({"params": bb_params, "lr": bb_lr, "weight_decay": wd})
    return AdamW(groups)


def update_rolling_summary(backbone: str, folds_dir: Path, out_dir: Path, total_subjects: int, targets_all: np.ndarray, subjects_all: np.ndarray):
    rows = []
    oof_logits = np.zeros((len(targets_all), 5), dtype=np.float32)
    oof_gates = np.zeros((len(targets_all), 4), dtype=np.float32)
    done = np.zeros(len(targets_all), dtype=bool)

    for jp in sorted(folds_dir.glob("fold_*.json")):
        with open(jp) as f:
            r = json.load(f)
        rows.append(r)
        npz_p = jp.with_suffix(".npz")
        if npz_p.exists():
            d = np.load(npz_p)
            idx = d["orig_indices"]
            oof_logits[idx] = d["logits"]
            oof_gates[idx] = d["gates"]
            done[idx] = True

    if not rows:
        return
    rows.sort(key=lambda x: x["fold"])
    with open(out_dir / f"e2e_{backbone}_folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pooled = eval_metrics(softmax_np(oof_logits[done]), targets_all[done])
    keys = ["bin_acc", "bin_auroc", "acc3", "acc5", "macro_f1", "pa2_f1", "qwk"]
    summary = {
        "experiment": f"loso77_e2e_raw_video_{backbone}",
        "completed_folds": len(rows),
        "total_folds": total_subjects,
        "clips_evaluated": int(done.sum()),
        "pooled_oof_so_far": {k: float(v) for k, v in pooled.items()},
        "subject_mean_std": {
            k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]))]
            for k in keys
        },
        "mean_gate": {
            "vis": float(np.mean([r["gate_vis"] for r in rows])),
            "emo": float(np.mean([r["gate_emo"] for r in rows])),
            "au": float(np.mean([r["gate_au"] for r in rows])),
            "bio": float(np.mean([r["gate_bio"] for r in rows])),
        },
        "mean_fold_min": round(float(np.mean([r["elapsed_sec"] for r in rows])) / 60.0, 2),
    }
    with open(out_dir / f"e2e_{backbone}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if len(rows) == total_subjects:
        np.savez_compressed(
            out_dir / f"e2e_{backbone}_oof_logits.npz",
            logits=oof_logits, probs=softmax_np(oof_logits), gates=oof_gates,
            targets=targets_all, subjects=subjects_all, done=done,
        )


def run_backbone(backbone: str, args):
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    folds_dir = out_dir / f"{backbone}_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(root / "BioVid-DL/shared/cache/aligned_abc_full_16f_manifest.csv")
    subjects_all = manifest["canonical_subject"].astype(str).to_numpy()
    targets_all = manifest["class_id"].astype(np.int64).to_numpy()
    u_subjs = sorted(np.unique(subjects_all).tolist())
    subj_map = {s: i for i, s in enumerate(u_subjs)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_folds = len(u_subjs) if args.max_folds <= 0 else min(args.max_folds, len(u_subjs))
    print(
        f"\n{'='*86}\n[E2E LOSO-77 {backbone}] device={device} | epochs={args.epochs} (freeze={args.freeze_epochs}) "
        f"| head_lr={args.head_lr} bb_lr={args.bb_lr} | folds={n_folds}/{len(u_subjs)}\n{'='*86}",
        flush=True,
    )

    for fi in range(n_folds):
        test_s = u_subjs[fi]
        fold_json = folds_dir / f"fold_{fi:02d}_{test_s}.json"
        fold_npz = folds_dir / f"fold_{fi:02d}_{test_s}.npz"
        if fold_json.exists() and fold_npz.exists():
            print(f"[E2E {backbone} {fi+1:2d}/{n_folds}] {test_s:<11} already done — skipping (resume).", flush=True)
            continue

        ft0 = time.time()
        set_seed(args.seed + fi)
        te_mask = subjects_all == test_s
        tr_mask = ~te_mask
        tr_idx = np.where(tr_mask)[0]
        te_idx = np.where(te_mask)[0]

        tr_df = manifest.iloc[tr_idx].reset_index(drop=True)
        te_df = manifest.iloc[te_idx].reset_index(drop=True)
        tr_ds = V3BioVidDataset(tr_df, tr_idx, subj_map, root)
        te_ds = V3BioVidDataset(te_df, te_idx, subj_map, root)
        sampler = SubjectGroupedBatchSampler(tr_ds.subj_ids, subjects_per_batch=8, clips_per_subj=4, seed=args.seed + fi)
        nw = args.num_workers
        kw = {"num_workers": nw, "pin_memory": True, "persistent_workers": nw > 0}
        if nw > 0:
            kw["prefetch_factor"] = 3
        tr_loader = DataLoader(tr_ds, batch_sampler=sampler, **kw)
        te_loader = DataLoader(te_ds, batch_size=32, shuffle=False, num_workers=min(8, nw), pin_memory=True)

        model = GatedOrdinalV3(backbone_type=backbone, num_classes=5, dropout=args.dropout, pretrained=True).to(device)
        crit = SubjectPairwiseRankingLossV3(label_smoothing=0.05, mse_weight=0.5, coral_weight=0.3, rank_weight=0.6).to(device)
        aux_ce = nn.CrossEntropyLoss(label_smoothing=0.05)

        opt = make_optimizer(model, args.head_lr, args.bb_lr, args.wd, freeze_bb=(args.freeze_epochs > 0))
        sched = CosineAnnealingLR(opt, T_max=max(1, args.freeze_epochs if args.freeze_epochs > 0 else args.epochs), eta_min=1e-5)

        for ep in range(1, args.epochs + 1):
            if args.freeze_epochs > 0 and ep == args.freeze_epochs + 1:
                opt = make_optimizer(model, args.head_lr * 0.6, args.bb_lr, args.wd, freeze_bb=False)
                sched = CosineAnnealingLR(opt, T_max=max(1, args.epochs - args.freeze_epochs), eta_min=1e-6)
            model.train()
            for batch in tr_loader:
                frames = _prepare_frames(batch["frames"], device, is_training=True)
                f_emo = batch["f_emotion"].to(device, non_blocking=True)
                au_s = batch["au_seq"].to(device, non_blocking=True)
                au_f = batch["au_stats"].to(device, non_blocking=True)
                bw = batch["bio_wave"].to(device, non_blocking=True)
                bf = batch["bio_stats"].to(device, non_blocking=True)
                y = batch["label"].to(device, non_blocking=True)
                sid = batch["subj_id"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(frames, f_emo, au_s, au_f, bw, bf, modality_dropout=args.modality_dropout, return_aux=True)
                    lm, _ = crit(out["logits"], out["ordinal_logits"], y, sid)
                    loss = lm + 0.20 * aux_ce(out["bio_logits"], y) + 0.15 * aux_ce(out["au_logits"], y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        lg_list, gt_list, y_list = [], [], []
        with torch.no_grad():
            for batch in te_loader:
                frames = _prepare_frames(batch["frames"], device, is_training=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_te = model(
                        frames,
                        batch["f_emotion"].to(device, non_blocking=True),
                        batch["au_seq"].to(device, non_blocking=True),
                        batch["au_stats"].to(device, non_blocking=True),
                        batch["bio_wave"].to(device, non_blocking=True),
                        batch["bio_stats"].to(device, non_blocking=True),
                        return_aux=True,
                    )
                lg_list.append(out_te["logits"].float().cpu().numpy())
                gt_list.append(out_te["gates"].float().cpu().numpy())
                y_list.append(batch["label"].numpy())

        lg = np.concatenate(lg_list, axis=0).astype(np.float32)
        gt = np.concatenate(gt_list, axis=0).astype(np.float32)
        yt = np.concatenate(y_list, axis=0).astype(np.int64)
        m = eval_metrics(softmax_np(lg), yt)
        dt = time.time() - ft0

        row = {
            "fold": fi,
            "subject": test_s,
            "n_clips": int(len(yt)),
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
            "elapsed_sec": round(dt, 1),
        }
        np.savez_compressed(fold_npz, orig_indices=te_idx.astype(np.int32), logits=lg, gates=gt, targets=yt)
        with open(fold_json, "w") as f:
            json.dump(row, f, indent=2)
        update_rolling_summary(backbone, folds_dir, out_dir, len(u_subjs), targets_all, subjects_all)

        print(
            f"[E2E {backbone} {fi+1:2d}/{n_folds}] {test_s:<11} | Bin={row['bin_acc']*100:5.1f}% AUC={row['bin_auroc']:.3f} "
            f"3Cls={row['acc3']*100:5.1f}% 5Cls={row['acc5']*100:5.1f}% QWK={row['qwk']:+.3f} "
            f"G(v={row['gate_vis']:.2f},e={row['gate_emo']:.2f},a={row['gate_au']:.2f},b={row['gate_bio']:.2f}) | {dt/60:.1f}m",
            flush=True,
        )

        del model, opt, sched, tr_loader, te_loader, tr_ds, te_ds
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[DONE E2E LOSO-77 {backbone}] summary saved -> {out_dir / f'e2e_{backbone}_summary.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["3D_CNN", "videoSwin", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=5, help="5 covers all observed v3 CV5 best epochs [1-4]")
    ap.add_argument("--freeze-epochs", type=int, default=1)
    ap.add_argument("--head-lr", type=float, default=1.2e-4)
    ap.add_argument("--bb-lr", type=float, default=2.5e-5)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--modality-dropout", type=float, default=0.15)
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="outputs/server_rtx6000_neural_holdout/loso77_e2e_raw_video")
    args = ap.parse_args()

    bbs = ["3D_CNN", "videoSwin"] if args.backbone == "both" else [args.backbone]
    for bb in bbs:
        run_backbone(bb, args)

    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    p3 = out_dir / "e2e_3D_CNN_oof_logits.npz"
    ps = out_dir / "e2e_videoSwin_oof_logits.npz"
    if p3.exists() and ps.exists():
        d3, ds = np.load(p3), np.load(ps)
        done = d3["done"] & ds["done"]
        m = eval_metrics(softmax_np(0.5 * (d3["logits"][done] + ds["logits"][done])), d3["targets"][done])
        with open(out_dir / "e2e_ensemble_summary.json", "w") as f:
            json.dump({"experiment": "loso77_e2e_3D_plus_videoSwin_ens", "clips": int(done.sum()), "pooled_oof": {k: float(v) for k, v in m.items()}}, f, indent=2)
        print(
            f"[DONE E2E ENSEMBLE] Bin={m['bin_acc']*100:.2f}% AUC={m['bin_auroc']:.4f} "
            f"3Cls={m['triage3_acc']*100:.2f}% 5Cls={m['cls5_acc']*100:.2f}% MacF1={m['cls5_f1']:.4f} QWK={m['qwk']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
