#!/usr/bin/env python3
"""
Experiment #4: Neural Few-Shot Subject Adaptation [SEPARATE FROM ZERO-SHOT!]
Uses the saved 5-fold CV Multimodal_CNN_v3 *_best.pt checkpoints (strictly unseen
test subjects per fold!), extracts frozen branch embeddings [z_vis, z_emo, z_au, z_bio]
once per test clip, then evaluates:
  - 0-shot raw (zero-leakage reference)
  - k-shot BL1+PA4 adaptation (k=1, 3, 5; PA1/PA2/PA3 strictly unseen!)
  - k-shot all-5-class adaptation (k=1, 3, 5; personalized upper bound)
Fine-tunes ONLY the 4-way fusion_gate + cls_head with L2 anchor toward the pretrained weights.
"""
import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.calibrate_and_ensemble import eval_metrics, softmax_np
from src.config import LocalPipelineConfig
from src.models.gated_v3 import GatedOrdinalV3
from src.train_eval import _prepare_frames, set_seed
from src.train_v2_gated_ordinal import make_subject_cv_split
from src.train_v3_subj_rank import V3BioVidDataset


@torch.no_grad()
def extract_fold_embeddings(model: GatedOrdinalV3, loader: DataLoader, device: torch.device) -> Dict[str, np.ndarray]:
    model.eval()
    zv, ze, za, zb, ys, ss, raw_logits = [], [], [], [], [], [], []
    for batch in loader:
        frames = _prepare_frames(batch["frames"], device, is_training=False)
        f_emo = batch["f_emotion"].to(device, non_blocking=True)
        au_seq = batch["au_seq"].to(device, non_blocking=True)
        au_st = batch["au_stats"].to(device, non_blocking=True)
        bw = batch["bio_wave"].to(device, non_blocking=True)
        bs = batch["bio_stats"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = model.encode_video(frames)
            e = model.emotion_encoder(f_emo)
            a = model.au_encoder(au_seq, au_st)
            b = torch.cat([model.sensory_encoder(bw), model.bio_stats_proj(bs)], dim=-1)
            fused, _ = model.fusion_gate(v, e, a, b)
            lg = model.cls_head(fused)
        zv.append(v.float().cpu().numpy())
        ze.append(e.float().cpu().numpy())
        za.append(a.float().cpu().numpy())
        zb.append(b.float().cpu().numpy())
        raw_logits.append(lg.float().cpu().numpy())
        ys.append(batch["label"].numpy())
        ss.extend(batch["subj_name"])
    return {
        "z_vis": np.concatenate(zv, axis=0),
        "z_emo": np.concatenate(ze, axis=0),
        "z_au": np.concatenate(za, axis=0),
        "z_bio": np.concatenate(zb, axis=0),
        "raw_logits": np.concatenate(raw_logits, axis=0),
        "targets": np.concatenate(ys, axis=0),
        "subjects": np.array(ss),
    }


class _NamedV3Dataset(V3BioVidDataset):
    def __getitem__(self, idx: int):
        item = super().__getitem__(idx)
        item["subj_name"] = str(self.df.iloc[idx]["canonical_subject"])
        return item


def adapt_gate_and_head(
    base_gate_sd: Dict,
    base_head_sd: Dict,
    gate_template: nn.Module,
    head_template: nn.Module,
    zv: torch.Tensor,
    ze: torch.Tensor,
    za: torch.Tensor,
    zb: torch.Tensor,
    y_cal: torch.Tensor,
    steps: int = 35,
    lr: float = 3e-4,
    l2_anchor: float = 5e-2,
    device: torch.device = torch.device("cuda"),
):
    gate = copy.deepcopy(gate_template).to(device)
    head = copy.deepcopy(head_template).to(device)
    gate.load_state_dict(base_gate_sd)
    head.load_state_dict(base_head_sd)
    gate.train()
    head.train()
    params = list(gate.parameters()) + list(head.parameters())
    anchors = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    levels = torch.arange(5, device=device, dtype=torch.float32)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        fused, _ = gate(zv, ze, za, zb)
        lg = head(fused)
        ce = F.cross_entropy(lg, y_cal, label_smoothing=0.05)
        exp_y = (F.softmax(lg, dim=-1) * levels).sum(dim=-1)
        mse = F.mse_loss(exp_y, y_cal.float())
        anch = sum(((p - a) ** 2).sum() for p, a in zip(params, anchors))
        loss = ce + 0.35 * mse + l2_anchor * anch
        loss.backward()
        opt.step()

    gate.eval()
    head.eval()
    return gate, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, default="outputs/server_rtx6000_v3_cv5_multimodal/checkpoints")
    ap.add_argument("--out-dir", type=str, default="outputs/server_rtx6000_neural_holdout/fewshot_adapt")
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--l2-anchor", type=float, default=5e-2)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = LocalPipelineConfig(project_root=root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(root / "BioVid-DL/shared/cache/aligned_abc_full_16f_manifest.csv")
    t_all = time.time()

    all_raw_probs, all_targets = [], []
    adapted_store: Dict[str, List[np.ndarray]] = {}
    adapted_y: Dict[str, List[np.ndarray]] = {}

    protocols = [
        ("bl1_pa4_1shot", [0, 4], 1),
        ("bl1_pa4_3shot", [0, 4], 3),
        ("bl1_pa4_5shot", [0, 4], 5),
        ("all5_1shot", [0, 1, 2, 3, 4], 1),
        ("all5_3shot", [0, 1, 2, 3, 4], 3),
        ("all5_5shot", [0, 1, 2, 3, 4], 5),
    ]
    for name, _, _ in protocols:
        for d in range(args.draws):
            key = f"{name}_d{d}"
            adapted_store[key] = []
            adapted_y[key] = []

    print(f"[Few-Shot Adapt] device={device} | steps={args.steps} lr={args.lr} l2_anchor={args.l2_anchor} draws={args.draws}", flush=True)

    for fold in range(5):
        ft0 = time.time()
        ckpt = root / args.ckpt_dir / f"Multimodal_CNN_v3_cv5_f{fold}_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        df_split = make_subject_cv_split(manifest, fold=fold, n_folds=5, seed=42)
        te_mask = (df_split["split"] == "test").to_numpy()
        te_df = df_split[te_mask].reset_index(drop=True)
        te_orig = np.where(te_mask)[0]
        subjs_all = sorted(df_split["canonical_subject"].astype(str).unique())
        smap = {s: i for i, s in enumerate(subjs_all)}
        ds = _NamedV3Dataset(te_df, te_orig, smap, root)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8, pin_memory=True)

        model = GatedOrdinalV3(backbone_type="Multimodal_CNN", num_classes=5, dropout=0.35, pretrained=False).to(device)
        sd = torch.load(ckpt, map_location=device)
        model.load_state_dict(sd["model_state_dict"] if isinstance(sd, dict) and "model_state_dict" in sd else sd)

        emb = extract_fold_embeddings(model, loader, device)
        base_gate_sd = copy.deepcopy(model.fusion_gate.state_dict())
        base_head_sd = copy.deepcopy(model.cls_head.state_dict())
        gate_tpl = copy.deepcopy(model.fusion_gate).cpu()
        head_tpl = copy.deepcopy(model.cls_head).cpu()
        del model
        torch.cuda.empty_cache()

        all_raw_probs.append(softmax_np(emb["raw_logits"]))
        all_targets.append(emb["targets"])

        u_s = np.unique(emb["subjects"])
        zv_all = torch.from_numpy(emb["z_vis"]).to(device)
        ze_all = torch.from_numpy(emb["z_emo"]).to(device)
        za_all = torch.from_numpy(emb["z_au"]).to(device)
        zb_all = torch.from_numpy(emb["z_bio"]).to(device)
        y_all = torch.from_numpy(emb["targets"]).long().to(device)

        for name, classes, k in protocols:
            for d in range(args.draws):
                rng = np.random.default_rng(args.seed + fold * 100 + d)
                key = f"{name}_d{d}"
                for s in u_s:
                    ms = np.where(emb["subjects"] == s)[0]
                    cal_idx = []
                    for c in classes:
                        cand = ms[emb["targets"][ms] == c]
                        cal_idx.append(rng.choice(cand, size=k, replace=False))
                    cal_idx = np.concatenate(cal_idx)
                    eval_idx = np.setdiff1d(ms, cal_idx, assume_unique=True)

                    ci = torch.from_numpy(cal_idx).to(device)
                    ei = torch.from_numpy(eval_idx).to(device)
                    gate_a, head_a = adapt_gate_and_head(
                        base_gate_sd, base_head_sd, gate_tpl, head_tpl,
                        zv_all[ci], ze_all[ci], za_all[ci], zb_all[ci], y_all[ci],
                        steps=args.steps, lr=args.lr, l2_anchor=args.l2_anchor, device=device,
                    )
                    with torch.no_grad():
                        fused_e, _ = gate_a(zv_all[ei], ze_all[ei], za_all[ei], zb_all[ei])
                        lg_e = head_a(fused_e).cpu().numpy()
                    adapted_store[key].append(softmax_np(lg_e))
                    adapted_y[key].append(emb["targets"][eval_idx])

        print(f"[Few-Shot Adapt] Fold {fold}/4 ({len(u_s)} test subjects) done in {time.time()-ft0:.1f}s", flush=True)

    raw_m = eval_metrics(np.concatenate(all_raw_probs, axis=0), np.concatenate(all_targets, axis=0))
    results = {
        "flag": "SUBJECT_ADAPTIVE_NOT_ZERO_SHOT",
        "total_sec": round(time.time() - t_all, 2),
        "0shot_raw_multimodal_v3": {k: float(v) for k, v in raw_m.items() if isinstance(v, (int, float, np.floating, np.integer))},
        "protocols": {},
    }
    print(
        f"\n[0-shot raw MM_v3] Bin={raw_m['bin_acc']*100:.2f}% AUC={raw_m['bin_auroc']:.4f} "
        f"3Cls={raw_m['triage3_acc']*100:.2f}% 5Cls={raw_m['cls5_acc']*100:.2f}% "
        f"MacF1={raw_m['cls5_f1']:.4f} QWK={raw_m['qwk']:+.4f}",
        flush=True,
    )
    for name, _, _ in protocols:
        ms = []
        for d in range(args.draws):
            key = f"{name}_d{d}"
            m = eval_metrics(np.concatenate(adapted_store[key], axis=0), np.concatenate(adapted_y[key], axis=0))
            ms.append(m)
        avg = {
            k: [float(np.mean([x[k] for x in ms])), float(np.std([x[k] for x in ms]))]
            for k in ["bin_acc", "bin_auroc", "triage3_acc", "cls5_acc", "cls5_f1", "f1_pa2", "qwk"]
            if k in ms[0]
        }
        results["protocols"][name] = avg
        print(
            f"[{name:<14}] Bin={avg['bin_acc'][0]*100:.2f}% AUC={avg['bin_auroc'][0]:.4f} "
            f"3Cls={avg['triage3_acc'][0]*100:.2f}% 5Cls={avg['cls5_acc'][0]*100:.2f}% "
            f"MacF1={avg['cls5_f1'][0]:.4f} QWK={avg['qwk'][0]:+.4f}",
            flush=True,
        )

    with open(out_dir / "fewshot_adapt_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_dir / 'fewshot_adapt_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
