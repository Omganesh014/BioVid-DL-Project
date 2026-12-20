"""v2 Trainer: Gated Multimodal Fusion + 18-d Bio Stats + Ordinal Loss + 2-Stage FT + 5-Fold Subject CV."""
import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.calibrate_and_ensemble import (
    eval_metrics,
    fit_binary_threshold,
    fit_temperature,
    softmax_np,
    subject_cluster_bootstrap_ci,
)
from src.config import LocalPipelineConfig
from src.models.gated_v2 import GatedOrdinalMultimodal, OrdinalPainLoss
from src.preprocess import AlignedBioVidDataset
from src.train_eval import _prepare_frames, set_seed


def make_subject_cv_split(manifest_df: pd.DataFrame, fold: int, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Assigns deterministic non-overlapping subject-independent train/val/test splits for 5-fold CV."""
    df = manifest_df.copy()
    subjs = sorted(df["canonical_subject"].astype(str).unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(subjs))
    folds = np.array_split(perm, n_folds)
    test_idx = set(folds[fold])
    val_idx = set(folds[(fold + 1) % n_folds])
    test_s = {subjs[i] for i in test_idx}
    val_s = {subjs[i] for i in val_idx}

    def _map(s: str) -> str:
        if s in test_s:
            return "test"
        if s in val_s:
            return "val"
        return "train"

    df["split"] = df["canonical_subject"].astype(str).map(_map)
    return df


def _build_loaders(df: pd.DataFrame, cfg: LocalPipelineConfig, batch_size: int = 32) -> Tuple[DataLoader, DataLoader, DataLoader, np.ndarray, np.ndarray]:
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)
    assert set(tr_df["canonical_subject"]).isdisjoint(va_df["canonical_subject"])
    assert set(tr_df["canonical_subject"]).isdisjoint(te_df["canonical_subject"])
    assert set(va_df["canonical_subject"]).isdisjoint(te_df["canonical_subject"])

    nw = min(12, cfg.num_workers)
    kw = {"num_workers": nw, "pin_memory": True, "persistent_workers": nw > 0}
    if nw > 0:
        kw["prefetch_factor"] = 4
    tr_ds = AlignedBioVidDataset(tr_df, cfg.project_root, is_training=True, num_frames=cfg.num_frames, return_uint8=True)
    va_ds = AlignedBioVidDataset(va_df, cfg.project_root, is_training=False, num_frames=cfg.num_frames, return_uint8=True)
    te_ds = AlignedBioVidDataset(te_df, cfg.project_root, is_training=False, num_frames=cfg.num_frames, return_uint8=True)
    return (
        DataLoader(tr_ds, batch_size=batch_size, shuffle=True, **kw),
        DataLoader(va_ds, batch_size=batch_size, shuffle=False, **kw),
        DataLoader(te_ds, batch_size=batch_size, shuffle=False, **kw),
        va_df["canonical_subject"].astype(str).to_numpy(),
        te_df["canonical_subject"].astype(str).to_numpy(),
    )


@torch.inference_mode()
def evaluate_v2(model: GatedOrdinalMultimodal, loader: DataLoader, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ce = nn.CrossEntropyLoss()
    total_loss, n_seen = 0.0, 0
    l_all, p_all, t_all, g_all = [], [], [], []
    for batch in loader:
        frames = _prepare_frames(batch["frames"], device, is_training=False)
        f_emo = batch["f_emotion"].to(device, non_blocking=True)
        bio = batch["bio"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(frames, f_emo, bio, modality_dropout=0.0, return_aux=True)
            loss = ce(out["logits"], targets)
        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        n_seen += bs
        lf = out["logits"].float()
        l_all.append(lf.cpu().numpy())
        p_all.append(F.softmax(lf, dim=-1).cpu().numpy())
        t_all.append(targets.cpu().numpy())
        g_all.append(out["gates"].float().cpu().numpy())
    return (
        total_loss / max(1, n_seen),
        np.concatenate(l_all, axis=0),
        np.concatenate(p_all, axis=0),
        np.concatenate(t_all, axis=0),
        np.concatenate(g_all, axis=0),
    )


def _make_stage_optimizer(model: GatedOrdinalMultimodal, head_lr: float, backbone_lr: float, wd: float, freeze_backbone: bool) -> AdamW:
    model.set_backbone_trainable(not freeze_backbone)
    groups: Dict[Tuple[float, float], List[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = backbone_lr if name.startswith("video_backbone.") else head_lr
        w_d = 0.0 if (p.ndim < 2 or name.endswith(".bias")) else wd
        groups.setdefault((lr, w_d), []).append(p)
    return AdamW([{"params": ps, "lr": lr, "weight_decay": w_d} for (lr, w_d), ps in groups.items()])


def train_v2_model(
    model_type: str,
    df_split: pd.DataFrame,
    cfg: LocalPipelineConfig,
    out_dir: Path,
    tag: str,
    epochs: int = 10,
    freeze_epochs: int = 2,
    head_lr: float = 1e-4,
    backbone_lr: float = 3e-5,
    weight_decay: float = 1e-3,
    dropout: float = 0.35,
    label_smoothing: float = 0.05,
    modality_dropout: float = 0.15,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    logs_dir = out_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GatedOrdinalMultimodal(backbone_type=model_type, num_classes=5, dropout=dropout, pretrained=True).to(device)
    criterion = OrdinalPainLoss(label_smoothing=label_smoothing, mse_weight=0.5, coral_weight=0.3).to(device)
    aux_ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    tr_loader, va_loader, te_loader, va_subjs, te_subjs = _build_loaders(df_split, cfg, batch_size=32)

    optimizer = _make_stage_optimizer(model, head_lr=head_lr, backbone_lr=backbone_lr, wd=weight_decay, freeze_backbone=(freeze_epochs > 0))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, freeze_epochs if freeze_epochs > 0 else epochs), eta_min=1e-5)

    best_val_loss = float("inf")
    best_epoch = 0
    best_ckpt = ckpt_dir / f"{tag}_best.pt"
    history = []

    print(f"\n{'='*76}")
    print(f"[v2:{tag}] backbone={model_type} | epochs={epochs} (freeze={freeze_epochs}) | head_lr={head_lr} bb_lr={backbone_lr} wd={weight_decay} drop={dropout} mod_drop={modality_dropout} ls={label_smoothing}")
    print(f"{'='*76}", flush=True)

    for ep in range(1, epochs + 1):
        if freeze_epochs > 0 and ep == freeze_epochs + 1:
            print(f"[v2:{tag}] Stage 2: Unfreezing visual backbone at lr={backbone_lr}", flush=True)
            optimizer = _make_stage_optimizer(model, head_lr=head_lr * 0.7, backbone_lr=backbone_lr, wd=weight_decay, freeze_backbone=False)
            scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs - freeze_epochs), eta_min=1e-6)

        t0 = time.time()
        model.train()
        run_loss, correct, n_seen = 0.0, 0, 0
        for batch in tr_loader:
            frames = _prepare_frames(batch["frames"], device, is_training=True)
            f_emo = batch["f_emotion"].to(device, non_blocking=True)
            bio = batch["bio"].to(device, non_blocking=True)
            targets = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(frames, f_emo, bio, modality_dropout=modality_dropout, return_aux=True)
                loss = (
                    criterion(out["logits"], out["ordinal_logits"], targets)
                    + 0.25 * aux_ce(out["bio_logits"], targets)
                    + 0.15 * aux_ce(out["emo_logits"], targets)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            bs = targets.size(0)
            run_loss += float(loss.item()) * bs
            correct += int((out["logits"].argmax(dim=1) == targets).sum().item())
            n_seen += bs

        scheduler.step()
        val_loss, v_log, v_prob, v_tgt, v_gates = evaluate_v2(model, va_loader, device)
        vm = eval_metrics(v_prob, v_tgt, tau=0.5)
        dt = time.time() - t0
        saved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            torch.save(model.state_dict(), best_ckpt)
            saved = " [BEST VAL SAVED]"
        mg = v_gates.mean(axis=0)
        row = {
            "epoch": ep,
            "train_loss": round(run_loss / max(1, n_seen), 4),
            "train_acc": round(correct / max(1, n_seen), 4),
            "val_loss": round(val_loss, 4),
            "val_cls5_acc": round(vm["cls5_acc"], 4),
            "val_cls5_f1": round(vm["cls5_f1"], 4),
            "val_qwk": round(vm["qwk"], 4),
            "val_f1_pa2": round(vm["f1_pa2"], 4),
            "val_bin_acc": round(vm["bin_acc"], 4),
            "val_bin_auroc": round(vm["bin_auroc"], 4),
            "gate_vis": round(float(mg[0]), 3),
            "gate_emo": round(float(mg[1]), 3),
            "gate_bio": round(float(mg[2]), 3),
            "dt_sec": round(dt, 2),
        }
        history.append(row)
        print(
            f"Ep [{ep:02d}/{epochs}] ({dt:.1f}s) | Tr Acc {row['train_acc']:.4f} | "
            f"Val Loss {val_loss:.4f} 5Cls {vm['cls5_acc']:.4f} QWK {vm['qwk']:+.3f} PA2_F1 {vm['f1_pa2']:.3f} "
            f"Bin {vm['bin_acc']:.4f} AUC {vm['bin_auroc']:.4f} | Gates [V={mg[0]:.2f} E={mg[1]:.2f} B={mg[2]:.2f}]{saved}",
            flush=True,
        )

    pd.DataFrame(history).to_csv(logs_dir / f"{tag}_history.csv", index=False)

    # Restore best val checkpoint, fit calibration strictly on val, evaluate once on test
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    val_loss, v_log, v_prob, v_tgt, v_gates = evaluate_v2(model, va_loader, device)
    te_loss, t_log, t_prob, t_tgt, t_gates = evaluate_v2(model, te_loader, device)

    np.savez_compressed(logs_dir / f"{tag}_val_logits.npz", logits=v_log, probs=v_prob, targets=v_tgt, subjects=va_subjs, gates=v_gates)
    np.savez_compressed(logs_dir / f"{tag}_test_logits.npz", logits=t_log, probs=t_prob, targets=t_tgt, subjects=te_subjs, gates=t_gates)

    T = fit_temperature(v_log, v_tgt)
    v_cal = softmax_np(v_log, T)
    t_cal = softmax_np(t_log, T)
    tau = fit_binary_threshold(v_cal, v_tgt)

    m_raw = eval_metrics(t_prob, t_tgt, tau=0.5)
    m_cal = eval_metrics(t_cal, t_tgt, tau=tau)
    ci = subject_cluster_bootstrap_ci(t_cal, t_tgt, te_subjs, tau=tau, n_boot=2000)

    print(
        f"  [TEST RAW {tag}] 5Cls={m_raw['cls5_acc']:.4f} F1={m_raw['cls5_f1']:.4f} QWK={m_raw['qwk']:+.4f} PA2_F1={m_raw['f1_pa2']:.4f} | "
        f"Bin={m_raw['bin_acc']:.4f} (S={m_raw['bin_sens']:.3f}/Sp={m_raw['bin_spec']:.3f}) AUC={m_raw['bin_auroc']:.4f}",
        flush=True,
    )
    print(
        f"  [TEST CAL {tag}] T={T:.3f} tau={tau:.3f} | 5Cls={m_cal['cls5_acc']:.4f} CI={ci['cls5_acc']} QWK={m_cal['qwk']:+.4f} CI={ci['qwk']} | "
        f"Bin={m_cal['bin_acc']:.4f} CI={ci['bin_acc']} (S={m_cal['bin_sens']:.3f}/Sp={m_cal['bin_spec']:.3f}) AUC={m_cal['bin_auroc']:.4f}",
        flush=True,
    )

    del model, optimizer, scheduler, tr_loader, va_loader, te_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "tag": tag,
        "backbone": model_type,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "val_T": round(T, 4),
        "val_tau": round(tau, 4),
        "test_raw": {k: round(float(v), 4) for k, v in m_raw.items()},
        "test_cal": {k: round(float(v), 4) for k, v in m_cal.items()},
        "ci95": {k: [float(v[0]), float(v[1])] for k, v in ci.items()},
        "mean_test_gates": [round(float(x), 4) for x in t_gates.mean(axis=0).tolist()],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="Multimodal_CNN,3D_CNN,videoSwin")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--out-subdir", type=str, default="server_rtx6000_v2")
    parser.add_argument("--cv-folds", type=int, default=0, help="If >0, run subject-independent K-fold CV on --models")
    parser.add_argument("--fold", type=int, default=-1, help="Run a specific fold (0..K-1) or -1 for all folds")
    args = parser.parse_args()

    cfg = LocalPipelineConfig(profile="server_48gb", epochs=args.epochs)
    set_seed(cfg.seed)
    out_dir = cfg.project_root / "outputs" / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(cfg.aligned_manifest_csv)
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    summary_path = out_dir / "v2_summary.json"
    summary: Dict = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    if args.cv_folds > 0:
        folds = [args.fold] if args.fold >= 0 else list(range(args.cv_folds))
        for m in model_list:
            for fk in folds:
                tag = f"{m}_cv{args.cv_folds}_f{fk}"
                if tag in summary:
                    print(f"[SKIP] Already completed {tag}")
                    continue
                df_f = make_subject_cv_split(manifest_df, fold=fk, n_folds=args.cv_folds, seed=cfg.seed)
                summary[tag] = train_v2_model(
                    m, df_f, cfg, out_dir, tag=tag, epochs=args.epochs, freeze_epochs=args.freeze_epochs,
                )
                summary_path.write_text(json.dumps(summary, indent=2))
    else:
        for m in model_list:
            tag = f"{m}_v2"
            if tag in summary:
                print(f"[SKIP] Already completed {tag}")
                continue
            summary[tag] = train_v2_model(
                m, manifest_df, cfg, out_dir, tag=tag, epochs=args.epochs, freeze_epochs=args.freeze_epochs,
            )
            summary_path.write_text(json.dumps(summary, indent=2))

    print(f"V2 RUN COMPLETE -> {summary_path}")


if __name__ == "__main__":
    main()
