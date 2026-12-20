"""Memory-safe RTX 4050 training, validation checkpointing, test evaluation, and comparison matrix."""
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from src.config import IMAGENET_MEAN, IMAGENET_STD, LocalPipelineConfig, PAIN_CLASSES
from src.models import (
    DualStreamCNNLSTM,
    DualStreamResNet50,
    DualStreamViViT,
    MultimodalCNN,
    Part2_3DCNN_EmotionSensory,
    Part2_VideoSwin_EmotionSensory,
)
from src.preprocess import build_aligned_abc_cache, build_dataloaders, build_full_aligned_abc_cache


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")


_NORM_STATS: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}


def _prepare_frames(
    frames: torch.Tensor,
    device: torch.device,
    is_training: bool,
    augment_reg: bool = False,
) -> torch.Tensor:
    """Transfers uint8 (B, T, H, W, 3) to device and normalizes in bfloat16/float32 on GPU."""
    frames = frames.to(device, non_blocking=True)
    if frames.dtype == torch.uint8:
        key = str(device)
        if key not in _NORM_STATS:
            mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
            std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
            _NORM_STATS[key] = (mean_t, std_t)
        mean_t, std_t = _NORM_STATS[key]
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        x = frames.permute(0, 1, 4, 2, 3).to(dtype=dtype) * (1.0 / 255.0)
        if is_training:
            flip_mask = torch.rand(x.size(0), device=device) < 0.5
            if flip_mask.any():
                x[flip_mask] = torch.flip(x[flip_mask], dims=[-1])
            if augment_reg:
                gain = torch.empty((x.size(0), 1, 1, 1, 1), device=device, dtype=dtype).uniform_(0.9, 1.1)
                bias = torch.empty((x.size(0), 1, 1, 1, 1), device=device, dtype=dtype).uniform_(-0.05, 0.05)
                x = torch.clamp(x * gain + bias, 0.0, 1.0)
        return (x - mean_t.to(dtype=dtype)) / std_t.to(dtype=dtype)
    return frames


def compute_multitask_metrics(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Computes Accuracy, Macro-F1, and AUROC across 5-Class, 3-Class Triage, and Binary (BL1 vs PA4)."""
    # 1. 5-Class (BL1..PA4)
    y_pred_5 = probs.argmax(axis=1)
    acc_5 = float(accuracy_score(y_true, y_pred_5))
    f1_5 = float(f1_score(y_true, y_pred_5, average="macro", zero_division=0))
    try:
        auc_5 = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auc_5 = float("nan")

    # 2. 3-Class Triage: 0=BL1, 1=PA1+PA2, 2=PA3+PA4
    map_3 = np.array([0, 1, 1, 2, 2], dtype=np.int64)
    y_true_3 = map_3[y_true]
    probs_3 = np.stack([
        probs[:, 0],
        probs[:, 1] + probs[:, 2],
        probs[:, 3] + probs[:, 4],
    ], axis=1)
    probs_3 = probs_3 / np.clip(probs_3.sum(axis=1, keepdims=True), 1e-8, None)
    y_pred_3 = probs_3.argmax(axis=1)
    acc_3 = float(accuracy_score(y_true_3, y_pred_3))
    f1_3 = float(f1_score(y_true_3, y_pred_3, average="macro", zero_division=0))
    try:
        auc_3 = float(roc_auc_score(y_true_3, probs_3, multi_class="ovr", average="macro"))
    except ValueError:
        auc_3 = float("nan")

    # 3. Binary (BL1 vs PA4)
    mask_bin = (y_true == 0) | (y_true == 4)
    if mask_bin.sum() >= 2 and len(np.unique(y_true[mask_bin])) == 2:
        yb = (y_true[mask_bin] == 4).astype(np.int64)
        pb = probs[mask_bin, 4] / np.clip(probs[mask_bin, 0] + probs[mask_bin, 4], 1e-8, None)
        yp = (pb >= 0.5).astype(np.int64)
        acc_b = float(accuracy_score(yb, yp))
        f1_b = float(f1_score(yb, yp, average="macro", zero_division=0))
        auc_b = float(roc_auc_score(yb, pb))
    else:
        acc_b = f1_b = auc_b = float("nan")

    return {
        "bin_acc": acc_b,
        "bin_f1": f1_b,
        "bin_auroc": auc_b,
        "triage3_acc": acc_3,
        "triage3_f1": f1_3,
        "triage3_auroc": auc_3,
        "cls5_acc": acc_5,
        "cls5_f1": f1_5,
        "cls5_auroc": auc_5,
    }


def _forward_model(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    family: str,
    device: torch.device,
    mode: str = "full",
    return_all_heads: bool = False,
    is_training: bool = False,
    augment_reg: bool = False,
):
    frames = _prepare_frames(batch["frames"], device, is_training=is_training, augment_reg=augment_reg)
    if family == "part1":
        return model(frames)
    f_emotion = batch["f_emotion"].to(device, non_blocking=True)
    bio = batch["bio"].to(device, non_blocking=True)
    if is_training and augment_reg:
        f_emotion = f_emotion + 0.05 * torch.randn_like(f_emotion)
        bio = bio + 0.05 * torch.randn_like(bio)
    return model(frames, f_emotion, bio, mode=mode, return_all_heads=return_all_heads)


@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    loader,
    family: str,
    device: torch.device,
    mode: str = "full",
) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, float]]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    n_samples = 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for batch in loader:
        targets = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = _forward_model(model, batch, family, device, mode=mode, return_all_heads=False)
            loss = criterion(logits, targets)
        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        n_samples += bs
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    metrics = compute_multitask_metrics(probs_arr, targets_arr)
    return total_loss / max(1, n_samples), probs_arr, targets_arr, metrics


_BACKBONE_PREFIXES = (
    "rgb_encoder.",
    "temp_encoder.",
    "rgb_vivit.",
    "rgb_cnn.",
    "tmp_cnn.",
    "video_backbone.",
    "visual_encoder.",
)


def _build_optimizer(model: nn.Module, cfg: LocalPipelineConfig) -> AdamW:
    """Builds AdamW with optional differential backbone LR and no weight decay on norms/biases."""
    if cfg.backbone_lr is None:
        return AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    groups: Dict[Tuple[float, float], List[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = cfg.backbone_lr if name.startswith(_BACKBONE_PREFIXES) else cfg.lr
        wd = 0.0 if (param.ndim < 2 or name.endswith(".bias")) else cfg.weight_decay
        groups.setdefault((lr, wd), []).append(param)
    param_groups = [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()]
    return AdamW(param_groups)


def train_one_model(
    model_name: str,
    model: nn.Module,
    family: str,
    manifest_df: pd.DataFrame,
    cfg: LocalPipelineConfig,
    epochs: Optional[int] = None,
) -> Dict:
    """Trains a single model across all epochs (no early stopping) with val checkpointing and post-training test eval."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    batch_size = cfg.batch_sizes[model_name]
    accum_steps = max(1, cfg.effective_batch_size // batch_size)
    total_epochs = epochs or cfg.epochs

    train_loader, val_loader, test_loader = build_dataloaders(manifest_df, cfg, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = _build_optimizer(model, cfg)
    if cfg.warmup_epochs > 0 and cfg.warmup_epochs < total_epochs:
        warmup = LinearLR(optimizer, start_factor=0.2, total_iters=cfg.warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=total_epochs - cfg.warmup_epochs, eta_min=1e-6)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[cfg.warmup_epochs])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)

    best_val_loss = float("inf")
    best_epoch = 0
    best_ckpt = cfg.checkpoints_dir / f"{model_name}_best.pt"
    last_ckpt = cfg.checkpoints_dir / f"{model_name}_last.pt"
    history: List[Dict] = []

    print(f"\n{'='*72}")
    print(
        f"[{model_name}] family={family} | bs={batch_size} accum={accum_steps} eff_bs={batch_size*accum_steps} "
        f"| epochs={total_epochs} | lr={cfg.lr} bb_lr={cfg.backbone_lr} wd={cfg.weight_decay} "
        f"drop={cfg.dropout} ls={cfg.label_smoothing} aug={cfg.augment_reg}"
    )
    print(f"{'='*72}")

    for ep in range(1, total_epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_seen = 0
        correct = 0

        for step, batch in enumerate(train_loader, start=1):
            targets = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if family == "part1":
                    logits = _forward_model(model, batch, family, device, is_training=True, augment_reg=cfg.augment_reg)
                    loss = criterion(logits, targets)
                elif family == "part2":
                    out_dict = _forward_model(model, batch, family, device, return_all_heads=True, is_training=True, augment_reg=cfg.augment_reg)
                    logits = out_dict["full"]
                    loss = (
                        criterion(out_dict["full"], targets)
                        + 0.35 * criterion(out_dict["emotions_only"], targets)
                        + 0.35 * criterion(out_dict["emotion_sensory"], targets)
                    )
                else:  # part3
                    out_dict = _forward_model(model, batch, family, device, return_all_heads=True, is_training=True, augment_reg=cfg.augment_reg)
                    logits = out_dict["full"]
                    loss = (
                        criterion(out_dict["full"], targets)
                        + 0.35 * criterion(out_dict["video_only"], targets)
                        + 0.35 * criterion(out_dict["emotions_only"], targets)
                        + 0.35 * criterion(out_dict["video_plus_emotions"], targets)
                    )

                scaled_loss = loss / accum_steps

            scaled_loss.backward()
            if step % accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            bs = targets.size(0)
            run_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            n_seen += bs

        scheduler.step()
        train_loss = run_loss / max(1, n_seen)
        train_acc = correct / max(1, n_seen)

        # Validation ONLY (strictly no test evaluation during training)
        val_loss, _, _, val_m = evaluate_split(model, val_loader, family, device, mode="full")
        dt = time.time() - t0
        saved_tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            torch.save(model.state_dict(), best_ckpt)
            saved_tag = " [BEST VAL SAVED]"

        row = {
            "epoch": ep,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_cls5_acc": round(val_m["cls5_acc"], 4),
            "val_cls5_f1": round(val_m["cls5_f1"], 4),
            "val_cls5_auroc": round(val_m["cls5_auroc"], 4),
            "dt_sec": round(dt, 2),
        }
        history.append(row)
        print(
            f"Ep [{ep:02d}/{total_epochs}] ({dt:.1f}s) | "
            f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} Acc {val_m['cls5_acc']:.4f} F1 {val_m['cls5_f1']:.4f}{saved_tag}"
        )

    torch.save(model.state_dict(), last_ckpt)
    pd.DataFrame(history).to_csv(cfg.logs_dir / f"{model_name}_history.csv", index=False)

    # Restore best validated checkpoint for final ONE-TIME test evaluation
    print(f"[{model_name}] Training complete. Restoring best val ckpt (epoch {best_epoch}, val_loss={best_val_loss:.4f}) for held-out TEST evaluation...")
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    modes_to_eval = ["full"]
    if family == "part2":
        modes_to_eval = ["full", "emotions_only", "emotion_sensory"]
    elif family == "part3":
        modes_to_eval = ["full", "video_only", "emotions_only", "video_plus_emotions"]

    eval_outputs: Dict[str, Dict] = {}
    for m_name in modes_to_eval:
        te_loss, probs, targets, te_m = evaluate_split(model, test_loader, family, device, mode=m_name)
        np.savez_compressed(
            cfg.logs_dir / f"{model_name}_{m_name}_test_outputs.npz",
            probs=probs,
            targets=targets,
        )
        eval_outputs[m_name] = {
            "test_loss": round(te_loss, 4),
            **te_m,
            "probs": probs,
            "targets": targets,
        }
        print(
            f"  [TEST {model_name}::{m_name}] "
            f"5-Cls Acc={te_m['cls5_acc']:.4f} F1={te_m['cls5_f1']:.4f} AUC={te_m['cls5_auroc']:.4f} | "
            f"3-Cls Acc={te_m['triage3_acc']:.4f} F1={te_m['triage3_f1']:.4f} AUC={te_m['triage3_auroc']:.4f} | "
            f"Bin Acc={te_m['bin_acc']:.4f} F1={te_m['bin_f1']:.4f} AUC={te_m['bin_auroc']:.4f}"
        )

    del model, optimizer, scheduler, train_loader, val_loader, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "family": family,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "eval_outputs": eval_outputs,
    }


def build_required_comparison_matrix(results_by_model: Dict[str, Dict], cfg: LocalPipelineConfig) -> pd.DataFrame:
    """Builds the exact required comparison matrix across Part 1, Part 2, Part 1+2, and Part 3."""
    rows: List[Dict] = []

    def add_row(comparison_group: str, label: str, metrics_dict: Dict[str, float]) -> None:
        rows.append({
            "Comparison": comparison_group,
            "Model / Mode": label,
            "Bin_Acc": round(metrics_dict["bin_acc"], 4),
            "Bin_MacroF1": round(metrics_dict["bin_f1"], 4),
            "Bin_AUROC": round(metrics_dict["bin_auroc"], 4),
            "Triage3_Acc": round(metrics_dict["triage3_acc"], 4),
            "Triage3_MacroF1": round(metrics_dict["triage3_f1"], 4),
            "Triage3_AUROC": round(metrics_dict["triage3_auroc"], 4),
            "Cls5_Acc": round(metrics_dict["cls5_acc"], 4),
            "Cls5_MacroF1": round(metrics_dict["cls5_f1"], 4),
            "Cls5_AUROC": round(metrics_dict["cls5_auroc"], 4),
        })

    # 1. Part 1 (Video Only) vs Part 3 (Video Only)
    for m in ["resnet50", "vivit", "CNNLSTM"]:
        if m in results_by_model:
            add_row("1. Part 1 (Video Only) vs Part 3 (Video Only)", f"Part 1: {m} (Video Only)", results_by_model[m]["eval_outputs"]["full"])
    if "Multimodal_CNN" in results_by_model:
        add_row("1. Part 1 (Video Only) vs Part 3 (Video Only)", "Part 3: Multimodal CNN (video_only)", results_by_model["Multimodal_CNN"]["eval_outputs"]["video_only"])

    # 2. Part 2 (Emotions Only) vs Part 3 (Emotions Only)
    if "3D_CNN" in results_by_model:
        add_row("2. Part 2 (Emotions Only) vs Part 3 (Emotions Only)", "Part 2: 3D CNN (emotions_only)", results_by_model["3D_CNN"]["eval_outputs"]["emotions_only"])
    if "videoSwin" in results_by_model:
        add_row("2. Part 2 (Emotions Only) vs Part 3 (Emotions Only)", "Part 2: videoSwin (emotions_only)", results_by_model["videoSwin"]["eval_outputs"]["emotions_only"])
    if "Multimodal_CNN" in results_by_model:
        add_row("2. Part 2 (Emotions Only) vs Part 3 (Emotions Only)", "Part 3: Multimodal CNN (emotions_only)", results_by_model["Multimodal_CNN"]["eval_outputs"]["emotions_only"])

    # 3. Part 1 + Part 2 Combined (Video + Emotion) vs Part 3 (Video + Emotions)
    p1_keys = [m for m in ["resnet50", "vivit", "CNNLSTM"] if m in results_by_model]
    p2_keys = [m for m in ["3D_CNN", "videoSwin"] if m in results_by_model]
    if p1_keys and p2_keys:
        ref_key = "Multimodal_CNN" if "Multimodal_CNN" in results_by_model else p2_keys[0]
        targets_ref = results_by_model[ref_key]["eval_outputs"]["full"]["targets"]
        p1_avg_probs = np.mean([results_by_model[m]["eval_outputs"]["full"]["probs"] for m in p1_keys], axis=0)
        p2_emo_avg = np.mean([results_by_model[m]["eval_outputs"]["emotions_only"]["probs"] for m in p2_keys], axis=0)
        p2_full_avg = np.mean([results_by_model[m]["eval_outputs"]["full"]["probs"] for m in p2_keys], axis=0)
        p1_p2_vid_emo = 0.5 * p1_avg_probs + 0.5 * p2_emo_avg
        p1_p2_full = 0.5 * p1_avg_probs + 0.5 * p2_full_avg

        add_row("3. Part 1+2 (Video+Emotion) vs Part 3 (Video+Emotions)", "Part 1 + Part 2 Combined (Video + Emotion)", compute_multitask_metrics(p1_p2_vid_emo, targets_ref))
    if "Multimodal_CNN" in results_by_model:
        add_row("3. Part 1+2 (Video+Emotion) vs Part 3 (Video+Emotions)", "Part 3: Multimodal CNN (video_plus_emotions)", results_by_model["Multimodal_CNN"]["eval_outputs"]["video_plus_emotions"])
    if p1_keys and p2_keys:
        add_row("3. Part 1+2 (Video+Emotion) vs Part 3 (Video+Emotions)", "Part 1 + Part 2 Combined (Full Spatio-Temporal+Sensory)", compute_multitask_metrics(p1_p2_full, targets_ref))
    if "Multimodal_CNN" in results_by_model:
        add_row("3. Part 1+2 (Video+Emotion) vs Part 3 (Video+Emotions)", "Part 3: Multimodal CNN (full: Video+Emotions+Sensory)", results_by_model["Multimodal_CNN"]["eval_outputs"]["full"])

    # Reference rows for standalone Part 2 full models
    if "3D_CNN" in results_by_model:
        add_row("4. Part 2 Standalone Full (Spatio-Temporal+Emotion+Sensory)", "Part 2: 3D CNN (r2plus1d_18 + Emotion + 3x1D-CNN)", results_by_model["3D_CNN"]["eval_outputs"]["full"])
    if "videoSwin" in results_by_model:
        add_row("4. Part 2 Standalone Full (Spatio-Temporal+Emotion+Sensory)", "Part 2: videoSwin (swin3d_t + Emotion + 3x1D-CNN)", results_by_model["videoSwin"]["eval_outputs"]["full"])

    df_matrix = pd.DataFrame(rows)
    out_csv = cfg.results_dir / "required_comparison_matrix.csv"
    df_matrix.to_csv(out_csv, index=False)
    print(f"\nSaved Required Comparison Matrix -> {out_csv}")
    return df_matrix


def load_cached_model_results(
    model_name: str,
    family: str,
    cfg: LocalPipelineConfig,
) -> Optional[Dict]:
    """Loads saved test outputs and history when a model already finished training."""
    best_ckpt = cfg.checkpoints_dir / f"{model_name}_best.pt"
    hist_csv = cfg.logs_dir / f"{model_name}_history.csv"
    modes = ["full"]
    if family == "part2":
        modes = ["full", "emotions_only", "emotion_sensory"]
    elif family == "part3":
        modes = ["full", "video_only", "emotions_only", "video_plus_emotions"]

    if not best_ckpt.exists() or not hist_csv.exists():
        return None
    if not all((cfg.logs_dir / f"{model_name}_{m}_test_outputs.npz").exists() for m in modes):
        return None

    hist_df = pd.read_csv(hist_csv)
    best_idx = int(hist_df["val_loss"].idxmin())
    eval_outputs: Dict[str, Dict] = {}
    for m_name in modes:
        d = np.load(cfg.logs_dir / f"{model_name}_{m_name}_test_outputs.npz")
        probs, targets = d["probs"], d["targets"]
        te_m = compute_multitask_metrics(probs, targets)
        eval_outputs[m_name] = {"test_loss": float("nan"), **te_m, "probs": probs, "targets": targets}
    print(f"[{model_name}] Resumed completed results from {cfg.logs_dir} (best_epoch={int(hist_df.loc[best_idx, 'epoch'])})")
    return {
        "model_name": model_name,
        "family": family,
        "best_epoch": int(hist_df.loc[best_idx, "epoch"]),
        "best_val_loss": float(hist_df.loc[best_idx, "val_loss"]),
        "eval_outputs": eval_outputs,
    }


def run_all_models(
    epochs: int = 25,
    force_preprocess: bool = False,
    force_retrain: bool = False,
    profile: str = "rtx4050",
    cpu_workers: int = 32,
    cfg: Optional[LocalPipelineConfig] = None,
    models: Optional[List[str]] = None,
) -> pd.DataFrame:
    cfg = cfg or LocalPipelineConfig(epochs=epochs, profile=profile)
    set_seed(cfg.seed)
    if cfg.profile == "server_48gb":
        manifest_df = build_full_aligned_abc_cache(cfg, force_rebuild=force_preprocess, cpu_workers=cpu_workers)
    else:
        manifest_df = build_aligned_abc_cache(cfg, force_rebuild=force_preprocess)

    specs = [
        ("resnet50", "part1", lambda: DualStreamResNet50(num_classes=cfg.num_classes, pretrained=True, dropout=cfg.dropout)),
        ("vivit", "part1", lambda: DualStreamViViT(num_classes=cfg.num_classes, num_frames=cfg.num_frames, dropout=cfg.dropout, use_grad_ckpt=cfg.use_grad_ckpt)),
        ("CNNLSTM", "part1", lambda: DualStreamCNNLSTM(num_classes=cfg.num_classes, pretrained=True, dropout=cfg.dropout)),
        ("3D_CNN", "part2", lambda: Part2_3DCNN_EmotionSensory(num_classes=cfg.num_classes, pretrained=True, dropout=cfg.dropout)),
        ("videoSwin", "part2", lambda: Part2_VideoSwin_EmotionSensory(num_classes=cfg.num_classes, pretrained=True, dropout=cfg.dropout)),
        ("Multimodal_CNN", "part3", lambda: MultimodalCNN(num_classes=cfg.num_classes, pretrained=True, dropout=cfg.dropout)),
    ]
    if models:
        allowed = set(models)
        specs = [s for s in specs if s[0] in allowed]

    results_by_model: Dict[str, Dict] = {}
    for name, fam, factory in specs:
        if not force_retrain:
            cached = load_cached_model_results(name, fam, cfg)
            if cached is not None:
                results_by_model[name] = cached
                continue
        model = factory()
        results_by_model[name] = train_one_model(name, model, fam, manifest_df, cfg, epochs=epochs)

    df_matrix = build_required_comparison_matrix(results_by_model, cfg)
    summary_json = {
        k: {
            "best_epoch": v["best_epoch"],
            "best_val_loss": v["best_val_loss"],
            "modes": {
                m: {mk: float(mv) for mk, mv in md.items() if mk not in ("probs", "targets")}
                for m, md in v["eval_outputs"].items()
            },
        }
        for k, v in results_by_model.items()
    }
    with open(cfg.results_dir / "training_summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)
    return df_matrix


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--profile", type=str, default="rtx4050", choices=["rtx4050", "server_48gb"])
    parser.add_argument("--force-preprocess", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--cpu-workers", type=int, default=32)
    args = parser.parse_args()
    df_res = run_all_models(
        epochs=args.epochs,
        force_preprocess=args.force_preprocess,
        force_retrain=args.force_retrain,
        profile=args.profile,
        cpu_workers=args.cpu_workers,
    )
    print(df_res.to_string(index=False))
