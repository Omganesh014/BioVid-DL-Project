"""Dumps raw val and test logits/probs/targets/subjects for all saved checkpoints (full & reg)."""
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import LocalPipelineConfig
from src.models import (
    DualStreamCNNLSTM,
    DualStreamResNet50,
    DualStreamViViT,
    MultimodalCNN,
    Part2_3DCNN_EmotionSensory,
    Part2_VideoSwin_EmotionSensory,
)
from src.preprocess import AlignedBioVidDataset
from src.train_eval import _forward_model


def build_eval_loader(df_split: pd.DataFrame, cfg: LocalPipelineConfig, batch_size: int = 32) -> DataLoader:
    ds = AlignedBioVidDataset(
        df_split.reset_index(drop=True),
        cfg.project_root,
        is_training=False,
        num_frames=cfg.num_frames,
        return_uint8=True,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(12, cfg.num_workers),
        pin_memory=True,
        persistent_workers=False,
    )


@torch.inference_mode()
def dump_split(model: torch.nn.Module, loader: DataLoader, family: str, device: torch.device, mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits_list: List[np.ndarray] = []
    probs_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    for batch in loader:
        targets = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = _forward_model(model, batch, family, device, mode=mode, return_all_heads=False, is_training=False)
        lf = logits.float()
        logits_list.append(lf.cpu().numpy())
        probs_list.append(F.softmax(lf, dim=-1).cpu().numpy())
        targets_list.append(targets.cpu().numpy())
    return (
        np.concatenate(logits_list, axis=0),
        np.concatenate(probs_list, axis=0),
        np.concatenate(targets_list, axis=0),
    )


def build_model(model_name: str, cfg: LocalPipelineConfig, dropout: float) -> Tuple[torch.nn.Module, str, List[str]]:
    if model_name == "resnet50":
        return DualStreamResNet50(num_classes=cfg.num_classes, pretrained=False, dropout=dropout), "part1", ["full"]
    if model_name == "vivit":
        return DualStreamViViT(num_classes=cfg.num_classes, num_frames=cfg.num_frames, dropout=dropout, use_grad_ckpt=False), "part1", ["full"]
    if model_name == "CNNLSTM":
        return DualStreamCNNLSTM(num_classes=cfg.num_classes, pretrained=False, dropout=dropout), "part1", ["full"]
    if model_name == "3D_CNN":
        return Part2_3DCNN_EmotionSensory(num_classes=cfg.num_classes, pretrained=False, dropout=dropout), "part2", ["full", "emotions_only", "emotion_sensory"]
    if model_name == "videoSwin":
        return Part2_VideoSwin_EmotionSensory(num_classes=cfg.num_classes, pretrained=False, dropout=dropout), "part2", ["full", "emotions_only", "emotion_sensory"]
    if model_name == "Multimodal_CNN":
        return MultimodalCNN(num_classes=cfg.num_classes, pretrained=False, dropout=dropout), "part3", ["full", "video_only", "emotions_only", "video_plus_emotions"]
    raise ValueError(f"Unknown model: {model_name}")


def main() -> None:
    t0 = time.time()
    cfg = LocalPipelineConfig(profile="server_48gb")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = cfg.project_root / "outputs/calibration_dump"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(cfg.aligned_manifest_csv)
    val_df = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    val_subjects = val_df["canonical_subject"].astype(str).to_numpy()
    test_subjects = test_df["canonical_subject"].astype(str).to_numpy()

    val_loader = build_eval_loader(val_df, cfg, batch_size=32)
    test_loader = build_eval_loader(test_df, cfg, batch_size=32)

    runs = [
        ("full", cfg.project_root / "outputs/server_rtx6000_full/checkpoints", 0.3, ["resnet50", "vivit", "CNNLSTM", "3D_CNN", "videoSwin", "Multimodal_CNN"]),
        ("reg", cfg.project_root / "outputs/server_rtx6000_reg/checkpoints", 0.5, ["CNNLSTM", "3D_CNN", "videoSwin", "Multimodal_CNN"]),
    ]

    for run_tag, ckpt_dir, drop, model_names in runs:
        for name in model_names:
            ckpt_path = ckpt_dir / f"{name}_best.pt"
            if not ckpt_path.exists():
                print(f"[SKIP] Missing {ckpt_path}")
                continue
            tm = time.time()
            model, family, modes = build_model(name, cfg, dropout=drop)
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state)
            model = model.to(device)
            for mode in modes:
                v_log, v_prob, v_tgt = dump_split(model, val_loader, family, device, mode)
                t_log, t_prob, t_tgt = dump_split(model, test_loader, family, device, mode)
                np.savez_compressed(
                    out_dir / f"{run_tag}_{name}_{mode}_val_logits.npz",
                    logits=v_log, probs=v_prob, targets=v_tgt, subjects=val_subjects,
                )
                np.savez_compressed(
                    out_dir / f"{run_tag}_{name}_{mode}_test_logits.npz",
                    logits=t_log, probs=t_prob, targets=t_tgt, subjects=test_subjects,
                )
            print(f"[{run_tag}:{name}] dumped modes={modes} in {time.time() - tm:.1f}s", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"ALL DUMPS COMPLETE in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
