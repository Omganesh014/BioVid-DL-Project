#!/usr/bin/env python3
"""
Extracts STRICTLY FROZEN, Kinetics-400 pretrained video embeddings (r2plus1d_18 512-d,
swin3d_t 768-d) + caches full HSEmotion sequences (16 x 1290 float16) ONCE for all
26,000 aligned BioVid clips.

Zero subject leakage: Kinetics-400 weights have NEVER seen BioVid subjects.
Outputs under BioVid-DL/shared/cache/loso77_video_emb/:
  - z_3dcnn.npy       (26000, 512)      float16  (~26 MB)
  - z_videoswin.npy   (26000, 768)      float16  (~40 MB)
  - emo_seq.npy       (26000, 16, 1290) float16  (~1.07 GB)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models.video as video_models
from torch.utils.data import DataLoader, Dataset
from torchvision.models.video import R2Plus1D_18_Weights, Swin3D_T_Weights

from src.models.part2_models import to_kinetics_video_tensor
from src.train_eval import _prepare_frames


class _VideoOnlyDataset(Dataset):
    def __init__(self, manifest_df: pd.DataFrame, project_root: Path):
        self.paths = [str(project_root / str(p)) for p in manifest_df["cache_path"]]
        self.emo_paths = [str(project_root / str(p)) for p in manifest_df["emotion_path"]]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        frames_u8 = np.load(self.paths[idx])["frames"]
        emo = np.load(self.emo_paths[idx]).astype(np.float16)
        return idx, torch.from_numpy(np.ascontiguousarray(frames_u8)), torch.from_numpy(np.ascontiguousarray(emo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=10)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "BioVid-DL/shared/cache"
    out_dir = cache_dir / "loso77_video_emb"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    n = len(manifest)
    z3d_path = out_dir / "z_3dcnn.npy"
    zsw_path = out_dir / "z_videoswin.npy"
    emo_path = out_dir / "emo_seq.npy"

    if z3d_path.exists() and zsw_path.exists() and emo_path.exists():
        print(f"[Extract] All 3 files already exist in {out_dir}; skipping extraction.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Extract] Extracting frozen Kinetics-400 embeddings for {n} clips on {device}...", flush=True)

    m3d = video_models.r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    m3d.fc = nn.Identity()
    m3d = m3d.to(device).eval()

    msw = video_models.swin3d_t(weights=Swin3D_T_Weights.KINETICS400_V1)
    msw.head = nn.Identity()
    msw = msw.to(device).eval()

    z3d = np.zeros((n, 512), dtype=np.float16)
    zsw = np.zeros((n, 768), dtype=np.float16)
    # Detect exact emotion shape from first item
    sample_emo = np.load(root / str(manifest.iloc[0]["emotion_path"]))
    t_emo, d_emo = sample_emo.shape
    emo_all = np.zeros((n, t_emo, d_emo), dtype=np.float16)
    print(f"[Extract] Emotion tensor shape: ({n}, {t_emo}, {d_emo}) float16", flush=True)

    ds = _VideoOnlyDataset(manifest, root)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, prefetch_factor=2,
    )

    t0 = time.time()
    seen = 0
    with torch.no_grad():
        for step, (idxs, frames_u8, emo_b) in enumerate(loader, 1):
            frames = _prepare_frames(frames_u8, device, is_training=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                f3d = m3d(to_kinetics_video_tensor(frames, target_hw=112))
                fsw = msw(to_kinetics_video_tensor(frames, target_hw=224))
            idx_np = idxs.numpy()
            z3d[idx_np] = f3d.float().cpu().numpy().astype(np.float16)
            zsw[idx_np] = fsw.float().cpu().numpy().astype(np.float16)
            emo_all[idx_np] = emo_b.numpy()
            seen += len(idx_np)
            if step % 25 == 0 or seen == n:
                elapsed = time.time() - t0
                rate = seen / max(elapsed, 1e-6)
                eta = (n - seen) / max(rate, 1e-6)
                print(
                    f"[Extract] {seen:5d}/{n} ({seen*100/n:5.1f}%) | "
                    f"{rate:5.1f} clips/s | elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m",
                    flush=True,
                )

    np.save(z3d_path, z3d)
    np.save(zsw_path, zsw)
    np.save(emo_path, emo_all)
    print(f"[Extract DONE] Saved z_3dcnn, z_videoswin, emo_seq in {(time.time()-t0)/60:.2f}m -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
