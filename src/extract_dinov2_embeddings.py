#!/usr/bin/env python3
"""
v5 Priority #1: Extract STRICTLY FROZEN DINOv2-base peak-window embeddings
(t = 2.0-5.0s minus first-1s baseline) for all 26,000 aligned BioVid clips.

Zero subject leakage: DINOv2-base has NEVER seen BioVid subjects.
Uses 8 frames/clip: start=[0, 2], peak=[6, 8, 10, 12, 13, 15].
Output: BioVid-DL/shared/cache/v5_features/z_dinov2_peak.npy (26000, 1536) float16 (~80 MB)
        [peak_mean - start_mean (768-d), peak_max (768-d)]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class _Frames8Dataset(Dataset):
    def __init__(self, manifest_df: pd.DataFrame, project_root: Path):
        self.paths = [str(project_root / str(p)) for p in manifest_df["cache_path"]]
        self.frame_idx = np.array([0, 2, 6, 8, 10, 12, 13, 15], dtype=np.int64)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        f = np.load(self.paths[idx])["frames"]  # (16, 224, 224, 3) uint8
        sub = np.ascontiguousarray(f[self.frame_idx])  # (8, 224, 224, 3)
        return idx, torch.from_numpy(sub)


def load_dinov2(device: torch.device):
    """Loads DINOv2-base via timm (fast, native bf16) with transformers fallback."""
    try:
        import timm
        m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
        m = m.to(device).eval()
        print("[DINOv2] Loaded timm vit_base_patch14_dinov2.lvd142m (img_size=224)", flush=True)
        return m, "timm"
    except Exception as e:
        print(f"[DINOv2] timm fallback ({e}), trying transformers facebook/dinov2-base...", flush=True)
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
        return m, "hf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=10)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "BioVid-DL/shared/cache"
    out_dir = cache_dir / "v5_features"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "z_dinov2_peak.npy"

    if out_path.exists():
        print(f"[DINOv2] {out_path} already exists; skipping.", flush=True)
        return

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    n = len(manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, backend = load_dinov2(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    z_out = np.zeros((n, 1536), dtype=np.float16)
    ds = _Frames8Dataset(manifest, root)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, prefetch_factor=2)

    t0 = time.time()
    seen = 0
    with torch.no_grad():
        for step, (idxs, f_u8) in enumerate(loader, 1):
            b, t, h, w, c = f_u8.shape
            x = f_u8.to(device, non_blocking=True).permute(0, 1, 4, 2, 3).contiguous().float() / 255.0
            x = x.view(b * t, c, h, w)
            x = (x - mean) / std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if backend == "timm":
                    feat = model(x)
                else:
                    feat = model(pixel_values=x).last_hidden_state[:, 0, :]
            feat = feat.view(b, t, -1).float()  # (B, 8, 768)
            start = feat[:, :2, :].mean(dim=1)
            peak = feat[:, 2:, :]
            pooled = torch.cat([peak.mean(dim=1) - start, peak.amax(dim=1)], dim=-1)  # (B, 1536)
            idx_np = idxs.numpy()
            z_out[idx_np] = pooled.cpu().numpy().astype(np.float16)
            seen += len(idx_np)
            if step % 25 == 0 or seen == n:
                el = time.time() - t0
                rate = seen / max(el, 1e-6)
                eta = (n - seen) / max(rate, 1e-6)
                print(f"[DINOv2] {seen:5d}/{n} ({seen*100/n:5.1f}%) | {rate:5.1f} clips/s | elapsed={el/60:.1f}m ETA={eta/60:.1f}m", flush=True)

    np.save(out_path, z_out)
    print(f"[DINOv2 DONE] Saved {out_path} {z_out.shape} in {(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
