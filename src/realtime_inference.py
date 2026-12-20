"""Lightweight real-time streaming inference wrapper & Part C continuous pain monitoring."""
from collections import deque
import json
import time
from pathlib import Path
from typing import Deque, Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.config import IMAGENET_MEAN, IMAGENET_STD, LocalPipelineConfig, PAIN_CLASSES
from src.models import (
    DualStreamCNNLSTM,
    DualStreamResNet50,
    DualStreamViViT,
    MultimodalCNN,
    Part2_3DCNN_EmotionSensory,
    Part2_VideoSwin_EmotionSensory,
)
from src.preprocess import BioSignalProcessor, HSEmotionExtractor, canonical_subject


class RealTimePainPredictor:
    """Rolling-window streaming pain predictor on RTX 4050 without t=0 baseline buffering."""

    def __init__(
        self,
        model_name: str = "Multimodal_CNN",
        checkpoint_path: Optional[Path] = None,
        mode: str = "full",
        window_frames: int = 8,
        bio_window_len: int = 2816,
        ema_alpha: float = 0.35,
        cfg: Optional[LocalPipelineConfig] = None,
    ):
        self.cfg = cfg or LocalPipelineConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.mode = mode
        self.window_frames = window_frames
        self.bio_window_len = bio_window_len
        self.ema_alpha = ema_alpha

        self.frame_buffer: Deque[np.ndarray] = deque(maxlen=window_frames)
        self.emo_buffer: Deque[np.ndarray] = deque(maxlen=window_frames)
        self.smoothed_probs: Optional[np.ndarray] = None

        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)

        self.model, self.family = self._build_model(model_name)
        ckpt = checkpoint_path or (self.cfg.checkpoints_dir / f"{model_name}_best.pt")
        if ckpt.exists():
            self.model.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))
        self.model.to(self.device).eval()

        self.emo_extractor = (
            HSEmotionExtractor(self.cfg.hsemotion_weights, device=str(self.device))
            if self.family in ("part2", "part3")
            else None
        )
        self.bio_proc = BioSignalProcessor(fs=self.cfg.bio_fs)

    def _build_model(self, name: str):
        if name == "resnet50":
            return DualStreamResNet50(self.cfg.num_classes, pretrained=False), "part1"
        if name == "vivit":
            return DualStreamViViT(self.cfg.num_classes, num_frames=self.window_frames, use_grad_ckpt=False), "part1"
        if name == "CNNLSTM":
            return DualStreamCNNLSTM(self.cfg.num_classes, pretrained=False), "part1"
        if name == "3D_CNN":
            return Part2_3DCNN_EmotionSensory(self.cfg.num_classes, pretrained=False), "part2"
        if name == "videoSwin":
            return Part2_VideoSwin_EmotionSensory(self.cfg.num_classes, pretrained=False), "part2"
        if name == "Multimodal_CNN":
            return MultimodalCNN(self.cfg.num_classes, pretrained=False), "part3"
        raise ValueError(f"Unknown model_name: {name}")

    @staticmethod
    def _center_crop_resize(rgb: np.ndarray, size: int = 224) -> np.ndarray:
        h, w, _ = rgb.shape
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = rgb[y0:y0 + side, x0:x0 + side]
        return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

    def push_frame(self, frame_rgb: np.ndarray, emotion_feat: Optional[np.ndarray] = None) -> None:
        crop = self._center_crop_resize(frame_rgb, self.cfg.image_size)
        self.frame_buffer.append(crop)
        if self.emo_extractor is not None:
            feat = emotion_feat if emotion_feat is not None else self.emo_extractor.extract_clip(crop[None])[0]
            self.emo_buffer.append(feat)

    @torch.inference_mode()
    def predict_window(
        self,
        bio_window: Optional[np.ndarray] = None,
        bio_df: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """Runs live inference over current rolling frame buffer + optional sensory window."""
        if len(self.frame_buffer) == 0:
            raise RuntimeError("Frame buffer is empty; call push_frame() first.")
        frames_list = list(self.frame_buffer)
        while len(frames_list) < self.window_frames:
            frames_list.insert(0, frames_list[0])
        frames_u8 = np.stack(frames_list, axis=0)

        t0 = time.perf_counter()
        x = torch.from_numpy(frames_u8).to(self.device, dtype=torch.float32).permute(0, 3, 1, 2).unsqueeze(0) / 255.0
        x = (x - self.mean) / self.std

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            if self.family == "part1":
                logits = self.model(x)
            else:
                emo_list = list(self.emo_buffer)
                while len(emo_list) < self.window_frames:
                    emo_list.insert(0, emo_list[0])
                f_emo = torch.from_numpy(np.stack(emo_list, axis=0)).unsqueeze(0).to(self.device, dtype=torch.float32)
                if bio_window is None and bio_df is not None:
                    bio_window = self.bio_proc.process_dataframe(bio_df, target_len=self.bio_window_len)
                if bio_window is None:
                    bio_window = np.zeros((3, self.bio_window_len), dtype=np.float32)
                bio_t = torch.from_numpy(bio_window).unsqueeze(0).to(self.device, dtype=torch.float32)
                logits = self.model(x, f_emo, bio_t, mode=self.mode)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()

        if self.smoothed_probs is None:
            self.smoothed_probs = raw_probs
        else:
            self.smoothed_probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * self.smoothed_probs

        pred_idx = int(np.argmax(self.smoothed_probs))
        expected_pain = float(np.sum(self.smoothed_probs * np.arange(5, dtype=np.float32)))
        return {
            "pred_class": PAIN_CLASSES[pred_idx],
            "pred_id": pred_idx,
            "expected_pain_level": round(expected_pain, 4),
            "probs": raw_probs.tolist(),
            "smoothed_probs": self.smoothed_probs.tolist(),
            "latency_ms": round(latency_ms, 2),
        }


class BaselineBioNormalizer:
    """Streaming subject-baseline normalizer for 512 Hz GSR, ECG, and EMG (avoids per-window z-score collapse)."""

    def __init__(self, ema_alpha: float = 0.02, clip_sigma: float = 6.0):
        self.ema_alpha = ema_alpha
        self.clip_sigma = clip_sigma
        self.mu: Optional[np.ndarray] = None
        self.var: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.mu = None
        self.var = None

    def fit_initial(self, bio_df: pd.DataFrame, target_fs: int = 512) -> None:
        cols = {c.strip(): c for c in bio_df.columns}
        g = cols.get("gsr") or cols.get("scl")
        e = cols.get("ecg")
        m = cols.get("emg_trapezius") or cols.get("emg_corrugator") or cols.get("emg")
        arrs = []
        for col in (g, e, m):
            if col and col in bio_df.columns:
                vals = bio_df[col].to_numpy(dtype=np.float64)
                arrs.append(np.nan_to_num(vals, nan=0.0))
            else:
                arrs.append(np.zeros(max(1, target_fs), dtype=np.float64))
        self.mu = np.array([a.mean() for a in arrs], dtype=np.float64)
        self.var = np.array([max(a.var(), 1e-6) for a in arrs], dtype=np.float64)

    def transform_dataframe(self, seg_df: pd.DataFrame, target_len: int = 2816, update_baseline: bool = True) -> np.ndarray:
        cols = {c.strip(): c for c in seg_df.columns}
        g = cols.get("gsr") or cols.get("scl")
        e = cols.get("ecg")
        m = cols.get("emg_trapezius") or cols.get("emg_corrugator") or cols.get("emg")
        out = np.zeros((3, target_len), dtype=np.float32)
        if self.mu is None or self.var is None:
            self.fit_initial(seg_df)
        for ci, col in enumerate((g, e, m)):
            if not col or col not in seg_df.columns or len(seg_df) < 4:
                continue
            vals = np.nan_to_num(seg_df[col].to_numpy(dtype=np.float64), nan=float(self.mu[ci]))
            # Update slow baseline only if signal stays within 2 sigma (avoid absorbing acute PA4 spikes)
            seg_mean = float(vals.mean())
            seg_var = float(vals.var())
            std_cur = float(np.sqrt(max(self.var[ci], 1e-6)))
            if update_baseline and abs(seg_mean - self.mu[ci]) < 2.0 * std_cur:
                self.mu[ci] = (1.0 - self.ema_alpha) * self.mu[ci] + self.ema_alpha * seg_mean
                self.var[ci] = (1.0 - self.ema_alpha) * self.var[ci] + self.ema_alpha * max(seg_var, 1e-6)
            normed = (vals - self.mu[ci]) / max(float(np.sqrt(self.var[ci])), 1e-4)
            normed = np.clip(normed, -self.clip_sigma, self.clip_sigma)
            if len(normed) != target_len:
                xs = np.linspace(0.0, 1.0, len(normed))
                xt = np.linspace(0.0, 1.0, target_len)
                normed = np.interp(xt, xs, normed)
            out[ci] = normed.astype(np.float32)
        return out


def run_part_c_continuous_monitoring(
    cfg: Optional[LocalPipelineConfig] = None,
    model_name: str = "Multimodal_CNN",
    step_sec: float = 5.0,
    window_sec: float = 5.52,
    max_subjects: Optional[int] = 2,
    use_baseline_norm: bool = False,
    baseline_init_sec: float = 45.0,
    temperature: float = 1.0,
    out_suffix: str = "",
    checkpoint_path: Optional[Path] = None,
    fast_sequential: bool = True,
) -> pd.DataFrame:
    """Runs sliding-window inference across ~25-minute held-out Part C test sessions and plots smoothed timelines."""
    cfg = cfg or LocalPipelineConfig()
    with open(cfg.splits_json) as f:
        splits = json.load(f)
    test_canons = set(splits["test_subjects"])

    pc_video_dir = cfg.db_root / "PartC/video"
    pc_bio_dir = cfg.db_root / "PartC/biosignals_raw"
    pc_label_dir = cfg.db_root / "PartC/label"

    test_videos = sorted([p for p in pc_video_dir.glob("*.mp4") if canonical_subject(p.stem) in test_canons])
    if max_subjects is not None and max_subjects > 0:
        test_videos = test_videos[:max_subjects]
    if not test_videos:
        raise FileNotFoundError("No Part C test subject videos found in DB/PartC/video.")

    predictor = RealTimePainPredictor(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        mode="full",
        window_frames=cfg.num_frames,
        bio_window_len=cfg.bio_length,
        cfg=cfg,
    )
    bio_proc = BioSignalProcessor(fs=cfg.bio_fs)
    base_norm = BaselineBioNormalizer(ema_alpha=0.02, clip_sigma=6.0)
    all_rows: List[Dict] = []

    for vid_path in test_videos:
        subj = vid_path.stem
        bio_df = pd.read_csv(pc_bio_dir / f"{subj}.csv", sep="\t")
        lbl_df = pd.read_csv(pc_label_dir / f"{subj}.csv", sep="\t")

        cap = cv2.VideoCapture(str(vid_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps

        predictor.frame_buffer.clear()
        predictor.emo_buffer.clear()
        predictor.smoothed_probs = None

        bio_times = bio_df["time"].values
        lbl_times = lbl_df["time"].values
        lbl_vals = lbl_df["label"].values

        if use_baseline_norm:
            init_end_us = int(baseline_init_sec * 1_000_000)
            i_init = int(np.searchsorted(bio_times, init_end_us, side="right"))
            base_norm.reset()
            base_norm.fit_initial(bio_df.iloc[:max(512, i_init)], target_fs=cfg.bio_fs)

        # Build sequential frame cache when fast_sequential=True (avoids 50k+ MP4 random seeks)
        frame_times: List[float] = []
        t_cur = window_sec
        while t_cur <= duration_sec:
            frame_times.append(t_cur)
            t_cur += step_sec

        cur_frame_idx = 0
        decoded_cache: Dict[int, np.ndarray] = {}
        needed_all = sorted({
            int(fi)
            for tc in frame_times
            for fi in np.linspace(max(0, int((tc - window_sec) * fps)), min(total_frames - 1, int(tc * fps)), num=cfg.num_frames, dtype=int)
        })
        if fast_sequential and needed_all:
            need_ptr = 0
            n_need = len(needed_all)
            while cur_frame_idx <= needed_all[-1] and need_ptr < n_need:
                target_fi = needed_all[need_ptr]
                if cur_frame_idx < target_fi:
                    ok = cap.grab()
                    if not ok:
                        break
                    cur_frame_idx += 1
                    continue
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    decoded_cache[target_fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cur_frame_idx += 1
                need_ptr += 1

        subj_rows: List[Dict] = []
        for t_cursor in frame_times:
            end_f = min(total_frames - 1, int(t_cursor * fps))
            start_f = max(0, int((t_cursor - window_sec) * fps))
            sample_idxs = np.linspace(start_f, end_f, num=cfg.num_frames, dtype=int)

            predictor.frame_buffer.clear()
            predictor.emo_buffer.clear()
            for fi in sample_idxs:
                fi_i = int(fi)
                if fi_i in decoded_cache:
                    predictor.push_frame(decoded_cache[fi_i])
                elif not fast_sequential:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi_i)
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        predictor.push_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

            end_us = int(t_cursor * 1_000_000)
            start_us = int((t_cursor - window_sec) * 1_000_000)
            i0 = int(np.searchsorted(bio_times, start_us, side="left"))
            i1 = int(np.searchsorted(bio_times, end_us, side="right"))
            seg_bio = bio_df.iloc[i0:i1]
            if len(seg_bio) > 32:
                if use_baseline_norm:
                    bio_win = base_norm.transform_dataframe(seg_bio, target_len=cfg.bio_length, update_baseline=True)
                else:
                    bio_win = bio_proc.process_dataframe(seg_bio, target_len=cfg.bio_length)
            else:
                bio_win = np.zeros((3, cfg.bio_length), dtype=np.float32)

            out = predictor.predict_window(bio_window=bio_win)
            if temperature != 1.0:
                lp = np.log(np.clip(np.array(out["probs"], dtype=np.float64), 1e-8, 1.0)) / max(1e-4, temperature)
                lp -= lp.max()
                sp = np.exp(lp)
                sp /= sp.sum()
                out["smoothed_probs"] = sp.tolist()
                out["pred_id"] = int(sp.argmax())
                out["expected_pain_level"] = round(float((sp * np.arange(5)).sum()), 4)

            li = min(len(lbl_vals) - 1, int(np.searchsorted(lbl_times, end_us, side="right")) - 1)
            gt_label = int(lbl_vals[max(0, li)])
            row = {
                "subject": subj,
                "time_sec": round(t_cursor, 2),
                "time_min": round(t_cursor / 60.0, 3),
                "gt_pain_level": gt_label,
                "pred_pain_level": out["pred_id"],
                "expected_pain_level": out["expected_pain_level"],
                "pain_prob": round(float(1.0 - out["smoothed_probs"][0]), 4),
                "severe_pain_prob": round(float(out["smoothed_probs"][3] + out["smoothed_probs"][4]), 4),
                "latency_ms": out["latency_ms"],
            }
            subj_rows.append(row)
            all_rows.append(row)
        cap.release()
        decoded_cache.clear()

        df_s = pd.DataFrame(subj_rows)
        fig, ax = plt.subplots(figsize=(14, 4.5), dpi=200)
        ax.plot(df_s["time_min"], df_s["gt_pain_level"], color="#2b5c8f", alpha=0.65, lw=1.5, label="Ground Truth Pain Level (0=BL1 .. 4=PA4)")
        ax.plot(df_s["time_min"], df_s["expected_pain_level"].rolling(5, min_periods=1).mean(), color="#d95f02", lw=2.0, label=f"{model_name}{out_suffix} Smoothed Expected Pain")
        ax.set_xlabel("Session Time (minutes)")
        ax.set_ylabel("Pain Intensity Level (0–4)")
        ax.set_ylim(-0.2, 4.3)
        ax.set_title(f"Part C Continuous Pain Monitoring (~25 min) — Unseen Test Subject {subj}", fontweight="bold")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = cfg.plots_dir / f"part_c_timeline_{model_name}{out_suffix}_{subj}.png"
        fig.savefig(plot_path)
        plt.close(fig)
        print(f"[Part C | {model_name}{out_suffix}] {subj}: {len(df_s)} windows | mean latency={df_s['latency_ms'].mean():.2f} ms | plot -> {plot_path}")

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(cfg.results_dir / f"part_c_continuous_timeline_{model_name}{out_suffix}.csv", index=False)
    if model_name == "Multimodal_CNN" and not out_suffix:
        df_all.to_csv(cfg.results_dir / "part_c_continuous_timeline.csv", index=False)
    return df_all
