"""Preprocessing, aligned emotion/sensory cache builder, and subject-independent DataLoaders."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from scipy import signal
from torch.utils.data import DataLoader, Dataset

from src.config import IMAGENET_MEAN, IMAGENET_STD, LocalPipelineConfig


def canonical_subject(subject_name: str) -> str:
    """Extracts canonical subject key (e.g., '071309_w_21' -> '09_w_21')."""
    s = str(subject_name)
    return s[4:] if len(s) >= 11 and "_" in s else s


class BioSignalProcessor:
    """Filters 512 Hz GSR, ECG, and EMG channels and applies per-channel z-scoring."""

    def __init__(self, fs: int = 512):
        self.fs = fs
        nyq = fs / 2.0
        self.b_gsr, self.a_gsr = signal.butter(4, 5.0 / nyq, btype="low")
        self.b_ecg, self.a_ecg = signal.butter(4, [0.5 / nyq, 45.0 / nyq], btype="bandpass")
        self.b_emg, self.a_emg = signal.butter(4, [20.0 / nyq, 240.0 / nyq], btype="bandpass")
        self.b_notch, self.a_notch = signal.iirnotch(50.0 / nyq, 30.0)

    def _clean_channel(self, arr: np.ndarray, b: np.ndarray, a: np.ndarray, notch: bool, target_len: int) -> np.ndarray:
        arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if len(arr) > 32:
            if notch:
                arr = signal.filtfilt(self.b_notch, self.a_notch, arr)
            arr = signal.filtfilt(b, a, arr)
        if len(arr) != target_len and len(arr) > 1:
            arr = signal.resample(arr, target_len)
        elif len(arr) <= 1:
            arr = np.zeros(target_len, dtype=np.float32)
        std = float(np.std(arr))
        if std > 1e-6:
            arr = (arr - float(np.mean(arr))) / std
        else:
            arr = arr - float(np.mean(arr))
        return arr.astype(np.float32)

    def process_dataframe(self, df_bio: pd.DataFrame, target_len: int = 2816) -> np.ndarray:
        cols = {c.strip(): c for c in df_bio.columns}
        gsr_col = cols.get("gsr") or cols.get("scl")
        ecg_col = cols.get("ecg")
        emg_col = cols.get("emg_trapezius") or cols.get("emg_corrugator") or cols.get("emg")

        gsr = self._clean_channel(df_bio[gsr_col].values if gsr_col else np.zeros(target_len), self.b_gsr, self.a_gsr, False, target_len)
        ecg = self._clean_channel(df_bio[ecg_col].values if ecg_col else np.zeros(target_len), self.b_ecg, self.a_ecg, True, target_len)
        emg = self._clean_channel(df_bio[emg_col].values if emg_col else np.zeros(target_len), self.b_emg, self.a_emg, True, target_len)
        return np.stack([gsr, ecg, emg], axis=0).astype(np.float32)


def extract_uniform_face_crops(
    video_path: str,
    start_frame: int = 0,
    total_clip_frames: int = 138,
    num_frames: int = 8,
    size: int = 224,
) -> np.ndarray:
    """Extracts uniformly sampled center-cropped RGB face frames (T, H, W, 3) uint8."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((num_frames, size, size, 3), dtype=np.uint8)

    total_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or total_clip_frames
    end_frame = min(start_frame + total_clip_frames - 1, max(0, total_video - 1))
    if end_frame <= start_frame:
        end_frame = max(0, total_video - 1)
        start_frame = max(0, end_frame - total_clip_frames + 1)

    indices = np.linspace(start_frame, end_frame, num=num_frames, dtype=int)
    frames: List[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            frames.append(frames[-1].copy() if frames else np.zeros((size, size, 3), dtype=np.uint8))
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        crop = rgb[y0:y0 + side, x0:x0 + side]
        resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(resized)
    cap.release()
    return np.stack(frames, axis=0).astype(np.uint8)


class HSEmotionExtractor:
    """Loads enet_b0_8_va_mtl.pt cleanly under PyTorch 2.6+ / timm 1.0+."""

    def __init__(self, weights_path: Path, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        raw_obj = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        sd = raw_obj.state_dict()
        model = timm.create_model("tf_efficientnet_b0.ns_jft_in1k", pretrained=False, num_classes=10)
        model.classifier = nn.Linear(model.classifier.in_features, sd["classifier.weight"].shape[0])
        model.load_state_dict(sd, strict=True)
        self.model = model.to(self.device).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def extract_clip(self, frames_uint8: np.ndarray) -> np.ndarray:
        """frames_uint8: (T, H, W, 3) -> returns f_emotion (T, 1290) float32."""
        x = torch.from_numpy(frames_uint8).to(self.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        x = (x - self.mean) / self.std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            feat_map = self.model.forward_features(x)
            emb = self.model.forward_head(feat_map, pre_logits=True)
            logits = self.model.classifier(emb)
            out = torch.cat([emb, logits], dim=-1)
        return out.float().cpu().numpy().astype(np.float32)


def verify_subject_independence(df: pd.DataFrame) -> Dict[str, int]:
    """Asserts zero canonical subject leakage across train, val, and test splits."""
    canons = {
        sp: set(df[df["split"] == sp]["subject_name"].astype(str).apply(canonical_subject))
        for sp in ("train", "val", "test")
    }
    assert len(canons["train"] & canons["val"]) == 0, "Leakage between train and val!"
    assert len(canons["train"] & canons["test"]) == 0, "Leakage between train and test!"
    assert len(canons["val"] & canons["test"]) == 0, "Leakage between val and test!"
    return {k: len(v) for k, v in canons.items()}


def build_aligned_abc_cache(cfg: LocalPipelineConfig, force_rebuild: bool = False) -> pd.DataFrame:
    """Reuses valid cached face crops & bio signals, fixes Part C collisions, and extracts aligned f_emotion."""
    if cfg.aligned_manifest_csv.exists() and not force_rebuild:
        df_existing = pd.read_csv(cfg.aligned_manifest_csv)
        if len(df_existing) > 0 and df_existing["cache_path"].apply(lambda p: (cfg.project_root / p).exists()).all():
            counts = verify_subject_independence(df_existing)
            print(f"[Preprocess] Aligned cache already verified: {len(df_existing)} samples | subjects={counts}")
            return df_existing

    with open(cfg.splits_json) as f:
        splits_info = json.load(f)
    train_subs = set(splits_info["train_subjects"])
    val_subs = set(splits_info["val_subjects"])

    def resolve_split(sub: str) -> str:
        c = canonical_subject(sub)
        if c in train_subs:
            return "train"
        if c in val_subs:
            return "val"
        return "test"

    legacy_df = pd.read_csv(cfg.legacy_cache_manifest)
    part_c_df = pd.read_csv(cfg.part_c_manifest_csv)
    inv_df = pd.read_csv(cfg.inventory_csv)

    # Index Part C raw paths by (subject_name, trial_id)
    part_c_lookup: Dict[Tuple[str, str], pd.Series] = {
        (str(r["subject_name"]), str(r["trial_id"])): r for _, r in part_c_df.iterrows()
    }
    ab_lookup: Dict[Tuple[str, str], pd.Series] = {
        (str(r["dataset_part"]), str(r["sample_name"])): r
        for _, r in inv_df[inv_df["dataset_part"].isin(["PartA", "PartB"])].iterrows()
    }

    proc = BioSignalProcessor(fs=cfg.bio_fs)
    emo_extractor = HSEmotionExtractor(cfg.hsemotion_weights, device="cuda")
    part_c_bio_cache: Dict[str, pd.DataFrame] = {}

    aligned_rows: List[Dict] = []
    reused_count = 0
    reextracted_count = 0

    for idx, row in legacy_df.iterrows():
        dpart = str(row["dataset_part"])
        subj = str(row["subject_name"])
        sname = str(row["sample_name"])
        cid = int(row["class_id"])
        split = resolve_split(subj)

        out_name = f"{dpart}_{split}_{subj}_{sname}.npz"
        out_path = cfg.aligned_cache_dir / out_name
        rel_out = os.path.relpath(out_path, cfg.project_root)

        if out_path.exists() and not force_rebuild:
            aligned_rows.append({
                "cache_path": rel_out,
                "split": split,
                "class_id": cid,
                "dataset_part": dpart,
                "subject_name": subj,
                "canonical_subject": canonical_subject(subj),
                "sample_name": sname,
            })
            continue

        # Try reusing existing cached face crop & bio if metadata matches exactly
        frames: Optional[np.ndarray] = None
        bio: Optional[np.ndarray] = None
        legacy_p = cfg.project_root / str(row["cache_path"])
        if legacy_p.exists():
            d = np.load(legacy_p)
            if str(d["subject_name"]) == subj and int(d["label"]) == cid and str(d["dataset_part"]) == dpart:
                frames = d["frames"].astype(np.uint8)
                bio = d["bio"].astype(np.float32)
                reused_count += 1

        # Re-extract cleanly from /run/media/acernitro/Ventoy/DB when missing or colliding (e.g. Part C)
        if frames is None or bio is None:
            if dpart == "PartC":
                raw_r = part_c_lookup[(subj, sname)]
                vid_p = str(raw_r["video_path"])
                bio_p = str(raw_r["bio_path"])
                start_f = int(raw_r["start_frame"])
                frames = extract_uniform_face_crops(vid_p, start_frame=start_f, total_clip_frames=138, num_frames=cfg.num_frames, size=cfg.image_size)
                # Read PartC biosignal slice matching stimulus_onset_us -> +5.52s
                onset_us = int(raw_r["stimulus_onset_us"])
                if bio_p not in part_c_bio_cache:
                    part_c_bio_cache[bio_p] = pd.read_csv(bio_p, sep="\t")
                bio_df = part_c_bio_cache[bio_p]
                t_vals = bio_df["time"].values
                i0 = int(np.searchsorted(t_vals, onset_us, side="left"))
                i1 = int(np.searchsorted(t_vals, onset_us + 5_520_000, side="right"))
                seg_df = bio_df.iloc[i0:i1]
                if len(seg_df) < 64:
                    seg_df = bio_df.iloc[:3000]
                bio = proc.process_dataframe(seg_df, target_len=cfg.bio_length)
            else:
                raw_r = ab_lookup[(dpart, sname)]
                frames = extract_uniform_face_crops(str(raw_r["video_path"]), start_frame=0, total_clip_frames=138, num_frames=cfg.num_frames, size=cfg.image_size)
                bio_df = pd.read_csv(str(raw_r["bio_raw_path"]), sep="\t")
                bio = proc.process_dataframe(bio_df, target_len=cfg.bio_length)
            reextracted_count += 1

        f_emotion = emo_extractor.extract_clip(frames)
        np.savez_compressed(
            out_path,
            frames=frames,
            bio=bio,
            f_emotion=f_emotion,
            label=np.int64(cid),
            split=split,
            dataset_part=dpart,
            subject_name=subj,
            sample_name=sname,
        )
        aligned_rows.append({
            "cache_path": rel_out,
            "split": split,
            "class_id": cid,
            "dataset_part": dpart,
            "subject_name": subj,
            "canonical_subject": canonical_subject(subj),
            "sample_name": sname,
        })

    out_df = pd.DataFrame(aligned_rows)
    counts = verify_subject_independence(out_df)
    out_df.to_csv(cfg.aligned_manifest_csv, index=False)
    print(
        f"[Preprocess] Built aligned cache: {len(out_df)} samples "
        f"(reused={reused_count}, re-extracted={reextracted_count}) | subjects={counts}"
    )
    return out_df


def _center_crop_resize_rgb(bgr: np.ndarray, size: int = 224) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = rgb[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


_WORKER_BIO_PROC: Optional[BioSignalProcessor] = None


def _init_worker(bio_fs: int) -> None:
    global _WORKER_BIO_PROC
    cv2.setNumThreads(1)
    _WORKER_BIO_PROC = BioSignalProcessor(fs=bio_fs)


def _process_ab_clip(task: Dict) -> Dict:
    out_path = Path(task["out_path"])
    if not out_path.exists() or task["force"]:
        num_frames = task["num_frames"]
        size = task["size"]
        cap = cv2.VideoCapture(task["video_path"])
        frames_list: List[np.ndarray] = []
        if cap.isOpened():
            total = max(num_frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 138)
            idxs = np.linspace(0, total - 1, num=num_frames, dtype=int)
            needed = set(idxs.tolist())
            captured: Dict[int, np.ndarray] = {}
            cur = 0
            max_idx = int(idxs[-1])
            while cur <= max_idx:
                if not cap.grab():
                    break
                if cur in needed:
                    ok, bgr = cap.retrieve()
                    if ok and bgr is not None:
                        captured[cur] = _center_crop_resize_rgb(bgr, size=size)
                cur += 1
            cap.release()
            for idx in idxs:
                if int(idx) in captured:
                    frames_list.append(captured[int(idx)])
                elif frames_list:
                    frames_list.append(frames_list[-1].copy())
                else:
                    frames_list.append(np.zeros((size, size, 3), dtype=np.uint8))
        while len(frames_list) < num_frames:
            frames_list.append(frames_list[-1].copy() if frames_list else np.zeros((size, size, 3), dtype=np.uint8))
        frames = np.stack(frames_list[:num_frames], axis=0).astype(np.uint8)

        bio_len = task["bio_length"]
        try:
            bio_df = pd.read_csv(task["bio_raw_path"], sep="\t")
            bio = _WORKER_BIO_PROC.process_dataframe(bio_df, target_len=bio_len)
        except Exception:
            bio = np.zeros((3, bio_len), dtype=np.float32)

        np.savez(
            out_path,
            frames=frames,
            bio=bio,
            label=np.int64(task["class_id"]),
            split=task["split"],
            dataset_part=task["dataset_part"],
            subject_name=task["subject_name"],
            sample_name=task["sample_name"],
        )

    return {
        "cache_path": task["rel_cache_path"],
        "emotion_path": task["rel_emo_path"],
        "split": task["split"],
        "class_id": task["class_id"],
        "dataset_part": task["dataset_part"],
        "subject_name": task["subject_name"],
        "canonical_subject": task["canonical_subject"],
        "sample_name": task["sample_name"],
    }


def _process_partc_subject_group(group_task: Dict) -> List[Dict]:
    trials = sorted(group_task["trials"], key=lambda r: int(r["start_frame"]))
    num_frames = group_task["num_frames"]
    size = group_task["size"]
    bio_len = group_task["bio_length"]
    force = group_task["force"]

    pending = [t for t in trials if force or not Path(t["out_path"]).exists()]
    if pending:
        trial_indices: List[np.ndarray] = []
        needed: set = set()
        for t in pending:
            sf = int(t["start_frame"])
            nf = int(t.get("clip_frames", 138)) or 138
            idxs = np.linspace(sf, sf + nf - 1, num=num_frames, dtype=int)
            trial_indices.append(idxs)
            needed.update(idxs.tolist())

        captured: Dict[int, np.ndarray] = {}
        cap = cv2.VideoCapture(group_task["video_path"])
        if cap.isOpened() and needed:
            max_idx = max(needed)
            cur = 0
            while cur <= max_idx:
                if not cap.grab():
                    break
                if cur in needed:
                    ok, bgr = cap.retrieve()
                    if ok and bgr is not None:
                        captured[cur] = _center_crop_resize_rgb(bgr, size=size)
                cur += 1
            cap.release()

        try:
            bio_df = pd.read_csv(group_task["bio_path"], sep="\t")
            t_vals = bio_df["time"].values
        except Exception:
            bio_df = None
            t_vals = None

        for t, idxs in zip(pending, trial_indices):
            frames_list: List[np.ndarray] = []
            for idx in idxs:
                if int(idx) in captured:
                    frames_list.append(captured[int(idx)])
                elif frames_list:
                    frames_list.append(frames_list[-1].copy())
                else:
                    frames_list.append(np.zeros((size, size, 3), dtype=np.uint8))
            while len(frames_list) < num_frames:
                frames_list.append(frames_list[-1].copy() if frames_list else np.zeros((size, size, 3), dtype=np.uint8))
            frames = np.stack(frames_list[:num_frames], axis=0).astype(np.uint8)

            if bio_df is not None and t_vals is not None:
                onset_us = int(t["stimulus_onset_us"])
                i0 = int(np.searchsorted(t_vals, onset_us, side="left"))
                i1 = int(np.searchsorted(t_vals, onset_us + 5_520_000, side="right"))
                seg_df = bio_df.iloc[i0:i1]
                if len(seg_df) < 64:
                    seg_df = bio_df.iloc[:3000]
                bio = _WORKER_BIO_PROC.process_dataframe(seg_df, target_len=bio_len)
            else:
                bio = np.zeros((3, bio_len), dtype=np.float32)

            np.savez(
                t["out_path"],
                frames=frames,
                bio=bio,
                label=np.int64(t["class_id"]),
                split=t["split"],
                dataset_part="PartC",
                subject_name=t["subject_name"],
                sample_name=t["sample_name"],
            )

    return [
        {
            "cache_path": t["rel_cache_path"],
            "emotion_path": t["rel_emo_path"],
            "split": t["split"],
            "class_id": t["class_id"],
            "dataset_part": "PartC",
            "subject_name": t["subject_name"],
            "canonical_subject": t["canonical_subject"],
            "sample_name": t["sample_name"],
        }
        for t in trials
    ]


class _ClipFramesOnlyDataset(Dataset):
    def __init__(self, rows: List[Dict], project_root: Path):
        self.rows = rows
        self.project_root = project_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[int, torch.Tensor]:
        r = self.rows[idx]
        d = np.load(self.project_root / r["cache_path"])
        return idx, torch.from_numpy(d["frames"])  # (T, H, W, 3) uint8


def build_full_aligned_abc_cache(
    cfg: LocalPipelineConfig,
    force_rebuild: bool = False,
    cpu_workers: int = 32,
) -> pd.DataFrame:
    """Builds full 26,000-clip 16-frame aligned cache across all Parts A+B+C subjects."""
    if cfg.aligned_manifest_csv.exists() and not force_rebuild:
        df_existing = pd.read_csv(cfg.aligned_manifest_csv)
        if len(df_existing) >= 25000:
            counts = verify_subject_independence(df_existing)
            print(f"[Preprocess] Full aligned cache already verified: {len(df_existing)} samples | subjects={counts}")
            return df_existing

    t_start = time.time()
    with open(cfg.splits_json) as f:
        splits_info = json.load(f)
    train_subs = set(splits_info["train_subjects"])
    val_subs = set(splits_info["val_subjects"])

    def resolve_split(sub: str) -> str:
        c = canonical_subject(sub)
        if c in train_subs:
            return "train"
        if c in val_subs:
            return "val"
        return "test"

    inv_df = pd.read_csv(cfg.inventory_csv)
    ab_df = inv_df[inv_df["dataset_part"].isin(["PartA", "PartB"])].copy()
    pc_df = pd.read_csv(cfg.part_c_manifest_csv)

    ab_tasks: List[Dict] = []
    for _, r in ab_df.iterrows():
        dpart = str(r["dataset_part"])
        subj = str(r["subject_name"])
        sname = str(r["sample_name"])
        sp = resolve_split(subj)
        stem = f"{dpart}_{sp}_{subj}_{sname}"
        out_p = cfg.aligned_cache_dir / f"{stem}.npz"
        emo_p = cfg.aligned_emotion_dir / f"{stem}.npy"
        ab_tasks.append({
            "out_path": str(out_p),
            "rel_cache_path": os.path.relpath(out_p, cfg.project_root),
            "rel_emo_path": os.path.relpath(emo_p, cfg.project_root),
            "video_path": str(r["video_path"]).replace("/run/media/acernitro/Ventoy/DB", str(cfg.db_root)),
            "bio_raw_path": str(r["bio_raw_path"]).replace("/run/media/acernitro/Ventoy/DB", str(cfg.db_root)),
            "class_id": int(r["class_id"]),
            "split": sp,
            "dataset_part": dpart,
            "subject_name": subj,
            "canonical_subject": canonical_subject(subj),
            "sample_name": sname,
            "num_frames": cfg.num_frames,
            "size": cfg.image_size,
            "bio_length": cfg.bio_length,
            "force": force_rebuild,
        })

    pc_groups: Dict[str, Dict] = {}
    for _, r in pc_df.iterrows():
        subj = str(r["subject_name"])
        tid = str(r["trial_id"])
        sp = resolve_split(subj)
        stem = f"PartC_{sp}_{subj}_{tid}"
        out_p = cfg.aligned_cache_dir / f"{stem}.npz"
        emo_p = cfg.aligned_emotion_dir / f"{stem}.npy"
        if subj not in pc_groups:
            pc_groups[subj] = {
                "video_path": str(r["video_path"]).replace("/run/media/acernitro/Ventoy/DB", str(cfg.db_root)),
                "bio_path": str(r["bio_path"]).replace("/run/media/acernitro/Ventoy/DB", str(cfg.db_root)),
                "num_frames": cfg.num_frames,
                "size": cfg.image_size,
                "bio_length": cfg.bio_length,
                "force": force_rebuild,
                "trials": [],
            }
        pc_groups[subj]["trials"].append({
            "out_path": str(out_p),
            "rel_cache_path": os.path.relpath(out_p, cfg.project_root),
            "rel_emo_path": os.path.relpath(emo_p, cfg.project_root),
            "class_id": int(r["class_id"]),
            "split": sp,
            "subject_name": subj,
            "canonical_subject": canonical_subject(subj),
            "sample_name": f"{subj}_{tid}",
            "start_frame": int(r["start_frame"]),
            "clip_frames": int(r["num_frames"]),
            "stimulus_onset_us": int(r["stimulus_onset_us"]),
        })

    print(f"[Preprocess] Extracting {len(ab_tasks)} PartA/B + {len(pc_df)} PartC ({len(pc_groups)} subjects) @ {cfg.num_frames} frames using {cpu_workers} CPU workers...")
    all_rows: List[Dict] = []
    with ProcessPoolExecutor(max_workers=cpu_workers, initializer=_init_worker, initargs=(cfg.bio_fs,)) as pool:
        for i, res_list in enumerate(pool.map(_process_partc_subject_group, list(pc_groups.values())), start=1):
            all_rows.extend(res_list)
            if i % 15 == 0 or i == len(pc_groups):
                print(f"  [PartC subjects] {i}/{len(pc_groups)} ({time.time() - t_start:.1f}s)")

        for i, row in enumerate(pool.map(_process_ab_clip, ab_tasks, chunksize=32), start=1):
            all_rows.append(row)
            if i % 2500 == 0 or i == len(ab_tasks):
                print(f"  [PartA+B clips] {i}/{len(ab_tasks)} ({time.time() - t_start:.1f}s)")

    # Step B: Batched GPU HSEmotion extraction for any missing emotion .npy
    missing_rows = [r for r in all_rows if force_rebuild or not (cfg.project_root / r["emotion_path"]).exists()]
    if missing_rows:
        print(f"[Preprocess] Extracting HSEmotion features on GPU for {len(missing_rows)} clips...")
        emo_extractor = HSEmotionExtractor(cfg.hsemotion_weights, device="cuda")
        ds_emo = _ClipFramesOnlyDataset(missing_rows, cfg.project_root)
        dl_emo = DataLoader(ds_emo, batch_size=64, shuffle=False, num_workers=min(12, cpu_workers), pin_memory=True)
        done_emo = 0
        with torch.inference_mode():
            for idxs, frames_u8 in dl_emo:
                b, t, h, w, c = frames_u8.shape
                x = frames_u8.view(b * t, h, w, c).to(emo_extractor.device, dtype=torch.float32, non_blocking=True).permute(0, 3, 1, 2) / 255.0
                x = (x - emo_extractor.mean) / emo_extractor.std
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=emo_extractor.device.type == "cuda"):
                    fmap = emo_extractor.model.forward_features(x)
                    emb = emo_extractor.model.forward_head(fmap, pre_logits=True)
                    logits = emo_extractor.model.classifier(emb)
                    out = torch.cat([emb, logits], dim=-1).view(b, t, -1)
                arr = out.half().cpu().numpy()
                for bi, orig_idx in enumerate(idxs.tolist()):
                    np.save(cfg.project_root / missing_rows[orig_idx]["emotion_path"], arr[bi])
                done_emo += b
                if done_emo % 3200 == 0 or done_emo >= len(missing_rows):
                    print(f"  [HSEmotion GPU] {done_emo}/{len(missing_rows)} ({time.time() - t_start:.1f}s)")

    out_df = pd.DataFrame(all_rows)
    counts = verify_subject_independence(out_df)
    out_df.to_csv(cfg.aligned_manifest_csv, index=False)
    print(f"[Preprocess] Full aligned cache ready: {len(out_df)} samples in {time.time() - t_start:.1f}s | subjects={counts}")
    return out_df


class AlignedBioVidDataset(Dataset):
    """Loads aligned (frames, f_emotion, bio, label) from deduplicated .npz cache.

    Strictly avoids baseline subtraction (frame[t]-frame[0]), Cross-Subject Mixup,
    and heavy color/affine augmentations per real-time constraints.
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        project_root: Path,
        is_training: bool = False,
        num_frames: int = 8,
        return_uint8: bool = False,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.project_root = project_root
        self.is_training = is_training
        self.num_frames = num_frames
        self.return_uint8 = return_uint8
        self.has_emotion_path = "emotion_path" in self.df.columns
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        d = np.load(self.project_root / str(row["cache_path"]))
        frames_u8 = d["frames"]  # (T, H, W, 3) uint8
        emo_arr = (
            np.load(self.project_root / str(row["emotion_path"]))
            if self.has_emotion_path and pd.notna(row["emotion_path"])
            else d["f_emotion"]
        )
        if frames_u8.shape[0] != self.num_frames:
            sel = np.linspace(0, frames_u8.shape[0] - 1, num=self.num_frames, dtype=int)
            frames_u8 = frames_u8[sel]
            emo_arr = emo_arr[sel]

        if self.return_uint8:
            frames_t = torch.from_numpy(np.ascontiguousarray(frames_u8))  # (T, H, W, 3) uint8
        else:
            # Lightweight horizontal flip only (no heavy color/affine warps)
            if self.is_training and torch.rand(1).item() < 0.5:
                frames_u8 = np.ascontiguousarray(frames_u8[:, :, ::-1, :])
            frames_t = torch.from_numpy(frames_u8).to(torch.float32).permute(0, 3, 1, 2) / 255.0
            frames_t = (frames_t - self.mean) / self.std

        f_emotion = torch.from_numpy(emo_arr.astype(np.float32))
        bio = torch.from_numpy(d["bio"].astype(np.float32))
        label = torch.tensor(int(d["label"]), dtype=torch.long)

        return {
            "frames": frames_t,      # (T, H, W, 3) uint8 if return_uint8 else (T, 3, 224, 224) float32
            "f_emotion": f_emotion,  # (T, 1290)
            "bio": bio,              # (3, 2816)
            "label": label,
        }


def build_dataloaders(
    manifest_df: pd.DataFrame,
    cfg: LocalPipelineConfig,
    batch_size: int,
    return_uint8: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Creates subject-independent train, val, and test DataLoaders."""
    verify_subject_independence(manifest_df)
    tr_ds = AlignedBioVidDataset(manifest_df[manifest_df["split"] == "train"], cfg.project_root, is_training=True, num_frames=cfg.num_frames, return_uint8=return_uint8)
    va_ds = AlignedBioVidDataset(manifest_df[manifest_df["split"] == "val"], cfg.project_root, is_training=False, num_frames=cfg.num_frames, return_uint8=return_uint8)
    te_ds = AlignedBioVidDataset(manifest_df[manifest_df["split"] == "test"], cfg.project_root, is_training=False, num_frames=cfg.num_frames, return_uint8=return_uint8)

    nw = cfg.num_workers
    dl_kw = {"num_workers": nw, "pin_memory": True, "persistent_workers": nw > 0}
    if nw > 0:
        dl_kw["prefetch_factor"] = 4
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, **dl_kw)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, **dl_kw)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, **dl_kw)
    return tr_loader, va_loader, te_loader
