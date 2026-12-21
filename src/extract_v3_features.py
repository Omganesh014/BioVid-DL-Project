"""Extracts v3 leak-free features for all 26,000 BioVid clips:
1) Within-subject baseline-normalized 512 Hz GSR/ECG/EMG waveforms + 36-d tonic/phasic/HRV/EMG stats.
2) Real MediaPipe Pain Action Units (AU4, AU6, AU7, AU9, AU10, AU43 = 12 blendshapes) + subject-normalized dynamics.
"""
from concurrent.futures import ProcessPoolExecutor
import os
import pathlib
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

PAIN_AU_KEYS = [
    "browDownLeft", "browDownRight",          # AU4  (Brow Lowerer)
    "cheekSquintLeft", "cheekSquintRight",    # AU6  (Cheek Raiser)
    "eyeSquintLeft", "eyeSquintRight",        # AU7  (Lid Tightener)
    "noseSneerLeft", "noseSneerRight",        # AU9  (Nose Wrinkler)
    "mouthUpperUpLeft", "mouthUpperUpRight",  # AU10 (Upper Lip Raiser)
    "eyeBlinkLeft", "eyeBlinkRight",          # AU43 (Eye Closure)
]

_BIO_FILT = None
_MP_LM = None


def _init_bio_worker(fs: int = 512):
    global _BIO_FILT
    nyq = fs / 2.0
    _BIO_FILT = {
        "gsr": butter(2, 2.0 / nyq, btype="low"),
        "ecg": butter(3, [0.5 / nyq, 40.0 / nyq], btype="band"),
        "emg": butter(3, [20.0 / nyq, 200.0 / nyq], btype="band"),
    }


def _filter_raw_no_zscore(arr: np.ndarray, ch: str, target_len: int = 2816) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) >= 32:
        b, a = _BIO_FILT[ch]
        try:
            arr = filtfilt(b, a, arr)
        except Exception:
            pass
    if len(arr) != target_len:
        if len(arr) < 2:
            arr = np.zeros(target_len, dtype=np.float64)
        else:
            xs = np.linspace(0.0, 1.0, len(arr))
            xt = np.linspace(0.0, 1.0, target_len)
            arr = np.interp(xt, xs, arr)
    return arr.astype(np.float32)


def _bio_stats_12(x: np.ndarray) -> np.ndarray:
    eps = 1e-6
    t_lin = np.linspace(-1.0, 1.0, len(x), dtype=np.float64)
    xf = x.astype(np.float64)
    mean = xf.mean()
    xc = xf - mean
    std = xf.std()
    med = np.median(xf)
    iqr = np.percentile(xf, 75) - np.percentile(xf, 25)
    mn = xf.min()
    mx = xf.max()
    rng = mx - mn
    slope = (xc * t_lin).sum() / ((t_lin ** 2).sum() + eps)
    dx = np.diff(xf)
    abs_dx_mean = np.abs(dx).mean()
    rmssd = np.sqrt((dx ** 2).mean() + eps)
    p95 = np.percentile(np.abs(xf), 95)
    pos_frac = (dx > 0).mean()
    return np.array([mean, std, med, iqr, mn, mx, rng, slope, abs_dx_mean, rmssd, p95, pos_frac], dtype=np.float32)


def _read_bio_segment(args: Tuple[int, str, int, int, int]) -> Tuple[int, np.ndarray, np.ndarray]:
    idx, path, onset_us, target_len, is_partc = args
    wave = np.zeros((3, target_len), dtype=np.float32)
    try:
        df = pd.read_csv(path, sep="\t")
        if is_partc and "time" in df.columns:
            t_vals = df["time"].values
            i0 = int(np.searchsorted(t_vals, onset_us, side="left"))
            i1 = int(np.searchsorted(t_vals, onset_us + 5_520_000, side="right"))
            seg = df.iloc[i0:i1]
            if len(seg) < 64:
                seg = df.iloc[:3000]
            df = seg
        cols = {c.strip(): c for c in df.columns}
        gsr_c = cols.get("gsr") or cols.get("scl")
        ecg_c = cols.get("ecg")
        emg_c = cols.get("emg_trapezius") or cols.get("emg_corrugator") or cols.get("emg")
        if gsr_c:
            wave[0] = _filter_raw_no_zscore(df[gsr_c].to_numpy(), "gsr", target_len)
        if ecg_c:
            wave[1] = _filter_raw_no_zscore(df[ecg_c].to_numpy(), "ecg", target_len)
        if emg_c:
            wave[2] = _filter_raw_no_zscore(df[emg_c].to_numpy(), "emg", target_len)
    except Exception:
        pass
    feats = np.concatenate([_bio_stats_12(wave[0]), _bio_stats_12(wave[1]), _bio_stats_12(wave[2])], axis=0)
    return idx, wave, feats


def _init_mp_worker(model_path: str):
    global _MP_LM
    from mediapipe.tasks import python as mp_py
    from mediapipe.tasks.python import vision
    base_opts = mp_py.BaseOptions(model_asset_path=model_path)
    opts = vision.FaceLandmarkerOptions(
        base_options=base_opts,
        output_face_blendshapes=True,
        num_faces=1,
        min_face_detection_confidence=0.25,
    )
    _MP_LM = vision.FaceLandmarker.create_from_options(opts)


def _extract_aus_one(args: Tuple[int, str, int]) -> Tuple[int, np.ndarray, int]:
    import mediapipe as mp
    idx, npz_path, n_sample = args
    aus_16 = np.zeros((16, 12), dtype=np.float32)
    detected = 0
    try:
        frames = np.load(npz_path)["frames"]  # (16, 224, 224, 3) uint8
        sel = np.linspace(0, frames.shape[0] - 1, num=n_sample, dtype=int)
        raw = np.zeros((n_sample, 12), dtype=np.float32)
        last_valid = None
        for si, fi in enumerate(sel):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frames[fi]))
            res = _MP_LM.detect(img)
            if res.face_blendshapes:
                bs = {b.category_name: float(b.score) for b in res.face_blendshapes[0]}
                vec = np.array([bs.get(k, 0.0) for k in PAIN_AU_KEYS], dtype=np.float32)
                raw[si] = vec
                last_valid = vec
                detected += 1
            elif last_valid is not None:
                raw[si] = last_valid
        # Linearly interpolate n_sample -> 16 frames
        xs = np.linspace(0.0, 1.0, n_sample)
        xt = np.linspace(0.0, 1.0, 16)
        for j in range(12):
            aus_16[:, j] = np.interp(xt, xs, raw[:, j])
    except Exception:
        pass
    return idx, aus_16, detected


def robust_subject_normalize(arr: np.ndarray, subjects: np.ndarray, min_scale: float = 1e-4, clip: float = 6.0) -> np.ndarray:
    """Unsupervised per-subject robust z-scoring (median/IQR) — ZERO label leakage."""
    out = np.zeros_like(arr, dtype=np.float32)
    for s in np.unique(subjects):
        mask = (subjects == s)
        sub = arr[mask].astype(np.float64)
        axes = tuple(range(sub.ndim - 1)) if sub.ndim > 2 else (0,)
        med = np.median(sub, axis=axes, keepdims=True)
        q75 = np.percentile(sub, 75, axis=axes, keepdims=True)
        q25 = np.percentile(sub, 25, axis=axes, keepdims=True)
        iqr = np.maximum(q75 - q25, min_scale)
        scale = iqr / 1.349  # consistent with std for Gaussian
        out[mask] = np.clip((sub - med) / np.maximum(scale, min_scale), -clip, clip).astype(np.float32)
    return out


def main() -> None:
    t0 = time.time()
    root = pathlib.Path.home() / "BIOVID-OM"
    db_root = root / "DB"
    cache_dir = root / "BioVid-DL/shared/cache"
    out_dir = cache_dir / "v3_features"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    n = len(manifest)
    subjects = manifest["canonical_subject"].astype(str).to_numpy()
    print(f"[v3 Extract] Manifest rows: {n} | Unique subjects: {len(np.unique(subjects))}", flush=True)

    # ---- PART A: Within-subject baseline biosignals ----
    waves_out = out_dir / "subj_bio_waves.npy"
    feats_out = out_dir / "subj_bio_feats.npy"
    if not (waves_out.exists() and feats_out.exists()):
        inv = pd.read_csv(root / "BioVid-DL/shared/dataset_inventory/dataset_inventory.csv")
        ab_lookup: Dict[Tuple[str, str], str] = {}
        for _, r in inv[inv["dataset_part"].isin(["PartA", "PartB"])].iterrows():
            bp = str(r["bio_raw_path"]).replace("/run/media/acernitro/Ventoy/DB", str(db_root))
            ab_lookup[(str(r["dataset_part"]), str(r["sample_name"]))] = bp

        pc = pd.read_csv(root / "BioVid-DL/Part_1_Pain_Recognition/preprocessing/part_c_segmented_manifest.csv")
        pc_lookup: Dict[str, Tuple[str, int]] = {}
        for _, r in pc.iterrows():
            bp = str(r["bio_path"]).replace("/run/media/acernitro/Ventoy/DB", str(db_root))
            key = f"{r['subject_name']}_{r['trial_id']}"
            pc_lookup[key] = (bp, int(r["stimulus_onset_us"]))

        tasks = []
        matched = 0
        for i, r in manifest.iterrows():
            dp = str(r["dataset_part"])
            sn = str(r["sample_name"])
            if dp == "PartC":
                bp, onset = pc_lookup.get(sn, ("", 0))
                if bp:
                    matched += 1
                tasks.append((i, bp, onset, 2816, 1))
            else:
                bp = ab_lookup.get((dp, sn), "")
                if bp:
                    matched += 1
                tasks.append((i, bp, 0, 2816, 0))
        print(f"[Bio] Matched {matched}/{n} raw biosignal paths. Extracting across 24 workers...", flush=True)

        raw_waves = np.zeros((n, 3, 2816), dtype=np.float32)
        raw_feats = np.zeros((n, 36), dtype=np.float32)
        with ProcessPoolExecutor(max_workers=24, initializer=_init_bio_worker, initargs=(512,)) as pool:
            for k, (idx, wv, ft) in enumerate(pool.map(_read_bio_segment, tasks, chunksize=64), start=1):
                raw_waves[idx] = wv
                raw_feats[idx] = ft
                if k % 5000 == 0 or k == n:
                    print(f"  [Bio] {k}/{n} ({time.time() - t0:.1f}s)", flush=True)

        # Unsupervised per-subject robust normalization of waveforms (channel-wise) & 36-d stats
        print("[Bio] Applying unsupervised per-subject robust baseline normalization...", flush=True)
        for s in np.unique(subjects):
            mask = (subjects == s)
            for ch in range(3):
                sub_w = raw_waves[mask, ch, :].astype(np.float64)
                med = float(np.median(sub_w))
                iqr = float(np.percentile(sub_w, 75) - np.percentile(sub_w, 25))
                scale = max(iqr / 1.349, 1e-4)
                raw_waves[mask, ch, :] = np.clip((sub_w - med) / scale, -6.0, 6.0).astype(np.float32)

        norm_feats = robust_subject_normalize(raw_feats, subjects, min_scale=1e-4, clip=6.0)
        np.save(waves_out, raw_waves.astype(np.float16))
        np.save(feats_out, norm_feats.astype(np.float32))
        print(f"[Bio] Saved {waves_out} ({waves_out.stat().st_size/1024**2:.1f} MB) & {feats_out} ({feats_out.stat().st_size/1024**2:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
        del raw_waves, raw_feats, norm_feats
    else:
        print(f"[Bio] Already exists, skipping ({waves_out})")

    # ---- PART B: Real MediaPipe Pain Action Units (AU4/6/7/9/10/43) ----
    au_out = out_dir / "pain_aus_subj_norm.npy"
    au_stats_out = out_dir / "pain_aus_stats.npy"
    if not (au_out.exists() and au_stats_out.exists()):
        t1 = time.time()
        model_path = str(root / "models_cache/face_landmarker.task")
        au_tasks = [(i, str(root / str(r["cache_path"])), 8) for i, r in manifest.iterrows()]
        print(f"[AU] Extracting 12 Pain AUs (AU4/6/7/9/10/43) across 24 workers (8 frames/clip -> interp 16)...", flush=True)
        raw_aus = np.zeros((n, 16, 12), dtype=np.float32)
        det_total = 0
        with ProcessPoolExecutor(max_workers=24, initializer=_init_mp_worker, initargs=(model_path,)) as pool:
            for k, (idx, aus_16, det) in enumerate(pool.map(_extract_aus_one, au_tasks, chunksize=32), start=1):
                raw_aus[idx] = aus_16
                det_total += det
                if k % 2500 == 0 or k == n:
                    rate = det_total / max(1, k * 8) * 100.0
                    print(f"  [AU] {k}/{n} | face_detect_rate={rate:.1f}% ({time.time() - t1:.1f}s)", flush=True)

        # Unsupervised per-subject robust centering on AU sequence & 36-d dynamics [mean, max, max-mean]
        au_mean = raw_aus.mean(axis=1)
        au_max = raw_aus.max(axis=1)
        au_delta = au_max - au_mean
        raw_au_stats = np.concatenate([au_mean, au_max, au_delta], axis=-1).astype(np.float32)  # (N, 36)

        norm_aus = np.zeros_like(raw_aus, dtype=np.float32)
        for s in np.unique(subjects):
            mask = (subjects == s)
            sub_a = raw_aus[mask].reshape(-1, 12).astype(np.float64)
            med = np.median(sub_a, axis=0)
            iqr = np.maximum(np.percentile(sub_a, 75, axis=0) - np.percentile(sub_a, 25, axis=0), 0.02)
            scale = iqr / 1.349
            norm_aus[mask] = np.clip((raw_aus[mask] - med[None, None, :]) / scale[None, None, :], -6.0, 6.0).astype(np.float32)

        norm_au_stats = robust_subject_normalize(raw_au_stats, subjects, min_scale=1e-3, clip=6.0)
        np.save(out_dir / "pain_aus_raw.npy", raw_aus.astype(np.float16))
        np.save(au_out, norm_aus.astype(np.float16))
        np.save(au_stats_out, norm_au_stats.astype(np.float32))
        print(f"[AU] Saved {au_out} ({au_out.stat().st_size/1024**2:.1f} MB) & {au_stats_out} in {time.time() - t1:.1f}s", flush=True)
    else:
        print(f"[AU] Already exists, skipping ({au_out})")

    print(f"[v3 Extract] ALL COMPLETE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
