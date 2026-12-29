#!/usr/bin/env python3
"""
v4 Feature Extraction (Priorities #1 + #3):
  #1  Domain physiological features from 512 Hz GSR/ECG/EMG waveforms (pure NumPy/SciPy,
      zero fragile external deps; uses scipy.signal for filtering/peaks/Welch PSD):
        - GSR: tonic level/slope, phasic SCR high-pass STD/max/AUC/peak-count/rise-rate,
               onset (0-1.5s) vs ramp (1.5-3.0s) vs peak (3.0-5.5s) means + peak-onset deltas.
        - ECG: HR proxy (R-peak detection), RR mean/std (SDNN)/RMSSD/pNN50, waveform energy,
               windowed onset/peak deltas.
        - EMG: RMS, MAV, zero-crossing rate, waveform length, spectral median frequency,
               low/mid/high bandpower ratios, peak-onset RMS delta.
      Total: 60-d raw physio features, PLUS within-subject z-scored -> 60-d delta (total 120-d?
      compact 66-d subj-norm + raw-delta!).
  #3  Peak-pain window alignment (t = 2.0-5.0 s) + first-1s drift subtraction + AU velocities:
        - From pain_aus_subj_norm.npy (26000, 16, 12):
            * first-2-frame baseline delta: peak_mean(6:15) - start_mean(0:2)  (12-d)
            * peak window max (6:15)                                            (12-d)
            * peak window std (6:15)                                            (12-d)
            * mean/max velocity |dAU/dt|                                        (24-d)
            * signed peak trend (end - start)                                   (12-d)
          Total: 72-d peak-aligned AU dynamics.
Saves under BioVid-DL/shared/cache/v4_features/:
  - v4_physio_feats.npy  (26000, 60) float32
  - v4_au_dyn_feats.npy  (26000, 72) float32
"""
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch

FS = 512.0


def _safe_filt(x: np.ndarray, b, a) -> np.ndarray:
    if len(x) <= 18 or not np.isfinite(x).all():
        return np.nan_to_num(x)
    try:
        return filtfilt(b, a, x)
    except Exception:
        return x


def _extract_one_clip(wave_3xl: np.ndarray) -> np.ndarray:
    # wave_3xl: (3, 2816) [GSR, ECG, EMG]
    w = np.nan_to_num(wave_3xl.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    gsr, ecg, emg = w[0], w[1], w[2]
    n = len(gsr)
    i_on = int(min(n, 1.5 * FS))
    i_rm = int(min(n, 3.0 * FS))

    feats = []

    # --- 1. GSR (20 features): tonic + phasic SCR + onset/ramp/peak ---
    b_hp, a_hp = butter(2, 0.05 / (FS / 2.0), btype="highpass")
    b_lp, a_lp = butter(2, 1.0 / (FS / 2.0), btype="lowpass")
    gsr_lp = _safe_filt(gsr, b_lp, a_lp)
    gsr_ph = _safe_filt(gsr_lp, b_hp, a_hp)
    dg = np.diff(gsr_lp)
    t = np.linspace(0.0, 1.0, n)
    slope = float(np.dot(t - t.mean(), gsr_lp - gsr_lp.mean()) / (np.dot(t - t.mean(), t - t.mean()) + 1e-8))
    pks_g, props_g = find_peaks(gsr_ph, distance=int(0.8 * FS), prominence=max(1e-4, 0.35 * np.std(gsr_ph)))
    prom_sum = float(np.sum(props_g["prominences"])) if len(pks_g) else 0.0
    g_on, g_rm, g_pk = gsr_lp[:i_on].mean(), gsr_lp[i_on:i_rm].mean(), gsr_lp[i_rm:].mean()
    feats.extend([
        gsr_lp.mean(), gsr_lp.std(), gsr_lp.min(), gsr_lp.max(), np.ptp(gsr_lp), slope,
        gsr_ph.std(), gsr_ph.max(), np.mean(np.abs(gsr_ph)), float(len(pks_g)), prom_sum,
        np.maximum(dg, 0).mean(), np.maximum(dg, 0).max(), dg.std(),
        g_on, g_rm, g_pk, g_pk - g_on, g_rm - g_on, float(np.argmax(gsr_lp) / max(1, n)),
    ])

    # --- 2. ECG (20 features): R-peaks + HRV (SDNN/RMSSD/pNN50) + windowed energy ---
    b_bp, a_bp = butter(2, [5.0 / (FS / 2.0), 25.0 / (FS / 2.0)], btype="bandpass")
    ecg_bp = _safe_filt(ecg, b_bp, a_bp)
    e_sd = float(np.std(ecg_bp)) + 1e-8
    r_pks, _ = find_peaks(np.abs(ecg_bp), distance=int(0.32 * FS), height=1.2 * e_sd)
    if len(r_pks) >= 3:
        rr = np.diff(r_pks) / FS * 1000.0  # ms
        rr = rr[(rr > 300.0) & (rr < 1800.0)]
    else:
        rr = np.array([], dtype=np.float64)
    if len(rr) >= 2:
        drr = np.diff(rr)
        rr_mean, rr_std = float(rr.mean()), float(rr.std())
        rmssd = float(np.sqrt(np.mean(drr ** 2)))
        pnn50 = float(np.mean(np.abs(drr) > 50.0))
        hr = float(60000.0 / max(rr_mean, 1e-3))
        rr_min, rr_max = float(rr.min()), float(rr.max())
        # early vs late HR proxy
        half = len(rr) // 2
        rr_delta = float(rr[half:].mean() - rr[:half].mean()) if half >= 1 else 0.0
    else:
        rr_mean, rr_std, rmssd, pnn50, hr, rr_min, rr_max, rr_delta = 800.0, 0.0, 0.0, 0.0, 75.0, 800.0, 800.0, 0.0
    e_on = float(np.sqrt(np.mean(ecg_bp[:i_on] ** 2)))
    e_rm = float(np.sqrt(np.mean(ecg_bp[i_on:i_rm] ** 2)))
    e_pk = float(np.sqrt(np.mean(ecg_bp[i_rm:] ** 2)))
    ecg_abs = np.abs(ecg)
    feats.extend([
        hr, rr_mean, rr_std, rmssd, pnn50, rr_min, rr_max, rr_delta, float(len(r_pks)),
        ecg.mean(), ecg.std(), np.ptp(ecg), ecg_abs.mean(), np.percentile(ecg_abs, 95),
        e_on, e_rm, e_pk, e_pk - e_on, e_rm - e_on,
        float(np.mean((ecg_bp - ecg_bp.mean()) ** 4) / (e_sd ** 4)),
    ])

    # --- 3. EMG (20 features): RMS/MAV/ZCR/WL + Welch PSD median freq & band ratios + deltas ---
    b_emg, a_emg = butter(2, [20.0 / (FS / 2.0), 200.0 / (FS / 2.0)], btype="bandpass")
    emg_bp = _safe_filt(emg, b_emg, a_emg)
    rms = float(np.sqrt(np.mean(emg_bp ** 2)))
    mav = float(np.mean(np.abs(emg_bp)))
    wl = float(np.mean(np.abs(np.diff(emg_bp))))
    zcr = float(np.mean(np.diff(np.signbit(emg_bp))))
    freqs, psd = welch(emg_bp, fs=FS, nperseg=min(512, n))
    psd_sum = float(np.sum(psd)) + 1e-12
    cdf = np.cumsum(psd) / psd_sum
    mdf = float(freqs[np.searchsorted(cdf, 0.5)]) if len(freqs) else 0.0
    mnf = float(np.sum(freqs * psd) / psd_sum)
    b_lo = float(np.sum(psd[(freqs >= 20) & (freqs < 60)]) / psd_sum)
    b_md = float(np.sum(psd[(freqs >= 60) & (freqs < 120)]) / psd_sum)
    b_hi = float(np.sum(psd[(freqs >= 120) & (freqs <= 200)]) / psd_sum)
    m_on = float(np.sqrt(np.mean(emg_bp[:i_on] ** 2)))
    m_rm = float(np.sqrt(np.mean(emg_bp[i_on:i_rm] ** 2)))
    m_pk = float(np.sqrt(np.mean(emg_bp[i_rm:] ** 2)))
    # 5-second energy bins slope
    m_abs = np.abs(emg_bp)
    feats.extend([
        rms, mav, wl, zcr, np.max(m_abs), np.percentile(m_abs, 90), np.percentile(m_abs, 95),
        mdf, mnf, b_lo, b_md, b_hi, b_hi / (b_lo + 1e-6),
        m_on, m_rm, m_pk, m_pk - m_on, m_pk / (m_on + 1e-6),
        float(emg_bp.std()), float(np.argmax(np.abs(emg_bp)) / max(1, n)),
    ])
    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_au_peak_dynamics(au_norm: np.ndarray) -> np.ndarray:
    """
    au_norm: (N, 16, 12) float16/32
    Peak pain window is roughly t = 2.0-5.0s -> frames [6:15].
    First ~0.7-1.0s baseline is frames [0:2].
    """
    x = np.nan_to_num(au_norm.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    start = x[:, :2, :].mean(axis=1)           # (N, 12)
    peak = x[:, 6:15, :]                       # (N, 9, 12)
    peak_delta = peak.mean(axis=1) - start     # (N, 12)
    peak_max = peak.max(axis=1)                # (N, 12)
    peak_std = peak.std(axis=1)                # (N, 12)
    vel = np.diff(x, axis=1)                   # (N, 15, 12)
    vel_abs_mean = np.abs(vel).mean(axis=1)    # (N, 12)
    vel_pos_max = np.maximum(vel, 0).max(axis=1)  # (N, 12)
    end_trend = x[:, -3:, :].mean(axis=1) - start  # (N, 12)
    return np.concatenate([peak_delta, peak_max, peak_std, vel_abs_mean, vel_pos_max, end_trend], axis=1).astype(np.float32)


def main():
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "BioVid-DL/shared/cache"
    v3_dir = cache_dir / "v3_features"
    out_dir = cache_dir / "v4_features"
    out_dir.mkdir(parents=True, exist_ok=True)

    p_phys = out_dir / "v4_physio_feats.npy"
    p_au = out_dir / "v4_au_dyn_feats.npy"
    if p_phys.exists() and p_au.exists():
        print(f"[v4 Extract] Already exists in {out_dir}; skipping.", flush=True)
        return

    manifest = pd.read_csv(cache_dir / "aligned_abc_full_16f_manifest.csv")
    subjects = manifest["canonical_subject"].astype(str).to_numpy()
    n = len(manifest)

    print(f"[v4 Extract] Loading subj_bio_waves.npy ({n} clips) & extracting 60-d EDA/HRV/EMG + window deltas...", flush=True)
    waves = np.load(v3_dir / "subj_bio_waves.npy")
    with mp.Pool(processes=min(12, mp.cpu_count() or 4)) as pool:
        rows = pool.map(_extract_one_clip, [waves[i] for i in range(n)], chunksize=256)
    phys = np.stack(rows, axis=0).astype(np.float32)

    # Unsupervised within-subject robust z-scoring (ZERO labels used — strictly leak-free!)
    phys_norm = np.zeros_like(phys)
    for s in np.unique(subjects):
        m = subjects == s
        xs = phys[m]
        mu = np.median(xs, axis=0, keepdims=True)
        mad = np.median(np.abs(xs - mu), axis=0, keepdims=True) * 1.4826
        sd = np.where(mad < 1e-6, xs.std(axis=0, keepdims=True), mad)
        sd = np.where(sd < 1e-6, 1.0, sd)
        phys_norm[m] = np.clip((xs - mu) / sd, -6.0, 6.0)
    np.save(p_phys, phys_norm)
    print(f"[v4 Extract] Saved v4_physio_feats.npy {phys_norm.shape} in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    au_norm = np.load(v3_dir / "pain_aus_subj_norm.npy")
    au_dyn = extract_au_peak_dynamics(au_norm)
    np.save(p_au, au_dyn)
    print(f"[v4 Extract] Saved v4_au_dyn_feats.npy {au_dyn.shape} in {time.time()-t1:.1f}s", flush=True)
    print(f"[v4 Extract DONE] Total time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
