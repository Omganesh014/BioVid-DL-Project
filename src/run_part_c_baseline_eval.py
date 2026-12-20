"""Evaluates Part C continuous monitoring with rolling baseline biosignal normalization + fast sequential decode."""
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.analyze_server_results import compute_qwk, compute_roc_curve_np
from src.config import LocalPipelineConfig
from src.realtime_inference import run_part_c_continuous_monitoring


def summarize_part_c_df(csv_path: Path) -> Dict[str, float]:
    rows = list(csv.DictReader(open(csv_path)))
    gt = np.array([int(r["gt_pain_level"]) for r in rows])
    pr = np.array([int(r["pred_pain_level"]) for r in rows])
    ex = np.array([float(r["expected_pain_level"]) for r in rows])
    pain_p = np.array([float(r["pain_prob"]) for r in rows])
    sev_p = np.array([float(r["severe_pain_prob"]) for r in rows])
    lat = np.array([float(r["latency_ms"]) for r in rows])

    acc5 = float((gt == pr).mean())
    qwk = compute_qwk(gt, pr, num_classes=5)
    f1s = []
    for c in range(5):
        tp = int(((pr == c) & (gt == c)).sum())
        fp = int(((pr == c) & (gt != c)).sum())
        fn = int(((pr != c) & (gt == c)).sum())
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    macro_f1 = float(np.mean(f1s))

    # Any pain (>0) vs BL1 (0)
    yb_any = (gt > 0).astype(np.int64)
    _, _, auc_any = compute_roc_curve_np(yb_any, pain_p)
    # Severe (PA4) vs BL1 (0)
    mask_sev = (gt == 0) | (gt == 4)
    yb_sev = (gt[mask_sev] == 4).astype(np.int64)
    _, _, auc_sev = compute_roc_curve_np(yb_sev, sev_p[mask_sev])

    return {
        "windows": len(rows),
        "acc_5cls": round(acc5, 4),
        "macro_f1_5cls": round(macro_f1, 4),
        "qwk": round(qwk, 4),
        "mae_exp": round(float(np.abs(gt - ex).mean()), 4),
        "mae_pred": round(float(np.abs(gt - pr).mean()), 4),
        "auc_pain_vs_bl1": round(auc_any, 4),
        "auc_pa4_vs_bl1": round(auc_sev, 4),
        "mean_latency_ms": round(float(lat.mean()), 2),
        "pred_pa4_count": int((pr == 4).sum()),
        "pred_bl1_count": int((pr == 0).sum()),
    }


def main() -> None:
    cfg = LocalPipelineConfig(profile="server_48gb", results_subdir="part_c_baseline_norm")
    cal_file = cfg.project_root / "outputs/calibration_ensemble/calibrated_and_ensemble_metrics.csv"
    temps: Dict[str, float] = {}
    if cal_file.exists():
        for r in csv.DictReader(open(cal_file)):
            temps[r["Model"]] = float(r["Val_T"])

    jobs = [
        ("Multimodal_CNN", cfg.project_root / "outputs/server_rtx6000_full/checkpoints/Multimodal_CNN_best.pt", temps.get("full_Multimodal_CNN_full", 1.0), "_full_basenorm"),
        ("Multimodal_CNN", cfg.project_root / "outputs/server_rtx6000_reg/checkpoints/Multimodal_CNN_best.pt", temps.get("reg_Multimodal_CNN_full", 1.0), "_reg_basenorm"),
        ("videoSwin", cfg.project_root / "outputs/server_rtx6000_full/checkpoints/videoSwin_best.pt", temps.get("full_videoSwin_full", 1.0), "_full_basenorm"),
    ]
    summary = {}
    for model_name, ckpt, temp, suffix in jobs:
        if not ckpt.exists():
            print(f"[SKIP] Missing {ckpt}")
            continue
        t0 = time.time()
        print(f"\n=== Part C Baseline-Norm: {model_name}{suffix} (T={temp:.3f}) ===", flush=True)
        run_part_c_continuous_monitoring(
            cfg=cfg,
            model_name=model_name,
            step_sec=5.0,
            window_sec=5.52,
            max_subjects=0,
            use_baseline_norm=True,
            baseline_init_sec=45.0,
            temperature=temp,
            out_suffix=suffix,
            checkpoint_path=ckpt,
            fast_sequential=True,
        )
        csv_p = cfg.results_dir / f"part_c_continuous_timeline_{model_name}{suffix}.csv"
        st = summarize_part_c_df(csv_p)
        st["elapsed_sec"] = round(time.time() - t0, 1)
        summary[f"{model_name}{suffix}"] = st
        print("  SUMMARY:", json.dumps(st), flush=True)

    out_json = cfg.results_dir / "part_c_basenorm_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"SAVED {out_json}")


if __name__ == "__main__":
    main()
