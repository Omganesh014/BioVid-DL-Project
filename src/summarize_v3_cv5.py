"""Aggregates 5-fold subject-independent CV summaries (mean +/- std) across all v3 architectures."""
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.calibrate_and_ensemble import eval_metrics, fit_binary_threshold, fit_temperature, softmax_np
from src.train_v3_subj_rank import fit_ordinal_cutpoints


def summarize_v3_dir(out_dir: Path, model_prefix: str) -> Dict:
    logs_dir = out_dir / "logs"
    raw_list: List[Dict[str, float]] = []
    cal_list: List[Dict[str, float]] = []
    fold_details = []

    for f in range(5):
        tag = f"{model_prefix}_v3_cv5_f{f}"
        vp = logs_dir / f"{tag}_val_logits.npz"
        tp = logs_dir / f"{tag}_test_logits.npz"
        if not (vp.exists() and tp.exists()):
            continue
        vd = np.load(vp, allow_pickle=True)
        td = np.load(tp, allow_pickle=True)
        T = fit_temperature(vd["logits"], vd["targets"])
        v_cal = softmax_np(vd["logits"], T)
        t_cal = softmax_np(td["logits"], T)
        tau = fit_binary_threshold(v_cal, vd["targets"])
        cuts = fit_ordinal_cutpoints(v_cal, vd["targets"])
        cut5 = float((np.digitize(t_cal @ np.arange(5, dtype=np.float64), cuts) == td["targets"]).mean())

        mr = eval_metrics(td["probs"], td["targets"], tau=0.5)
        mc = eval_metrics(t_cal, td["targets"], tau=tau)
        mc["cutpoint_cls5_acc"] = cut5
        yp5 = t_cal.argmax(axis=1)
        yt = td["targets"]
        for ci, cn in enumerate(["BL1", "PA1", "PA2", "PA3", "PA4"]):
            tp_c = int(((yp5 == ci) & (yt == ci)).sum())
            fp_c = int(((yp5 == ci) & (yt != ci)).sum())
            fn_c = int(((yp5 != ci) & (yt == ci)).sum())
            mc[f"f1_{cn}"] = 2 * tp_c / max(1, 2 * tp_c + fp_c + fn_c)

        raw_list.append(mr)
        cal_list.append(mc)
        fold_details.append({"fold": f, "val_T": round(T, 4), "val_tau": round(tau, 4), "val_cuts": [round(float(c), 3) for c in cuts], "cal": {k: round(float(v), 4) for k, v in mc.items()}})

    if not cal_list:
        return {"model": model_prefix, "n_folds_done": 0}

    agg_cal = {
        k: {"mean": round(float(np.mean([m[k] for m in cal_list])), 4), "std": round(float(np.std([m[k] for m in cal_list])), 4)}
        for k in cal_list[0].keys()
    }
    return {"model": model_prefix, "n_folds_done": len(cal_list), "cal_mean_std": agg_cal, "folds": fold_details}


def main() -> None:
    outputs = Path("outputs")
    specs = [
        ("Multimodal_CNN", outputs / "server_rtx6000_v3_cv5_multimodal"),
        ("3D_CNN", outputs / "server_rtx6000_v3_cv5_3dcnn"),
        ("videoSwin", outputs / "server_rtx6000_v3_cv5_videoswin"),
    ]
    report = {}
    csv_rows = []
    for name, d in specs:
        res = summarize_v3_dir(d, name)
        report[name] = res
        if res.get("n_folds_done", 0) > 0:
            c = res["cal_mean_std"]
            csv_rows.append({
                "Model": f"{name}_v3_cv5",
                "Folds": res["n_folds_done"],
                "Bin_Acc": f"{c['bin_acc']['mean']:.4f} +/- {c['bin_acc']['std']:.4f}",
                "Bin_AUROC": f"{c['bin_auroc']['mean']:.4f} +/- {c['bin_auroc']['std']:.4f}",
                "Triage3_Acc": f"{c['triage3_acc']['mean']:.4f} +/- {c['triage3_acc']['std']:.4f}",
                "Cls5_Acc": f"{c['cls5_acc']['mean']:.4f} +/- {c['cls5_acc']['std']:.4f}",
                "Cls5_Cutpoint_Acc": f"{c['cutpoint_cls5_acc']['mean']:.4f} +/- {c['cutpoint_cls5_acc']['std']:.4f}",
                "Cls5_MacroF1": f"{c['cls5_f1']['mean']:.4f} +/- {c['cls5_f1']['std']:.4f}",
                "QWK": f"{c['qwk']['mean']:.4f} +/- {c['qwk']['std']:.4f}",
                "F1_PA2": f"{c['f1_PA2']['mean']:.4f} +/- {c['f1_PA2']['std']:.4f}",
            })
            print(
                f"[{name}_v3 | {res['n_folds_done']} folds] "
                f"Bin={c['bin_acc']['mean']*100:.2f}±{c['bin_acc']['std']*100:.2f}% AUC={c['bin_auroc']['mean']:.4f} | "
                f"5Cls={c['cls5_acc']['mean']*100:.2f}±{c['cls5_acc']['std']*100:.2f}% (cut={c['cutpoint_cls5_acc']['mean']*100:.2f}%) "
                f"F1={c['cls5_f1']['mean']:.4f} QWK={c['qwk']['mean']:+.4f} PA2={c['f1_PA2']['mean']:.4f}"
            )
    (outputs / "final_v3_cv5_report.json").write_text(json.dumps(report, indent=2))
    if csv_rows:
        with open(outputs / "final_v3_cv5_report.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    print("Saved outputs/final_v3_cv5_report.{json,csv}")


if __name__ == "__main__":
    main()
