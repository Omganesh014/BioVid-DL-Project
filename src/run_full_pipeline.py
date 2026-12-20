"""End-to-end runner: aligned preprocessing, 6-model training/eval, comparison matrix, plots & Part C monitoring."""
import argparse
import matplotlib.pyplot as plt
import pandas as pd

from src.config import LocalPipelineConfig
from src.realtime_inference import RealTimePainPredictor, run_part_c_continuous_monitoring
from src.train_eval import run_all_models


def plot_comparison_matrix(df_matrix: pd.DataFrame, cfg: LocalPipelineConfig) -> None:
    """Plots Binary, 3-Class Triage, and 5-Class Accuracy / Macro-F1 / AUROC comparisons."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=200)
    labels = df_matrix["Model / Mode"].tolist()
    y_pos = range(len(labels))

    for ax, (metric_col, title) in zip(
        axes,
        [
            ("Bin_AUROC", "Binary (BL1 vs PA4) AUROC"),
            ("Triage3_MacroF1", "3-Class Triage Macro-F1"),
            ("Cls5_MacroF1", "5-Class (BL1–PA4) Macro-F1"),
        ],
    ):
        vals = df_matrix[metric_col].fillna(0.0).tolist()
        ax.barh(list(y_pos), vals, color="#3b75af")
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(labels if ax is axes[0] else [], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0.0, max(0.65, max(vals) + 0.1))
        ax.grid(axis="x", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    out_png = cfg.plots_dir / "comparison_matrix_overview.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved comparison matrix chart -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--profile", type=str, default="rtx4050", choices=["rtx4050", "server_48gb"])
    parser.add_argument("--force-preprocess", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--part-c-subjects", type=int, default=2, help="0 means all unseen Part C test subjects")
    parser.add_argument("--part-c-models", type=str, default="Multimodal_CNN", help="Comma-separated model names for Part C monitoring")
    parser.add_argument("--cpu-workers", type=int, default=32)
    parser.add_argument("--results-subdir", type=str, default=None, help="Optional subdir under outputs/ to isolate experiments")
    parser.add_argument("--models", type=str, default="", help="Optional comma-separated subset of models to run")
    parser.add_argument("--reg-preset", action="store_true", help="Enable stronger regularization preset (differential LR, weight decay 1e-2, dropout 0.5, label smoothing 0.1, aug)")
    args = parser.parse_args()

    cfg_kwargs = {"epochs": args.epochs, "profile": args.profile}
    if args.results_subdir:
        cfg_kwargs["results_subdir"] = args.results_subdir
    if args.reg_preset:
        cfg_kwargs.update({
            "lr": 5e-5,
            "backbone_lr": 1e-5,
            "weight_decay": 1e-2,
            "dropout": 0.5,
            "label_smoothing": 0.1,
            "warmup_epochs": 1,
            "augment_reg": True,
        })
    cfg = LocalPipelineConfig(**cfg_kwargs)
    selected_models = [m.strip() for m in args.models.split(",") if m.strip()] or None
    df_matrix = run_all_models(
        epochs=args.epochs,
        force_preprocess=args.force_preprocess,
        force_retrain=args.force_retrain,
        profile=args.profile,
        cpu_workers=args.cpu_workers,
        cfg=cfg,
        models=selected_models,
    )
    plot_comparison_matrix(df_matrix, cfg)

    pc_models = [m.strip() for m in args.part_c_models.split(",") if m.strip()]
    max_subj = None if args.part_c_subjects <= 0 else args.part_c_subjects
    for pc_model in pc_models:
        print(f"\n=== Running Part C Continuous Pain Monitoring ({pc_model}) ===")
        df_pc = run_part_c_continuous_monitoring(
            cfg=cfg,
            model_name=pc_model,
            step_sec=5.0,
            window_sec=5.52,
            max_subjects=max_subj,
        )
        print(f"Part C monitoring complete ({pc_model}): {len(df_pc)} total sliding windows evaluated.")

    # Quick streaming smoke test on RealTimePainPredictor
    smoke_model = "Multimodal_CNN" if (cfg.checkpoints_dir / "Multimodal_CNN_best.pt").exists() else (selected_models[0] if selected_models else "Multimodal_CNN")
    if (cfg.checkpoints_dir / f"{smoke_model}_best.pt").exists():
        import numpy as np
        rt = RealTimePainPredictor(model_name=smoke_model, mode="full", window_frames=cfg.num_frames, cfg=cfg)
        dummy_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(cfg.num_frames):
            rt.push_frame(dummy_rgb)
        res = rt.predict_window(bio_window=np.zeros((3, cfg.bio_length), dtype=np.float32))
        print(f"RealTimePainPredictor smoke test OK ({smoke_model}): {res}")


if __name__ == "__main__":
    main()
