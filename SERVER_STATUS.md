# College GPU Server Handoff Status

> Password-free state tracker for this allocation. For credentials, check the latest allocation email/screenshot or resume conversation `586ce7da-8913-4991-8888-09621d49a0a5` / `c97bffcc-0c59-47ca-becb-384b31e3a7a0` (use `/compact` if the thread gets long).

## Active Allocation
- **Resource ID:** `CDC-HP-Z8-03`
- **Host / User:** `user3@172.16.0.27`
- **Window:** `2026-12-16` to `2026-12-20` (4-day continuation window; backup all results before `2026-12-20`)
- **Remote Workspace:** `/home/user3/BIOVID-OM`
- **Allocated GPU:** Email lists `GPU Number: 3` (1-based) → use **`CUDA_VISIBLE_DEVICES=2`** (3× NVIDIA RTX 6000 Ada Generation at indices `0, 1, 2`).
- **Server Specs & Caveats:**
  - `64` CPU cores, `251 GiB` RAM, `555G` free disk on `/` (after full `DB` upload).
  - Ubuntu 24.04, `Python 3.12.3` (`python3 -m venv` works; `.venv` not created yet).
  - `nvidia-smi` shows `Driver/library version mismatch` (NVML `595.112` vs kernel `595.99.02`), but `libcuda.so.1` works (`cuInit: 0`, `cuDeviceGetCount: 3`). Verify `torch.cuda.is_available()` after installing PyTorch.
- **Measured Upload Throughput:** `~10.6–11.7 MB/s` over wired Ethernet (`enp2s0`).

## Uploaded to `/home/user3/BIOVID-OM/` (Done — 100% Complete)
- `BIOVID` workspace code (`1.40 GB`, `1,348` files, `__pycache__` excluded)
- `DB/Paper_Data` (`148M`, `6 / 6` files)
- `DB/PartA` (`28G` on server / `29.04 GB`, `34,803 / 34,803` files)
- `DB/PartB` (`28G` on server / `29.87 GB`, `34,403 / 34,403` files)
- `DB/PartC` (`74G` on server / `78.77 GB`, `438 / 438` files)
- `DB/PartD` (`23G`, `1,263 / 1,263` files)
- `DB/PartE - BioVidEmoDB` (`1.8G`, `861 / 861` files)

## Pending Next Steps
1. **Create virtual environment & install dependencies** on `172.16.0.27`:
   ```bash
   ssh user3@172.16.0.27
   cd ~/BIOVID-OM
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt pyyaml
   CUDA_VISIBLE_DEVICES=2 python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
2. **Update hardcoded local paths on the server** (`~/BIOVID-OM` only — don't overwrite your local copies):
   - CSV manifests (`BioVid-DL/shared/subject_splits/inventory_with_splits.csv`, `BioVid-DL/shared/dataset_inventory/dataset_inventory.csv`, `BioVid-DL/Part_1_Pain_Recognition/preprocessing/part_c_segmented_manifest.csv`) and Python scripts (`src/config.py`, `train_dual_pipeline.py`, `BioVid-DL/shared/dataset_inventory/generate_inventory.py`, `BioVid-DL/Part_1_Pain_Recognition/preprocessing/segment_part_c.py`, `BioVid-DL/Part_3_Multimodal_Recognition/preprocessing/signal_processor.py`) currently point to `/run/media/acernitro/Ventoy/DB` (and `train_dual_pipeline.py` line 24 points to `/home/acernitro/X3D/ACDMICS/DL/proj`).
   - Replace `/run/media/acernitro/Ventoy/DB` → `/home/user3/BIOVID-OM/DB` (and `/home/acernitro/X3D/ACDMICS/DL/proj` → `/home/user3/BIOVID-OM`) on the server before launching training.
3. **Train inside `tmux`** (`export CUDA_VISIBLE_DEVICES=2`):
   - `Part_1_Pain_Recognition/train_part1.py` (or `train_part1_fast.py`)
   - `Part_2_Emotion_Recognition/train_part2.py` (or `train_part2_fast.py`)
   - `Part_3_Multimodal_Recognition/train_part3.py` (uses `BioVid-DL/shared/cache` / `preprocess_and_cache.py`)
   - Or `train_dual_pipeline.py`
4. **Download checkpoints/results** (`outputs/`, `BioVid-DL/Part_*/results/`, `BioVid-DL/Final_Comparative_Analysis/`) back to `/home/acernitro/X3D/ALL Projects/BIOVID/` before **`2026-12-15`**.

---

## Local RTX 4050 Checkpoint (Completed `2026-12-15 20:00 IST`) — Ready to Continue on Server GPU
- **Aligned Cache Built:** `BioVid-DL/shared/cache/aligned_abc/` (`850` unique deduplicated samples across Parts A + B + C with Part C filename collisions resolved) and `BioVid-DL/shared/cache/aligned_abc_manifest.csv`:
  - Subject-independent 3-way splits (`46` train / `10` val / `11` test subjects, zero overlap; `500 / 150 / 200` clips).
  - Pre-aligned `(8, 224, 224, 3)` RGB face crops, `(8, 1290)` `HSEmotion` (`enet_b0_8_va_mtl.pt`) affect embeddings + logits, and `(3, 2816)` filtered/z-scored `GSR`, `ECG`, `EMG` @ `512 Hz`.
- **Modular Pipeline Implemented (`src/`):**
  - `src/config.py`, `src/preprocess.py`
  - `src/models/`: `sensory_1dcnn.py`, `part1_models.py` (`resnet50`, `vivit` via `google/vivit-b-16x2-kinetics400`, `CNNLSTM` — Dual-Stream RGB + adjacent `x[t]-x[t-1]`, no `t=0` subtraction), `part2_models.py` (`3D_CNN` via `r2plus1d_18 @ 112x112` + `videoSwin` via `swin3d_t`, kept separate with Emotion + `3×1D-CNN`), `part3_models.py` (`MultimodalCNN`)
  - `src/train_eval.py`, `src/realtime_inference.py`, `src/run_full_pipeline.py`
- **Completed Local RTX 4050 Benchmark (`outputs/rtx4050_benchmark/`):**
  - All 6 models trained 25 epochs (`bfloat16`, effective batch size 16, no early stopping, best val checkpoint restored for one-time test eval).
  - Checkpoints (`*_best.pt`, `*_last.pt`), comparison matrix (`required_comparison_matrix.csv`), `training_summary.json`, and Part C continuous monitoring timelines (`part_c_continuous_timeline.csv`, `plots/*.png`) saved.
  - Top local results: `Part 1 + Part 2 Combined (Full)` = **0.8287 Binary AUROC / 0.7375 Binary Acc / 0.3000 5-Cls Acc**; standalone `Part 2 videoSwin (full)` = **0.8194 Binary AUROC / 0.7125 Binary Acc / 0.3000 5-Cls Acc / 0.2769 5-Cls F1**; `Part 3 Multimodal CNN (full)` = **0.7462 Binary AUROC / 0.6875 Binary Acc**.
- **Next Steps When Back on Server GPU:**
  1. Sync `src/`, `BioVid-DL/shared/cache/aligned_abc*`, and `outputs/rtx4050_benchmark/` to the new server workspace (check updated host/IP/GPU allocation when issued).
  2. Scale up aligned cache sample count across all `55 / 11 / 13` subjects in Parts A + B + C (e.g., `16` or `32` frames for `vivit` / `videoSwin`, full batch sizes `16–32` on 48GB GPU) and run Part C continuous monitoring with `videoSwin` + `Multimodal_CNN` across all 11 Part C test subjects.

---

## Server RTX 6000 Ada Checkpoint (Completed `2026-12-18 00:28 IST` & Synced Locally)
- **Remote State on `user3@172.16.0.27:~/BIOVID-OM`:**
  - `DB/` (`~152 GB`), `.venv/` (`torch 2.15.0+cu132`, `CUDA_VISIBLE_DEVICES=2` → `NVIDIA RTX 6000 Ada Generation`, `47.37 GB` VRAM), and `src/` (`server_48gb` profile + optional `--reg-preset` / `--results-subdir` / `--models` flags).
  - **Full 16-Frame Cache Built (`26,000` clips):** `BioVid-DL/shared/cache/aligned_abc_full_16f/` (`~62 GB` `.npz` clips) + `BioVid-DL/shared/cache/aligned_abc_full_16f_emotion/` (`26,000` `HSEmotion` `.npy` files) + `BioVid-DL/shared/cache/aligned_abc_full_16f_manifest.csv` (`train`: `19,600` / `55` canonical subjects, `val`: `3,000` / `10` subjects, `test`: `3,400` / `12` subjects, zero overlap).
- **Completed Models (`outputs/server_rtx6000_full/` — Synced to local `outputs/server_rtx6000_full/`):**
  - All 6 models trained 25 epochs with best val-loss checkpoint restored for held-out test (`3,400` clips):
    - **Part 1 + Part 2 Combined (Full Ensemble):** Bin **`81.10%`** (`AUC 0.8892`) | 3-Cls **`51.56%`** (`AUC 0.6994`) | 5-Cls **`32.91%`** (`AUC 0.6666`)
    - **`videoSwin` (Full, best Ep 1):** Bin **`80.88%`** (`AUC 0.8750`) | 3-Cls **`51.12%`** (`F1 0.4213`, `AUC 0.6802`) | 5-Cls **`32.56%`** (`AUC 0.6450`)
    - **`3D_CNN` (Full, best Ep 1):** Bin **`77.87%`** (`AUC 0.8859`) | 3-Cls **`52.53%`** (`AUC 0.6985`) | 5-Cls **`31.68%`** (`AUC 0.6566`)
    - **`Multimodal_CNN` (Full, best Ep 2):** Bin **`74.04%`** (`AUC 0.8906`) | 3-Cls **`50.24%`** (`AUC 0.6950`) | 5-Cls **`30.44%`** (`AUC 0.6583`)
    - **`CNNLSTM` (Video Only, best Ep 1):** Bin **`73.90%`** (`AUC 0.8016`) | 3-Cls **`48.88%`** (`AUC 0.6428`) | 5-Cls **`29.26%`** (`AUC 0.6167`)
    - **`vivit` (25-ep retrain, best Ep 5):** Bin **`66.91%`** (`AUC 0.7268`) | 3-Cls **`47.59%`** (`AUC 0.6106`) | 5-Cls **`27.97%`** (`AUC 0.6002`)
    - **`resnet50` (Video Only, best Ep 2):** Bin **`57.65%`** (`AUC 0.6677`) | 3-Cls **`45.44%`** (`AUC 0.5889`) | 5-Cls **`23.41%`** (`AUC 0.5735`)
  - **Part C Continuous Monitoring (11 unseen test subjects, `3,391` windows):** `videoSwin` (`67.71%` 5-Cls Acc, `0.838` MAE, `12.14 ms` latency) and `Multimodal_CNN` (`13.80%` 5-Cls Acc, `2.583` MAE, `5.89 ms` latency).

## Regularized Tuning Run (`2026-12-18 19:35 IST` — Completed & Backed Up Locally)
- **Output Dir (Local Mirror):** [outputs/server_rtx6000_reg/](file:///home/acernitro/X3D/ALL%20Projects/BIOVID/outputs/server_rtx6000_reg) (`803 MB`, `54` files synced cleanly from `user3@172.16.0.27:~/BIOVID-OM/outputs/server_rtx6000_reg/`) + extended analysis in [outputs/rtx6000_reg_analysis/](file:///home/acernitro/X3D/ALL%20Projects/BIOVID/outputs/rtx6000_reg_analysis).
- **Models & Schedule:** `CNNLSTM` → `3D_CNN` → `videoSwin` → `Multimodal_CNN` (`15` epochs each + 11-subject Part C monitoring; finished cleanly, zero active processes on server).
- **Regularization Preset (`--reg-preset`):** Differential LR (`backbone_lr=1e-5`, `head_lr=5e-5`), `weight_decay=1e-2` (excluding biases/norms), `dropout=0.5`, `label_smoothing=0.1`, `warmup_epochs=1`, and training-only brightness/contrast jitter + sensory/emotion noise (`std=0.05`).
- **Key Comparison vs `outputs/server_rtx6000_full/`:**
  - **`Multimodal_CNN (full)` improved:** `val_loss` `1.5747 → 1.5437`, Binary Acc `74.04% → 75.37%`, `BL1` Specificity `56.03% → 69.26%`, QWK `+0.3394 → +0.3467`, and Part C 5-Cls Acc `13.80% → 27.37%` (`MAE_pred 2.583 → 2.225`).
  - **`videoSwin`, `3D_CNN`, `CNNLSTM` performed better in `server_rtx6000_full/`:** `Part 1+2 Combined (Full)` stayed highest at **`81.10%` Bin / `0.8892` AUROC / `32.91%` 5-Cls / `+0.4320` QWK**.
  - **Backup Complete Before `2026-12-20`:** All trained checkpoints, logs, test `.npz` outputs, Part C timelines, plots, manifests, and emotion features are now backed up locally.


## Final Overnight Queue (`2026-12-19 21:45 IST` — ALL 6 STAGES COMPLETED & BACKED UP LOCALLY)
- **Allocation Closeout (`2026-12-20`):** Zero active processes on `user3@172.16.0.27`; **100% of trained checkpoints, logs, test/val logits, Part C timelines, plots, calibration reports, and 5-fold CV summaries are backed up locally in `outputs/`**.
- **Completed Folders Backed Up Locally:**
  - `outputs/calibration_dump/` (`4.1M`), `outputs/calibration_ensemble/` (`16K`), `outputs/part_c_baseline_norm/` (`12M`)
  - `outputs/server_rtx6000_v2/` (`301M` — `3D_CNN_v2`: **`82.28%` Bin / `0.8975` AUROC / `33.88%` 5-Cls / `+0.4522` QWK**)
  - `outputs/server_rtx6000_cv5_multimodal/` (`243M` — 5-fold: `78.08±3.08%` Bin / `0.8631` AUC / `31.78±1.56%` 5-Cls)
  - `outputs/server_rtx6000_cv5_3dcnn/` (`628M` — 5-fold: `78.50±2.92%` Bin / `0.8592` AUC / `32.45±1.32%` 5-Cls)
  - `outputs/server_rtx6000_cv5_videoswin/` (`633M` — 5-fold: **`78.80±3.59%` Bin / `0.8684` AUC / `32.66±1.85%` 5-Cls / `0.1071` `PA2` F1**)
  - `outputs/final_v2_cv5_report.{json,csv}`, `outputs/all_improvements.log`, `outputs/cv5_backbones.log`, and runner scripts.


## Final `v3` Experiment (`2026-12-20 22:07 IST` — Completed & Backed Up Byte-for-Byte)
- **What Changed:** Unsupervised per-subject baseline-normalized `GSR`/`ECG`/`EMG` waves + `36-d` stats, 12 real Google MediaPipe Pain AUs (`AU4/6/7/9/10/43`), 4-way reliability gate, and `SubjectPairwiseRankingLossV3` (`PA4 > PA3 > PA2 > PA1 > BL1`).
- **Local Backups Verified (`46` total `*_best.pt` across all suites, `0` mismatches):**
  - `outputs/server_rtx6000_v3/` (`315.1 MB`, `3` `.pt` — `Multimodal_CNN_v3`: **`33.97%`** 5-Cls / **`0.3130`** Macro-F1 / **`0.2230`** `PA2` F1; `3D_CNN_v3`: **`53.91%`** 3-Cls / **`0.2389`** `PA2` F1 / `1.5089` val loss)
  - `outputs/server_rtx6000_v3_cv5_multimodal/` (`255.6 MB`, `5` `.pt`)
  - `outputs/server_rtx6000_v3_cv5_3dcnn/` (`658.6 MB`, `5` `.pt`)
  - `outputs/server_rtx6000_v3_cv5_videoswin/` (`663.8 MB`, `5` `.pt`)
  - `outputs/final_v3_cv5_report.{csv,json}`, `outputs/v3_all.log`, `outputs/run_v3_all.sh`
  - `server_backup_2026-12-16/BioVid-DL/shared/cache/v3_features/` (`445.1 MiB` extracted AUs & subject-baseline biosignals).
- **Best Overall Hybrid Ensembles (`v2 + v3`):**
  - Original split `Part 2 v2+v3` (4-model): **`81.76%` Bin / `53.79%` 3-Cls / `34.71%` 5-Cls**
  - 5-Fold CV `ALL v2+v3` (6-model, `77` subjects): **`0.8730 ± 0.0300` AUROC / `53.43% ± 2.02%` 3-Cls / `33.21% ± 1.62%` 5-Cls / `+0.4150` QWK**
- **Server Closeout:** Safe to release `user3@172.16.0.27` once off-laptop backup of `.pt` weights is copied.
