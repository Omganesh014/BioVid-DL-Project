#!/usr/bin/env bash
set -euo pipefail
cd ~/BIOVID-OM
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== [STAGE 1/5] DUMP VAL+TEST LOGITS ($(date)) ==="
.venv/bin/python -u -m src.dump_val_test_logits

echo "=== [STAGE 2/5] CALIBRATE + HYBRID ENSEMBLE + BOOTSTRAP CI ($(date)) ==="
.venv/bin/python -u -m src.calibrate_and_ensemble --n-boot 2000

echo "=== [STAGE 3/5] PART C BASELINE-NORMALIZED FAST EVAL ($(date)) ==="
.venv/bin/python -u -m src.run_part_c_baseline_eval

echo "=== [STAGE 4/5] V2 GATED ORDINAL TRAINING (Multimodal_CNN, 3D_CNN, videoSwin, 10 ep) ($(date)) ==="
.venv/bin/python -u -m src.train_v2_gated_ordinal \
  --models Multimodal_CNN,3D_CNN,videoSwin \
  --epochs 10 --freeze-epochs 2 \
  --out-subdir server_rtx6000_v2

echo "=== [STAGE 5/5] 5-FOLD SUBJECT CV ON Multimodal_CNN_v2 (10 ep x 5 folds) ($(date)) ==="
.venv/bin/python -u -m src.train_v2_gated_ordinal \
  --models Multimodal_CNN \
  --cv-folds 5 --fold -1 \
  --epochs 10 --freeze-epochs 2 \
  --out-subdir server_rtx6000_cv5_multimodal

echo "=== ALL 7 IMPROVEMENTS COMPLETE ($(date)) ==="
