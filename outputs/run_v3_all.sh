#!/usr/bin/env bash
set -euo pipefail
cd ~/BIOVID-OM
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== [V3 STAGE 1/4] EXTRACT SUBJECT-BASELINE BIO + MEDIAPIPE PAIN AUs ($(date)) ==="
.venv/bin/python -u -m src.extract_v3_features

echo "=== [V3 STAGE 2/4] TRAIN ORIGINAL SPLIT: Multimodal_CNN_v3, 3D_CNN_v3, videoSwin_v3 (10 ep) ($(date)) ==="
.venv/bin/python -u -m src.train_v3_subj_rank \
  --models Multimodal_CNN,3D_CNN,videoSwin \
  --epochs 10 --freeze-epochs 2 \
  --out-subdir server_rtx6000_v3

echo "=== [V3 STAGE 3A/4] 5-FOLD CV: Multimodal_CNN_v3 (10 ep x 5) ($(date)) ==="
.venv/bin/python -u -m src.train_v3_subj_rank \
  --models Multimodal_CNN --cv-folds 5 --fold -1 \
  --epochs 10 --freeze-epochs 2 \
  --out-subdir server_rtx6000_v3_cv5_multimodal

echo "=== [V3 STAGE 3B/4] 5-FOLD CV: 3D_CNN_v3 (10 ep x 5) ($(date)) ==="
.venv/bin/python -u -m src.train_v3_subj_rank \
  --models 3D_CNN --cv-folds 5 --fold -1 \
  --epochs 10 --freeze-epochs 2 \
  --out-subdir server_rtx6000_v3_cv5_3dcnn

echo "=== [V3 STAGE 3C/4] 5-FOLD CV: videoSwin_v3 (10 ep x 5) ($(date)) ==="
.venv/bin/python -u -m src.train_v3_subj_rank \
  --models videoSwin --cv-folds 5 --fold -1 \
  --epochs 10 --freeze-epochs 2 \
  --out-subdir server_rtx6000_v3_cv5_videoswin

echo "=== [V3 STAGE 4/4] AGGREGATING FINAL V3 5-FOLD REPORT ($(date)) ==="
.venv/bin/python -u -m src.summarize_v3_cv5

echo "=== ALL V3 EXPERIMENTS COMPLETE ($(date)) ==="
