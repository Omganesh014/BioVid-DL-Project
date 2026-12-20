#!/usr/bin/env bash
set -euo pipefail
cd ~/BIOVID-OM
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
.venv/bin/python -u -m src.run_full_pipeline \
  --profile server_48gb \
  --results-subdir server_rtx6000_reg \
  --models CNNLSTM,3D_CNN,videoSwin,Multimodal_CNN \
  --epochs 15 \
  --reg-preset \
  --part-c-subjects 0 \
  --part-c-models Multimodal_CNN,videoSwin \
  --cpu-workers 24
