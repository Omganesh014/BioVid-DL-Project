#!/usr/bin/env bash
set -euo pipefail
cd ~/BIOVID-OM
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -u -c "from src.config import LocalPipelineConfig; from src.preprocess import build_full_aligned_abc_cache; cfg = LocalPipelineConfig(profile='server_48gb'); build_full_aligned_abc_cache(cfg, cpu_workers=24)"
