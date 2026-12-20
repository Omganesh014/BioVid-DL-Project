#!/usr/bin/env bash
set -euo pipefail
cd ~/BIOVID-OM
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

WAIT_PID=1453624
echo "=== [STAGE 6 QUEUE WATCHER STARTED $(date)] waiting for PID ${WAIT_PID} ==="
while kill -0 "${WAIT_PID}" 2>/dev/null; do
  sleep 60
done
echo "=== [PID ${WAIT_PID} EXITED $(date)] ==="

echo "=== [STAGE 6A] 5-FOLD SUBJECT CV: 3D_CNN_v2 (10 ep x 5 folds) ($(date)) ==="
.venv/bin/python -u -m src.train_v2_gated_ordinal \
  --models 3D_CNN \
  --cv-folds 5 --fold -1 \
  --epochs 10 --freeze-epochs 2 \
  --out-subdir server_rtx6000_cv5_3dcnn

echo "=== [STAGE 6B] 5-FOLD SUBJECT CV: videoSwin_v2 (10 ep x 5 folds) ($(date)) ==="
.venv/bin/python -u -m src.train_v2_gated_ordinal \
  --models videoSwin \
  --cv-folds 5 --fold -1 \
  --epochs 10 --freeze-epochs 2 \
  --out-subdir server_rtx6000_cv5_videoswin

echo "=== [FINAL REPORT] AGGREGATING ALL 5-FOLD CV RESULTS ($(date)) ==="
.venv/bin/python -u -m src.summarize_cv5

echo "=== ALL OVERNIGHT 5-FOLD CV COMPLETE ($(date)) ==="
