#!/usr/bin/env bash
set -euo pipefail
GPU_ID="${1:-2}"
WAIT_PID="${2:-1573223}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1

cd ~/BIOVID-OM
source .venv/bin/activate

echo "=== [Queue] Waiting for current suite PID $WAIT_PID to finish at $(date) ==="
while kill -0 "$WAIT_PID" 2>/dev/null; do
  sleep 20
done
echo "=== [Queue] PID $WAIT_PID exited at $(date). Starting Option A: Frozen-Backbone 77-Fold LOSO (videoSwin + 3D_CNN) ==="

echo "--- [A1/2] Extracting frozen Kinetics-400 r2plus1d_18 + swin3d_t + HSEmotion sequences ---"
python3 -m src.extract_kinetics_embeddings --batch-size 64 --num-workers 10

echo "--- [A2/2] Running 77-Fold LOSO on 3D_CNN + videoSwin (+ ensemble) ---"
python3 -m src.train_loso77_frozen_video --backbone both --epochs 10 --spb 16 --cps 8 --modality-dropout 0.15

echo "=== OPTION A 77-FOLD LOSO COMPLETE at $(date) ==="
