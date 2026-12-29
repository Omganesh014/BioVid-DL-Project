#!/usr/bin/env bash
set -euo pipefail
GPU_ID="${1:-2}"
WAIT_PID="${2:-1574389}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1

cd ~/BIOVID-OM
source .venv/bin/activate

echo "=== [E2E Queue] Waiting for Option A PID $WAIT_PID to finish at $(date) ==="
while kill -0 "$WAIT_PID" 2>/dev/null; do
  sleep 30
done
echo "=== [E2E Queue] PID $WAIT_PID exited at $(date). Starting TRUE END-TO-END RAW-VIDEO 77-Fold LOSO ==="

python3 -m src.train_loso77_e2e_video --backbone both --epochs 5 --freeze-epochs 1 --head-lr 1.2e-4 --bb-lr 2.5e-5 --modality-dropout 0.15

echo "=== TRUE END-TO-END 77-FOLD LOSO COMPLETE at $(date) ==="
