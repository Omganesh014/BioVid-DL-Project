#!/usr/bin/env bash
set -euo pipefail
cd ~/BIOVID-OM
OUT="outputs/server_rtx6000_full"
LOG="$OUT/train_all.log"

echo "=== VIVIT 25-EPOCH QUEUE WATCHER STARTED ($(date)) waiting for PID 1198380 ==="
while kill -0 1198380 2>/dev/null; do
    sleep 30
done

echo "=== PID 1198380 EXITED ($(date)) — VERIFYING PREREQUISITES ==="
for f in \
    "$OUT/logs/videoSwin_full_test_outputs.npz" \
    "$OUT/logs/Multimodal_CNN_full_test_outputs.npz" \
    "$OUT/part_c_continuous_timeline.csv" \
    "$OUT/part_c_continuous_timeline_videoSwin.csv"
do
    if [ ! -f "$f" ]; then
        echo "ERROR: Expected completion file missing: $f — aborting vivit retrain." | tee -a "$LOG"
        exit 1
    fi
done

mkdir -p "$OUT/vivit_22ep_backup"
for f in \
    "$OUT/checkpoints/vivit_best.pt" \
    "$OUT/logs/vivit_history.csv" \
    "$OUT/logs/vivit_full_test_outputs.npz"
do
    if [ -f "$f" ]; then
        mv -f "$f" "$OUT/vivit_22ep_backup/"
    fi
done

export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "" >> "$LOG"
echo "=== STARTING FULL 25-EPOCH VIVIT RETRAIN ($(date)) ===" >> "$LOG"
.venv/bin/python -u -m src.run_full_pipeline \
    --profile server_48gb \
    --epochs 25 \
    --part-c-subjects 0 \
    --part-c-models "" \
    --cpu-workers 24 >> "$LOG" 2>&1 &
VIVIT_PID=$!
echo "$VIVIT_PID" > "$OUT/train.pid"
echo "Started vivit 25-epoch pipeline PID=$VIVIT_PID"
wait "$VIVIT_PID"
echo "=== FULL 25-EPOCH VIVIT RETRAIN COMPLETE ($(date)) ===" >> "$LOG"
