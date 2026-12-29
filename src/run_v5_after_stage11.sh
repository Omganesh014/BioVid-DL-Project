#!/usr/bin/env bash
set -euo pipefail
GPU_ID="${1:-2}"
WAIT_PID="${2:-1575109}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1

cd ~/BIOVID-OM
source .venv/bin/activate

echo "=== [v5 Queue] Waiting for Stage 11 PID $WAIT_PID to finish at $(date) ==="
while kill -0 "$WAIT_PID" 2>/dev/null; do
  sleep 30
done
echo "=== [v5 Queue] PID $WAIT_PID exited at $(date). Starting v5 High-ROI Upgrade Suite ==="

echo "--- [v5-1/4] Extracting frozen DINOv2-base peak-window embeddings (26k clips) ---"
python3 -m src.extract_dinov2_embeddings --batch-size 64 --num-workers 10

echo "--- [v5-2/4] Running 77-Fold LOSO GBDT (HistGradientBoosting Cls+Reg on 204-d) ---"
python3 -m src.train_gbdt_loso77

echo "--- [v5-3/4] Running v4 Ablations, Multi-Seed v4 (3x), DINOv2-Gated & Cross-Attention FT-Transformer ---"
python3 -m src.train_v5_ablations_and_crossattn

echo "--- [v5-4/4] Building ULTIMATE v5 Mega-Ensemble + 95% Bootstrap CIs + Wilcoxon p-values + Failure Analysis ---"
python3 -m src.build_v5_ultimate_ensemble_and_stats

echo "=== v5 HIGH-ROI UPGRADE SUITE COMPLETE at $(date) ==="
