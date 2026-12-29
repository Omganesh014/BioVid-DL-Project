#!/usr/bin/env bash
set -euo pipefail
GPU_ID="${1:-2}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1

cd ~/BIOVID-OM
source .venv/bin/activate

LOG_DIR="outputs/server_rtx6000_neural_holdout/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/suite_$(date +%Y%m%d_%H%M%S).log"

echo "=== Starting BIOVID-OM Hold-Out GPU Suite on GPU $GPU_ID at $(date) ===" | tee -a "$LOG"
echo "--- [1/3] Experiment #3: 77-Fold LOSO (Sensory3x1DCNN + PainAUEncoder) ---" | tee -a "$LOG"
python3 -m src.train_loso77_bio_au --epochs 12 --spb 16 --cps 8 2>&1 | tee -a "$LOG"

echo "--- [2/3] Experiment #4: Neural Few-Shot Subject Adaptation (v3 MM CV5) ---" | tee -a "$LOG"
python3 -m src.eval_neural_fewshot_adapt --steps 35 --lr 3e-4 --draws 3 2>&1 | tee -a "$LOG"

echo "--- [3/3] Experiment #5: Random Clip Split IDENTITY_LEAKAGE_DIAGNOSTIC ---" | tee -a "$LOG"
python3 -m src.train_random_clip_diag --epochs 10 --batch-size 32 2>&1 | tee -a "$LOG"

echo "=== ALL 3 JOBS FINISHED at $(date) ===" | tee -a "$LOG"
