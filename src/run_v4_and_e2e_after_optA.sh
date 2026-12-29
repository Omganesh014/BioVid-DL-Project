#!/usr/bin/env bash
set -euo pipefail
GPU_ID="${1:-2}"
WAIT_PID="${2:-1574389}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1

cd ~/BIOVID-OM
source .venv/bin/activate

echo "=== [v4+E2E Queue] Waiting for Option A PID $WAIT_PID to finish at $(date) ==="
while kill -0 "$WAIT_PID" 2>/dev/null; do
  sleep 20
done

echo "=== [v4 #1+#3] Extracting 60-d EDA/HRV/EMG phasic features + 72-d peak-window AU dynamics at $(date) ==="
python3 -m src.extract_v4_physio_dynamics

echo "=== [v4 #1+#2+#3+#5] Running SSL BioMAE pretraining + 77-Fold LOSO (Gaussian soft ordinal + silent-trial weighting) at $(date) ==="
python3 -m src.train_v4_ssl_soft_loso77 --ssl-epochs 12 --epochs 12 --sigma 0.65

echo "=== [MegaEns #5 v1] Building interim MEGA-ENSEMBLE (LOSO-77 Bio+AU + Frozen 3D/Swin + v4) at $(date) ==="
python3 -m src.build_final_mega_ensemble

echo "=== [E2E LOSO-77] Starting TRUE END-TO-END RAW-VIDEO 77-Fold LOSO (3D_CNN + videoSwin, 5 ep, resumable) at $(date) ==="
python3 -m src.train_loso77_e2e_video --backbone both --epochs 5 --freeze-epochs 1 --head-lr 1.2e-4 --bb-lr 2.5e-5 --modality-dropout 0.15

echo "=== [MegaEns #5 FINAL] Rebuilding FINAL MEGA-ENSEMBLE including E2E 3D_CNN + videoSwin at $(date) ==="
python3 -m src.build_final_mega_ensemble

echo "=== ALL STAGES COMPLETE (1 through 11) at $(date) ==="
