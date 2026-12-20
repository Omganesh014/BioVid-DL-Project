#!/usr/bin/env bash
cd ~/BIOVID-OM
LOG="outputs/server_rtx6000_full/train_all.log"
TEST_NPZ="outputs/server_rtx6000_full/logs/vivit_full_test_outputs.npz"
HIST_CSV="outputs/server_rtx6000_full/logs/vivit_history.csv"
while true; do
    if [ -f "$TEST_NPZ" ] && [ -f "$HIST_CSV" ] && grep -q "\[TEST vivit::full\]" "$LOG"; then
        sleep 3
        PID=$(cat outputs/server_rtx6000_full/train.pid 2>/dev/null || true)
        if [ -n "$PID" ]; then
            pkill -TERM -P "$PID" 2>/dev/null || true
            kill -TERM "$PID" 2>/dev/null || true
            sleep 2
            pkill -9 -f "[r]un_full_pipeline" 2>/dev/null || true
        fi
        echo "" >> "$LOG"
        echo "=== PAUSED CLEANLY AFTER VIVIT COMPLETION ($(date)) ===" >> "$LOG"
        exit 0
    fi
    sleep 15
done
