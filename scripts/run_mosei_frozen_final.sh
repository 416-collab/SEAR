#!/usr/bin/env bash

set -euo pipefail

cd /home/insuper/CSER-Net

mkdir -p logs/mosei_frozen

run_seed () {
    SEED=$1
    GPU=$2
    LOG="logs/mosei_frozen/seed_${SEED}.log"

    echo "====================================================" | tee "$LOG"
    echo "MOSEI FROZEN PIPELINE SEED $SEED GPU $GPU" | tee -a "$LOG"
    echo "====================================================" | tee -a "$LOG"

    python scripts/run_generic_evidence_stage.py \
        --dataset mosei \
        --seed "$SEED" \
        --stage counterfactual \
        --gpu "$GPU" \
        2>&1 | tee -a "$LOG"

    python scripts/run_generic_evidence_stage.py \
        --dataset mosei \
        --seed "$SEED" \
        --stage robust \
        --gpu "$GPU" \
        2>&1 | tee -a "$LOG"

    python scripts/run_generic_evidence_stage.py \
        --dataset mosei \
        --seed "$SEED" \
        --stage av \
        --gpu "$GPU" \
        2>&1 | tee -a "$LOG"

    python scripts/train_frozen_vision_transfer.py \
        --dataset mosei \
        --seed "$SEED" \
        --gpu "$GPU" \
        --batch-size 32 \
        --epochs 40 \
        --patience 8 \
        --lr 1e-4 \
        --weight-decay 1e-4 \
        2>&1 | tee -a "$LOG"
}


run_seed 42 0

(run_seed 1 0) &
P1=$!

(run_seed 12 1) &
P2=$!

wait "$P1" "$P2"

(run_seed 111 0) &
P3=$!

(run_seed 2026 1) &
P4=$!

wait "$P3" "$P4"

echo "ALL FIVE MOSEI FROZEN RUNS COMPLETE"
