#!/usr/bin/env bash

set -euo pipefail

cd /home/insuper/CSER-Net

mkdir -p logs/mosei_semantic

run_seed () {
    SEED=$1
    GPU=$2

    echo "========================================"
    echo "MOSEI SEMANTIC SEED $SEED GPU $GPU"
    echo "========================================"

    python scripts/evaluate_mosei_semantic_seed.py \
        --seed "$SEED" \
        --gpu "$GPU" \
        --variant-batch-size 96 \
        > "logs/mosei_semantic/seed_${SEED}.log" 2>&1
}


(run_seed 1 0) &
P1=$!

(run_seed 12 1) &
P2=$!

wait "$P1" "$P2"


(run_seed 42 0) &
P3=$!

(run_seed 111 1) &
P4=$!

wait "$P3" "$P4"


run_seed 2026 0


echo
echo "ALL MOSEI SEMANTIC SEEDS COMPLETE"
