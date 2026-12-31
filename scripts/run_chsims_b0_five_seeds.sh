#!/usr/bin/env bash

set -euo pipefail

cd /home/insuper/CSER-Net

mkdir -p logs/chsims_b0


run_seed () {
    SEED=$1
    GPU=$2

    OUT="outputs/baseline_bert/chsims/seed_${SEED}/metrics.json"

    if [ -f "$OUT" ]; then
        echo "SEED $SEED already COMPLETE — SKIP"
        return
    fi

    echo "========================================"
    echo "CH-SIMS B0 SEED $SEED GPU $GPU"
    echo "========================================"

    python scripts/train_chsims_b0.py \
        --dataset chsims \
        --seed "$SEED" \
        --gpu "$GPU" \
        --batch-size 16 \
        --epochs 20 \
        --patience 5 \
        --bert-lr 2e-5 \
        --head-lr 1e-4 \
        --weight-decay 1e-4 \
        --dropout 0.3 \
        > "logs/chsims_b0/seed_${SEED}.log" 2>&1

    echo "SEED $SEED COMPLETE"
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
echo "========================================"
echo "CH-SIMS B0 FIVE-SEED STATUS"
echo "========================================"

for s in 1 12 42 111 2026
do
    if [ -f "outputs/baseline_bert/chsims/seed_${s}/metrics.json" ]; then
        echo "SEED $s : COMPLETE"
    else
        echo "SEED $s : MISSING"
    fi
done
