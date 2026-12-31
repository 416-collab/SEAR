#!/usr/bin/env bash

set -euo pipefail

cd /home/insuper/CSER-Net

mkdir -p \
logs/chsims_oof/selective_vision


run_seed () {
    SEED=$1
    GPU=$2

    OUT="outputs/chsims_oof/selective_vision/seed_${SEED}/metrics.json"

    if [ -f "$OUT" ]; then
        echo "SEED $SEED COMPLETE — SKIP"
        return
    fi

    echo "========================================"
    echo "SELECTIVE VISION SEED $SEED GPU $GPU"
    echo "========================================"

    python scripts/train_chsims_oof_vision_residual.py \
        --seed "$SEED" \
        --gpu "$GPU" \
        --epochs 100 \
        --patience 12 \
        --batch-size 64 \
        --lr 1e-3 \
        --weight-decay 1e-4 \
        > "logs/chsims_oof/selective_vision/seed_${SEED}.log" 2>&1

    echo "SEED $SEED COMPLETE"
}


(run_seed 1 0) &
P1=$!

(run_seed 42 1) &
P2=$!

wait "$P1" "$P2"


run_seed 2026 0


echo
echo "========================================"
echo "SELECTIVE VISION STATUS"
echo "========================================"

for s in 1 42 2026
do
    if [ -f "outputs/chsims_oof/selective_vision/seed_${s}/metrics.json" ]; then
        echo "SEED $s : COMPLETE"
    else
        echo "SEED $s : MISSING"
    fi
done
