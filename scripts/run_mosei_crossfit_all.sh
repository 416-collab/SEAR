#!/usr/bin/env bash

set -euo pipefail

cd /home/insuper/CSER-Net

mkdir -p logs/mosei_crossfit

run_fold () {
    FOLD=$1
    GPU=$2

    python scripts/run_mosei_crossfit_fold.py \
        --fold "$FOLD" \
        --gpu "$GPU" \
        > "logs/mosei_crossfit/fold_${FOLD}.log" 2>&1
}

(run_fold 0 0) &
P0=$!

(run_fold 1 1) &
P1=$!

wait "$P0" "$P1"

(run_fold 2 0) &
P2=$!

(run_fold 3 1) &
P3=$!

wait "$P2" "$P3"

run_fold 4 0

echo "ALL CROSSFIT FOLDS COMPLETE"
