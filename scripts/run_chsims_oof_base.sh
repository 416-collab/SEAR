#!/usr/bin/env bash

set -euo pipefail

cd /home/insuper/CSER-Net

mkdir -p \
logs/chsims_oof \
outputs/chsims_oof/base_seed_42


run_fold () {
    FOLD=$1
    GPU=$2

    OUT="outputs/chsims_oof/base_seed_42/fold_${FOLD}.npz"

    if [ -f "$OUT" ]; then
        echo "FOLD $FOLD already COMPLETE — SKIP"
        return
    fi

    echo "========================================"
    echo "RUNNING OOF FOLD $FOLD GPU $GPU"
    echo "========================================"

    python scripts/build_chsims_oof_base.py \
        --fold "$FOLD" \
        --gpu "$GPU" \
        --batch-size 16 \
        --max-epochs 40 \
        --patience 5 \
        > "logs/chsims_oof/fold_${FOLD}.log" 2>&1

    echo "FOLD $FOLD COMPLETE"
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


echo
echo "========================================"
echo "FINALIZING CLEAN OOF BASE"
echo "========================================"

python scripts/build_chsims_oof_base.py \
    --finalize \
    --gpu 0 \
    --batch-size 16 \
    | tee logs/chsims_oof/finalize.log


echo
echo "========================================"
echo "OOF STATUS"
echo "========================================"

for f in 0 1 2 3 4
do
    if [ -f "outputs/chsims_oof/base_seed_42/fold_${f}.npz" ]; then
        echo "FOLD $f : COMPLETE"
    else
        echo "FOLD $f : MISSING"
    fi
done
