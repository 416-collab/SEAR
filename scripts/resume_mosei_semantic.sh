#!/usr/bin/env bash

set -euo pipefail

cd /home/insuper/CSER-Net

mkdir -p logs/mosei_semantic

complete () {
    [ -f "outputs/mosei_semantic_explanations/seed_$1/summary.json" ]
}

run_seed () {
    SEED=$1
    GPU=$2

    if complete "$SEED"; then
        echo "SEED $SEED already COMPLETE — skipping"
        return
    fi

    echo "========================================"
    echo "RUNNING MOSEI SEMANTIC SEED $SEED GPU $GPU"
    echo "========================================"

    python scripts/evaluate_mosei_semantic_seed.py \
        --seed "$SEED" \
        --gpu "$GPU" \
        --variant-batch-size 96 \
        > "logs/mosei_semantic/seed_${SEED}.log" 2>&1

    echo "SEED $SEED COMPLETE"
}


if ! complete 1; then
    run_seed 1 0 &
    P1=$!
else
    P1=""
fi

if ! complete 12; then
    run_seed 12 1 &
    P2=$!
else
    P2=""
fi

[ -z "$P1" ] || wait "$P1"
[ -z "$P2" ] || wait "$P2"


if ! complete 42; then
    run_seed 42 0 &
    P3=$!
else
    P3=""
fi

if ! complete 111; then
    run_seed 111 1 &
    P4=$!
else
    P4=""
fi

[ -z "$P3" ] || wait "$P3"
[ -z "$P4" ] || wait "$P4"


if ! complete 2026; then
    run_seed 2026 0
fi


echo
echo "========================================"
echo "FINAL STATUS"
echo "========================================"

for s in 1 12 42 111 2026
do
    if complete "$s"; then
        echo "SEED $s : COMPLETE"
    else
        echo "SEED $s : MISSING"
    fi
done
