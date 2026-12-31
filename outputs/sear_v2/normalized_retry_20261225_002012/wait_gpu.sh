#!/bin/bash
set -e

cd "$HOME/CSER-Net"
OUT="$(cd "$(dirname "$0")" && pwd)"

echo "===== WAITING FOR GPU 0 ====="

while true; do

    FREE=$(nvidia-smi -i 0 \
        --query-gpu=memory.free \
        --format=csv,noheader,nounits | tr -d ' ')

    echo "$(date) | GPU 0 free: ${FREE} MiB"

    if [ "$FREE" -ge 20480 ]; then

        if ! pgrep -f '[p]ython.*train_normalized.py' >/dev/null; then
            break
        fi

    fi

    sleep 60
done

echo "===== GPU AVAILABLE ====="
echo "===== STARTING MODEL TRAINING ====="

CUDA_VISIBLE_DEVICES=0 python -u \
    "$OUT/train_normalized.py" \
    > "$OUT/run.log" 2>&1

echo "===== TRAINING COMPLETE ====="
