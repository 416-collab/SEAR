#!/bin/bash
set -euo pipefail

cd "$HOME/CSER-Net"

OUT="$(cd "$(dirname "$0")" && pwd)"

exec 9>outputs/final_review/.final_missing.lock

flock -n 9 || {
    echo "STOP: Final experiment already running"
    exit 1
}

echo "===== WAITING FOR GPU 0 ====="

while true; do

    FREE=$(nvidia-smi -i 0 \
        --query-gpu=memory.free \
        --format=csv,noheader,nounits | tr -d ' ')

    echo "$(date) | GPU 0 free: $FREE MiB"

    if [[ "$FREE" =~ ^[0-9]+$ ]] && \
       [[ "$FREE" -ge 20480 ]] && \
       ! pgrep -u "$(id -u)" \
       -f '[p]ython.*(run_missing|run_pack|run_mosei_ig|train_[^ ]*)\.py' \
       >/dev/null; then

        break
    fi

    sleep 60

done

echo "===== FROZEN PREDICTOR INFERENCE STARTED ====="

CUDA_VISIBLE_DEVICES=0 \
OMP_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 \
python -u "$OUT/run_missing.py"

echo "===== QUEUE COMPLETE ====="

