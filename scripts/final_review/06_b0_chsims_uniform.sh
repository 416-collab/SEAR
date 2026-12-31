#!/usr/bin/env bash
set -u
ROOT="${CSER_ROOT:-/home/insuper/CSER-Net}"; cd "$ROOT"
export HF_ENDPOINT=https://hf-mirror.com
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cser
TS=$(date +%Y%m%d_%H%M%S)
BK="outputs/baseline_bert/chsims_backup_$TS"; mkdir -p "$BK" logs/final_review
cp -r outputs/baseline_bert/chsims/. "$BK"/ 2>/dev/null
EPOCHS=40; PAT=10
run() {
  python scripts/train_chsims_b0.py --dataset chsims --seed "$1" --gpu "$2" --epochs $EPOCHS --patience $PAT \
    > "logs/final_review/b0_chsims_seed_$1.log" 2>&1
}
(run 1 0; run 42 0; run 2026 0) &
(run 12 1; run 111 1) &
wait
python scripts/summarize_chsims_b0.py 2>&1 | tee logs/final_review/b0_chsims_summary.log
grep -H -i "best.*epoch" logs/final_review/b0_chsims_seed_*.log | tail -20
echo "DONE. Old runs backed up in $BK"
