#!/usr/bin/env bash
set -u
ROOT="${CSER_ROOT:-/home/insuper/CSER-Net}"; cd "$ROOT/scripts/final_review"
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null && conda activate cser
mkdir -p "$ROOT/logs/final_review"; L="$ROOT/logs/final_review/stage_a.log"; : > "$L"
for s in 00_inspect_schema 01_chsims_paired_bootstrap 03_saturation_and_stability 04_eligibility_bias 05_mosei_vision_story 07_final_manifest; do
  echo "######## $s" | tee -a "$L"
  python "$s.py" 2>&1 | tee -a "$L"
done
echo "SEND BACK: $L and $ROOT/logs/final_review/schema.txt"
