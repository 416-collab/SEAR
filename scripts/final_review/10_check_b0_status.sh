#!/usr/bin/env bash
set -u
cd /home/insuper/CSER-Net
OUT=logs/final_review/b0_status.txt
{
echo "===== B0 UNIFORM RUN STATUS ====="
echo "== candidate roots =="
for root in outputs/final_review/b0_uniform \
            outputs/final_review/b0_backbones \
            outputs/chsims_b0_uniform \
            outputs/b0_chsims_uniform \
            outputs/final_review/b0; do
    if [ -d "$root" ]; then
        echo "FOUND DIR: $root"
        find "$root" -maxdepth 3 -type d | sort
        echo "---- artifacts ----"
        find "$root" -type f \( -name "*.pt" -o -name "*.json" \) | sort
    fi
done
echo
echo "== any chsims qvr caches outside base_seed_42 =="
find outputs -path "*chsims*" -name "*.pt" | grep -v "seed_1.pt\|seed_42.pt\|seed_2026.pt" | sort || true
echo
echo "DONE"
} | tee "$OUT"
