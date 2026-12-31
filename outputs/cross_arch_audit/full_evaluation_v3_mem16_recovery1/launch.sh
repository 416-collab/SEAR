#!/usr/bin/env bash

set -eo pipefail

cd "$HOME/CSER-Net"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cser

unset PYTHONOPTIMIZE

export MMSA_ROOT="$HOME/CSER_DATA/authoritative/MMSA"
export MMSA_DEPS="$HOME/CSER_DATA/mmsa_deps_1RU1ta"
export PYTHONPATH="$MMSA_DEPS:$MMSA_ROOT/src:$PWD"

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GIT_PAGER=cat
export GIT_OPTIONAL_LOCKS=0

DEST="outputs/cross_arch_audit/full_evaluation_v3_mem16_recovery1"

exec 9>"$DEST/.execution.lock"

flock -n 9 || {
    echo "HOLD: Evaluation already active."
    exit 1
}

if pgrep -af '[p]ython.*train_review_verified.py.*--train'; then
    echo "HOLD: Training process detected."
    exit 1
fi

(cd "$DEST" && sha256sum -c executable_files.sha256)

MODE="${1:-verify}"

case "$MODE" in

    verify)

        CUDA_VISIBLE_DEVICES="" \
        python -B -u "$DEST/full_runner.py" check \
            2>&1 | tee -a "$DEST/checks.log"

        python -B -u "$DEST/full_runner.py" verify \
            2>&1 | tee -a "$DEST/verification.log"

        echo "VALIDATION VERIFICATION COMPLETE"
        echo "TEST NOT STARTED"
        ;;

    test)

        test -f "$DEST/executable_lock.json"

        read -r -p \
        "Type APPROVE_TEST to proceed: " approval </dev/tty

        if [ "$approval" != "APPROVE_TEST" ]; then
            echo "TEST NOT STARTED"
            exit 0
        fi

        if [ ! -f "$DEST/inference_complete.json" ]; then

            python -B -u "$DEST/full_runner.py" \
                test APPROVED_SEAR_FULL_TEST \
                2>&1 | tee -a "$DEST/test.log"

        fi

        (cd "$DEST" && sha256sum -c executable_files.sha256)

        CUDA_VISIBLE_DEVICES="" \
        python -B -u "$DEST/full_runner.py" stats \
            2>&1 | tee -a "$DEST/statistics.log"
        ;;

    *)

        echo "Use verify or test."
        exit 1
        ;;

esac

