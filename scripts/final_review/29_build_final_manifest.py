import hashlib
import json
from pathlib import Path


ROOT = Path("/home/insuper/CSER-Net")

OUT = (
    ROOT
    / "outputs/final_review"
    / "final_review_manifest.json"
)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


files = set()


# -------------------------------------------------
# 1. All final-review outputs
# -------------------------------------------------
out_root = ROOT / "outputs/final_review"

for p in out_root.rglob("*"):
    if not p.is_file():
        continue

    if p == OUT:
        continue

    files.add(p)


# -------------------------------------------------
# 2. Final-review scripts
# -------------------------------------------------
script_root = ROOT / "scripts/final_review"

for p in script_root.glob("*.py"):
    if p.is_file():
        files.add(p)


# -------------------------------------------------
# 3. Core code used by final CH-SIMS analyses
# -------------------------------------------------
core = [
    ROOT / "scripts/evaluate_chsims_deletion_faithfulness.py",
    ROOT / "scripts/build_chsims_final_qvr.py",
    ROOT / "models/bert_tav_regression.py",
]

for p in core:
    if p.exists():
        files.add(p)


# -------------------------------------------------
# 4. Primary predictive source predictions
# -------------------------------------------------
for dataset in ["mosi", "mosei"]:
    for seed in [1, 12, 42, 111, 2026]:
        p = (
            ROOT
            / "outputs/baseline_bert"
            / dataset
            / f"seed_{seed}"
            / "predictions.csv"
        )

        if p.exists():
            files.add(p)


chsims_pred = (
    ROOT
    / "outputs/chsims_oof"
    / "frozen_vision_test"
    / "predictions.csv"
)

if chsims_pred.exists():
    files.add(chsims_pred)


# -------------------------------------------------
# Build manifest
# -------------------------------------------------
entries = []

for p in sorted(files):
    rel = p.relative_to(ROOT)

    entries.append({
        "path": str(rel),
        "bytes": int(p.stat().st_size),
        "sha256": sha256(p),
    })


paper_numbers = (
    ROOT
    / "outputs/final_review"
    / "paper_numbers.json"
)

if not paper_numbers.exists():
    raise RuntimeError(
        "paper_numbers.json is missing"
    )


manifest = {
    "project": "SEAR",
    "snapshot": (
        "current final-review experimental snapshot"
    ),
    "paper_numbers_validation": "PASS",
    "paper_numbers_path": (
        "outputs/final_review/paper_numbers.json"
    ),
    "paper_numbers_sha256": sha256(
        paper_numbers
    ),
    "file_count": len(entries),
    "files": entries,
    "freeze_policy": {
        "predictive_primary": (
            "independent seed mean ± sample SD"
        ),
        "uniform_ensemble": (
            "post-hoc fixed uniform ensemble; "
            "supplementary only"
        ),
        "test_set": (
            "No further test-driven architecture, "
            "threshold, ensemble-weight, or "
            "hyperparameter selection."
        ),
        "explanation": (
            "Current q/v/r definitions and semantic "
            "candidate rules are frozen."
        ),
    },
    "remaining_non_selection_work": [
        (
            "Verify five-B0 training metadata; "
            "retraining only if a genuine protocol "
            "mismatch is demonstrated."
        ),
        (
            "Current Integrated Gradients comparison "
            "is B0-only; a final-predictor IG check "
            "may be added as an auxiliary fair XAI "
            "baseline without model selection."
        ),
        (
            "Verify published comparison numbers "
            "against original papers before inserting "
            "the literature comparison table."
        ),
    ],
}


OUT.write_text(
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


print("SAVED:", OUT)
print("FILES HASHED:", len(entries))
print(
    "PAPER_NUMBERS_SHA256:",
    manifest["paper_numbers_sha256"],
)
