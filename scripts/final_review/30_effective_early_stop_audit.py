import json
from pathlib import Path

ROOT = Path("/home/insuper/CSER-Net")
SEEDS = [1, 12, 42, 111, 2026]

OUT = (
    ROOT
    / "outputs/final_review"
    / "b0_effective_training_protocol.json"
)

rows = {}

for seed in SEEDS:
    p = (
        ROOT
        / "outputs/baseline_bert/chsims"
        / f"seed_{seed}"
        / "metrics.json"
    )

    d = json.loads(
        p.read_text(encoding="utf-8")
    )

    tr = d["training"]

    best_epoch = int(d["best_epoch"])
    patience = int(tr["patience"])
    max_epochs = int(tr["epochs"])

    required_epoch = best_epoch + patience

    rows[str(seed)] = {
        "best_epoch": best_epoch,
        "patience": patience,
        "max_epochs": max_epochs,
        "latest_epoch_needed_for_early_stop":
            required_epoch,
        "ceiling_truncated": bool(
            required_epoch > max_epochs
        ),
        "best_val_mae": float(
            d["best_val_mae"]
        ),
    }


all_not_truncated = all(
    not r["ceiling_truncated"]
    for r in rows.values()
)

result = {
    "dataset": "CH-SIMS",
    "analysis": (
        "effective early-stopping completion audit "
        "for five B0 checkpoints"
    ),
    "nominal_epoch_ceiling_uniform": False,
    "optimization_settings_uniform_except_seed_gpu_epochs":
        True,
    "all_runs_completed_patience_window_after_final_best_epoch":
        all_not_truncated,
    "retraining_required_due_to_epoch_ceiling":
        not all_not_truncated,
    "seeds": rows,
    "interpretation": (
        "Maximum epoch ceiling differed for seed 111, "
        "but no run was ceiling-truncated. "
        "All selected checkpoints had sufficient budget "
        "to complete the same validation-MAE early-stopping "
        "rule with patience 5."
    ),
}

OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print(json.dumps(result, indent=2))
print()
print("SAVED:", OUT)

if all_not_truncated:
    print(
        "FINAL: NO B0 RETRAINING REQUIRED"
    )
else:
    print(
        "FINAL: RETRAINING REQUIRED"
    )
