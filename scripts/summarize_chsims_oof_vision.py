import json
from pathlib import Path

import numpy as np


ROOT = Path(
    "/home/insuper/CSER-Net"
)

SEEDS = [
    1,
    42,
    2026
]

rows = []

for seed in SEEDS:
    path = (
        ROOT
        / "outputs/chsims_oof/selective_vision"
        / f"seed_{seed}"
        / "metrics.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    rows.append(
        json.loads(
            path.read_text()
        )
    )


gains = np.asarray(
    [
        row[
            "validation"
        ][
            "mae_gain"
        ]
        for row in rows
    ],
    dtype=float
)

vision_mae = np.asarray(
    [
        row[
            "validation"
        ][
            "mae"
        ]
        for row in rows
    ],
    dtype=float
)

base_mae = np.asarray(
    [
        row[
            "validation"
        ][
            "base_mae"
        ]
        for row in rows
    ],
    dtype=float
)

null_diff = [
    row[
        "null_invariance"
    ][
        "after_training_max_abs_diff"
    ]
    for row in rows
]

mean_gain = float(
    gains.mean()
)

std_gain = float(
    gains.std(
        ddof=1
    )
)

wins = int(
    np.sum(
        gains > 0
    )
)

null_pass = all(
    value == 0.0
    for value in null_diff
)

retention_pass = (
    mean_gain >= 0.001
    and wins >= 2
    and null_pass
)

summary = {
    "dataset": "chsims",
    "stage": (
        "clean_oof_selective_vision"
    ),
    "seeds": SEEDS,
    "test_touched": False,
    "predeclared_retention_rule": {
        "mean_validation_mae_gain_at_least": (
            0.001
        ),
        "minimum_winning_seeds": (
            "2_of_3"
        ),
        "exact_null_invariance_required": (
            True
        )
    },
    "per_seed": {
        str(
            seed
        ): {
            "best_epoch": rows[
                i
            ][
                "best_epoch"
            ],
            "base_mae": float(
                base_mae[
                    i
                ]
            ),
            "vision_mae": float(
                vision_mae[
                    i
                ]
            ),
            "mae_gain": float(
                gains[
                    i
                ]
            ),
            "corr": rows[
                i
            ][
                "validation"
            ][
                "corr"
            ],
            "acc2_nonzero": rows[
                i
            ][
                "validation"
            ][
                "acc2_nonzero"
            ],
            "mean_abs_correction": rows[
                i
            ][
                "validation"
            ][
                "mean_abs_correction"
            ],
            "mean_vision_weight": rows[
                i
            ][
                "validation"
            ][
                "mean_vision_weight"
            ],
            "correction_scale": rows[
                i
            ][
                "correction_scale"
            ],
            "null_diff": (
                null_diff[
                    i
                ]
            )
        }
        for i, seed
        in enumerate(
            SEEDS
        )
    },
    "aggregate": {
        "base_mae": float(
            base_mae.mean()
        ),
        "vision_mae_mean": float(
            vision_mae.mean()
        ),
        "vision_mae_std": float(
            vision_mae.std(
                ddof=1
            )
        ),
        "mae_gain_mean": (
            mean_gain
        ),
        "mae_gain_std": (
            std_gain
        ),
        "winning_seeds": wins,
        "null_invariance_pass": (
            null_pass
        )
    },
    "decision": (
        "RETAIN_SELECTIVE_VISION"
        if retention_pass
        else "REJECT_SELECTIVE_VISION"
    )
}


out = (
    ROOT
    / "outputs/chsims_oof/selective_vision"
    / "three_seed_validation_summary.json"
)

out.write_text(
    json.dumps(
        summary,
        indent=2
    )
)


print(
    "CH-SIMS SELECTIVE VISION "
    "VALIDATION-ONLY DECISION"
)

print(
    json.dumps(
        summary,
        indent=2
    )
)

print()
print(
    "OUTPUT:",
    out
)

print()
print(
    "TEST SPLIT REMAINS UNTOUCHED"
)
