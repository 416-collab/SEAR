import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/insuper/CSER-Net")
BASE = ROOT / "outputs/mosei_crossfit"

FOLDS = [0, 1, 2, 3, 4]

bases = []
visions = []
labels_ref = None
ids_ref = None
validation_gains = []
test_gains = []

for fold in FOLDS:
    result = json.loads(
        (
            BASE
            / f"fold_{fold}"
            / "result.json"
        ).read_text()
    )

    data = np.load(
        BASE
        / f"fold_{fold}"
        / "test_predictions.npz"
    )

    ids = data["ids"].astype(str)
    labels = data["labels"].astype(float)
    base = data["base"].astype(float)
    vision = data["vision"].astype(float)

    if ids_ref is None:
        ids_ref = ids
        labels_ref = labels
    else:
        if not np.array_equal(
            ids_ref,
            ids
        ):
            raise RuntimeError(
                "Test ID mismatch across folds"
            )

        if not np.allclose(
            labels_ref,
            labels
        ):
            raise RuntimeError(
                "Test label mismatch across folds"
            )

    bases.append(base)
    visions.append(vision)

    validation_gains.append(
        float(
            result[
                "validation"
            ][
                "mae_gain"
            ]
        )
    )

    test_gains.append(
        float(
            result[
                "test"
            ][
                "mae_gain"
            ]
        )
    )

bases = np.stack(
    bases
)

visions = np.stack(
    visions
)

validation_gains = np.asarray(
    validation_gains,
    dtype=float
)

test_gains = np.asarray(
    test_gains,
    dtype=float
)

member_difference = (
    np.abs(
        labels_ref[None, :]
        - bases
    )
    - np.abs(
        labels_ref[None, :]
        - visions
    )
)

sample_average_gain = member_difference.mean(
    axis=0
)

member_mean_gain = float(
    member_difference.mean()
)

ensemble_base = bases.mean(
    axis=0
)

ensemble_vision = visions.mean(
    axis=0
)

ensemble_gain = float(
    np.mean(
        np.abs(
            labels_ref
            - ensemble_base
        )
    )
    - np.mean(
        np.abs(
            labels_ref
            - ensemble_vision
        )
    )
)

corrections = (
    visions
    - bases
)

pairwise_correlations = []

for i in range(
    len(
        FOLDS
    )
):
    for j in range(
        i + 1,
        len(
            FOLDS
        )
    ):
        x = corrections[
            i
        ]

        y = corrections[
            j
        ]

        if (
            np.std(
                x
            ) > 0
            and np.std(
                y
            ) > 0
        ):
            pairwise_correlations.append(
                float(
                    np.corrcoef(
                        x,
                        y
                    )[
                        0,
                        1
                    ]
                )
            )

positive = (
    corrections
    > 0
).sum(
    axis=0
)

negative = (
    corrections
    < 0
).sum(
    axis=0
)

majority_fraction = (
    np.maximum(
        positive,
        negative
    )
    / len(
        FOLDS
    )
)

all_same_direction = float(
    np.mean(
        (
            positive
            == len(
                FOLDS
            )
        )
        | (
            negative
            == len(
                FOLDS
            )
        )
    )
)

four_of_five_same_direction = float(
    np.mean(
        majority_fraction
        >= 0.8
    )
)

rng = np.random.default_rng(
    20261008
)

bootstrap = []

n = len(
    sample_average_gain
)

remaining = 20000

while remaining > 0:
    current = min(
        250,
        remaining
    )

    indices = rng.integers(
        0,
        n,
        size=(
            current,
            n
        )
    )

    bootstrap.extend(
        sample_average_gain[
            indices
        ].mean(
            axis=1
        ).tolist()
    )

    remaining -= current

bootstrap = np.asarray(
    bootstrap,
    dtype=float
)

ci_low = float(
    np.quantile(
        bootstrap,
        0.025
    )
)

ci_high = float(
    np.quantile(
        bootstrap,
        0.975
    )
)

probability_positive = float(
    np.mean(
        bootstrap
        > 0
    )
)

validation_test_gain_corr = float(
    np.corrcoef(
        validation_gains,
        test_gains
    )[
        0,
        1
    ]
)

fold_wins = int(
    np.sum(
        test_gains
        > 0
    )
)

if (
    ci_low > 0
    and fold_wins >= 4
    and ensemble_gain > 0
):
    decision = (
        "STRONG_CROSSFIT_SUPPORT"
    )

elif (
    ci_low > 0
    and fold_wins >= 4
):
    decision = (
        "MEMBER_LEVEL_SUPPORT_ENSEMBLE_UNSTABLE"
    )

elif (
    member_mean_gain > 0
    and fold_wins >= 4
):
    decision = (
        "PARTIAL_CROSSFIT_SUPPORT"
    )

else:
    decision = (
        "CROSSFIT_NOT_SUPPORTED"
    )

summary = {
    "test_samples": int(
        n
    ),
    "fold_validation_gains": (
        validation_gains.tolist()
    ),
    "fold_test_gains": (
        test_gains.tolist()
    ),
    "test_fold_wins": (
        fold_wins
    ),
    "mean_member_mae_gain": (
        member_mean_gain
    ),
    "ensemble_mae_gain": (
        ensemble_gain
    ),
    "ensemble_interaction_penalty": float(
        member_mean_gain
        - ensemble_gain
    ),
    "validation_test_gain_correlation": (
        validation_test_gain_corr
    ),
    "sample_level_member_bootstrap": {
        "replicates": 20000,
        "ci95": [
            ci_low,
            ci_high
        ],
        "probability_gain_gt_zero": (
            probability_positive
        ),
        "fraction_samples_positive_mean_gain": float(
            np.mean(
                sample_average_gain
                > 0
            )
        )
    },
    "correction_consistency": {
        "mean_pairwise_correlation": float(
            np.mean(
                pairwise_correlations
            )
        ),
        "min_pairwise_correlation": float(
            np.min(
                pairwise_correlations
            )
        ),
        "max_pairwise_correlation": float(
            np.max(
                pairwise_correlations
            )
        ),
        "all_5_same_direction_fraction": (
            all_same_direction
        ),
        "at_least_4_of_5_same_direction_fraction": (
            four_of_five_same_direction
        )
    },
    "decision": decision
}

output = (
    BASE
    / "final_crossfit_diagnosis.json"
)

output.write_text(
    json.dumps(
        summary,
        indent=2
    )
)

print(
    "FINAL MOSEI CROSSFIT DIAGNOSIS"
)

print(
    json.dumps(
        summary,
        indent=2
    )
)

print(
    "OUTPUT:",
    output
)
