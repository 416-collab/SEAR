import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics.sentiment import sentiment_metrics


BASE = (
    ROOT
    / "outputs/mosei_crossfit"
)

FOLDS = [
    0,
    1,
    2,
    3,
    4
]


results = []
ids_ref = None
labels_ref = None

base_predictions = []
vision_predictions = []


for fold in FOLDS:
    result = json.loads(
        (
            BASE
            / f"fold_{fold}"
            / "result.json"
        ).read_text()
    )

    results.append(
        result
    )

    data = np.load(
        BASE
        / f"fold_{fold}"
        / "test_predictions.npz"
    )

    ids = data[
        "ids"
    ].astype(
        str
    )

    labels = data[
        "labels"
    ].astype(
        float
    )

    if ids_ref is None:
        ids_ref = ids
        labels_ref = labels

    else:
        if not np.array_equal(
            ids_ref,
            ids
        ):
            raise RuntimeError(
                "Test ID order mismatch"
            )

        if not np.allclose(
            labels_ref,
            labels
        ):
            raise RuntimeError(
                "Test label mismatch"
            )

    base_predictions.append(
        data[
            "base"
        ].astype(
            float
        )
    )

    vision_predictions.append(
        data[
            "vision"
        ].astype(
            float
        )
    )


base_predictions = np.stack(
    base_predictions
)

vision_predictions = np.stack(
    vision_predictions
)


base_ensemble = base_predictions.mean(
    axis=0
)

vision_ensemble = vision_predictions.mean(
    axis=0
)


base_metrics = sentiment_metrics(
    labels_ref,
    base_ensemble
)

vision_metrics = sentiment_metrics(
    labels_ref,
    vision_ensemble
)


gain = (
    base_metrics[
        "mae"
    ]
    - vision_metrics[
        "mae"
    ]
)


fold_test_gains = np.asarray(
    [
        item[
            "test"
        ][
            "mae_gain"
        ]
        for item in results
    ],
    dtype=float
)


fold_valid_gains = np.asarray(
    [
        item[
            "validation"
        ][
            "mae_gain"
        ]
        for item in results
    ],
    dtype=float
)


difference = (
    np.abs(
        labels_ref
        - base_ensemble
    )
    - np.abs(
        labels_ref
        - vision_ensemble
    )
)


rng = np.random.default_rng(
    20261008
)

bootstrap = []

n = len(
    difference
)

remaining = 10000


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
        difference[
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


test_wins = int(
    np.sum(
        fold_test_gains > 0
    )
)


valid_wins = int(
    np.sum(
        fold_valid_gains > 0
    )
)


if (
    gain > 0
    and test_wins >= 4
    and ci_low > 0
):
    status = "STRONG_CROSSFIT_PASS"

elif (
    gain > 0
    and test_wins >= 3
):
    status = "PARTIAL_CROSSFIT_SUPPORT"

else:
    status = "CROSSFIT_FAIL"


summary = {
    "protocol": (
        "five_fold_video_grouped_crossfit_calibration_ensemble"
    ),
    "architecture_changed": False,
    "test_samples": int(
        n
    ),
    "baseline_ensemble": (
        base_metrics
    ),
    "vision_ensemble": (
        vision_metrics
    ),
    "ensemble_mae_gain": float(
        gain
    ),
    "fold_validation_gains": (
        fold_valid_gains.tolist()
    ),
    "fold_test_gains": (
        fold_test_gains.tolist()
    ),
    "validation_wins": (
        valid_wins
    ),
    "test_wins": (
        test_wins
    ),
    "mean_fold_test_gain": float(
        fold_test_gains.mean()
    ),
    "std_fold_test_gain": float(
        fold_test_gains.std(
            ddof=1
        )
    ),
    "paired_sample_bootstrap": {
        "replicates": 10000,
        "mae_gain_ci95": [
            ci_low,
            ci_high
        ],
        "probability_gain_gt_zero": float(
            np.mean(
                bootstrap > 0
            )
        )
    },
    "decision": status
}


out = (
    BASE
    / "crossfit_summary.json"
)


out.write_text(
    json.dumps(
        summary,
        indent=2
    )
)


print(
    "MOSEI CROSSFIT ROBUSTNESS SUMMARY"
)

print(
    json.dumps(
        summary,
        indent=2
    )
)

print(
    "OUTPUT:",
    out
)
