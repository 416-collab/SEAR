import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path("/home/insuper/CSER-Net")

PRED_PATH = (
    ROOT
    / "outputs/chsims_oof/"
      "frozen_vision_test/"
      "predictions.csv"
)

OUT_PATH = (
    ROOT
    / "outputs/final_audit/"
      "official_chsims_metrics.json"
)

SEEDS = [1, 42, 2026]


rows = list(
    csv.DictReader(
        PRED_PATH.open(
            encoding="utf-8"
        )
    )
)

labels = np.asarray(
    [
        float(r["label"])
        for r in rows
    ],
    dtype=float
)


def sims_metrics(pred):
    # Exact MMSA SIMS regression convention:
    # clip to [-1, 1]
    y = np.clip(
        labels,
        -1.0,
        1.0
    )

    p = np.clip(
        np.asarray(
            pred,
            dtype=float
        ),
        -1.0,
        1.0
    )

    # Official binary:
    # [-1, 0] vs (0, 1]
    y2 = (
        y > 0
    ).astype(int)

    p2 = (
        p > 0
    ).astype(int)

    mae = float(
        np.mean(
            np.abs(
                p - y
            )
        )
    )

    corr = float(
        np.corrcoef(
            p,
            y
        )[0, 1]
    )

    acc2 = float(
        accuracy_score(
            y2,
            p2
        )
    )

    f1 = float(
        f1_score(
            y2,
            p2,
            average="weighted"
        )
    )

    # Official Acc3
    bins3 = [
        -1.01,
        -0.1,
        0.1,
        1.01
    ]

    y3 = np.digitize(
        y,
        bins3[1:-1],
        right=True
    )

    p3 = np.digitize(
        p,
        bins3[1:-1],
        right=True
    )

    acc3 = float(
        accuracy_score(
            y3,
            p3
        )
    )

    # Official Acc5
    bins5 = [
        -1.01,
        -0.7,
        -0.1,
        0.1,
        0.7,
        1.01
    ]

    y5 = np.digitize(
        y,
        bins5[1:-1],
        right=True
    )

    p5 = np.digitize(
        p,
        bins5[1:-1],
        right=True
    )

    acc5 = float(
        accuracy_score(
            y5,
            p5
        )
    )

    raw = np.asarray(
        pred,
        dtype=float
    )

    return {
        "MAE": mae,
        "Corr": corr,
        "Acc2": acc2,
        "F1": f1,
        "Acc3": acc3,
        "Acc5": acc5,
        "pred_min_raw": float(
            raw.min()
        ),
        "pred_max_raw": float(
            raw.max()
        ),
        "n_predictions_clipped": int(
            np.sum(
                (raw < -1.0)
                |
                (raw > 1.0)
            )
        )
    }


result = {
    "dataset": "CH-SIMS",
    "protocol": (
        "official MMSA "
        "__eval_sims_regression"
    ),
    "samples": len(
        rows
    ),
    "base": sims_metrics(
        [
            float(
                r["base_prediction"]
            )
            for r in rows
        ]
    ),
    "seeds": {}
}


for seed in SEEDS:
    result[
        "seeds"
    ][
        str(seed)
    ] = sims_metrics(
        [
            float(
                r[
                    f"vision_seed_{seed}"
                ]
            )
            for r in rows
        ]
    )


metrics = [
    "MAE",
    "Corr",
    "Acc2",
    "F1",
    "Acc3",
    "Acc5"
]

aggregate = {}

for metric in metrics:
    values = np.asarray(
        [
            result[
                "seeds"
            ][
                str(seed)
            ][
                metric
            ]
            for seed in SEEDS
        ],
        dtype=float
    )

    aggregate[
        metric
    ] = {
        "mean": float(
            values.mean()
        ),
        "std": float(
            values.std(
                ddof=1
            )
        )
    }


result[
    "aggregate_3_seed"
] = aggregate

OUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUT_PATH.write_text(
    json.dumps(
        result,
        indent=2
    )
)

print(
    "OFFICIAL CH-SIMS METRIC AUDIT"
)

print(
    json.dumps(
        result,
        indent=2
    )
)

print()
print(
    "OUTPUT:",
    OUT_PATH
)

print(
    "NO MODEL TRAINING OR "
    "MODEL SELECTION WAS PERFORMED."
)
