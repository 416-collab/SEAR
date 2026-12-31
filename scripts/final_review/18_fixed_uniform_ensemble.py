import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
)


ROOT = Path("/home/insuper/CSER-Net")
SEEDS = [1, 12, 42, 111, 2026]

OUT = (
    ROOT
    / "outputs/final_review/"
      "fixed_uniform_ensemble.json"
)


def corr(y, p):
    if (
        np.std(y) < 1e-12
        or np.std(p) < 1e-12
    ):
        return 0.0

    return float(
        np.corrcoef(y, p)[0, 1]
    )


def prediction_col(df):
    preferred = [
        "prediction",
        "pred",
        "test_prediction",
        "y_pred",
    ]

    for c in preferred:
        if c in df.columns:
            return c

    excluded = {
        "id",
        "label",
        "target",
        "ground_truth",
        "y_true",
    }

    numeric = [
        c
        for c in df.columns
        if (
            c not in excluded
            and pd.api.types.is_numeric_dtype(
                df[c]
            )
        )
    ]

    if len(numeric) == 1:
        return numeric[0]

    raise RuntimeError(
        f"Cannot identify prediction column: "
        f"{list(df.columns)}"
    )


def label_col(df):
    for c in [
        "label",
        "target",
        "ground_truth",
        "y_true",
    ]:
        if c in df.columns:
            return c

    raise RuntimeError(
        "Cannot find label column"
    )


def standard_metrics(y, p):
    y = np.asarray(
        y,
        dtype=float,
    )

    p = np.asarray(
        p,
        dtype=float,
    )

    nonzero = y != 0

    yt = (
        y[nonzero] > 0
    ).astype(int)

    yp = (
        p[nonzero] > 0
    ).astype(int)

    return {
        "MAE": float(
            np.mean(
                np.abs(y - p)
            )
        ),
        "Corr": corr(y, p),
        "Acc2_nonzero": float(
            accuracy_score(
                yt,
                yp,
            )
        ),
        "F1_nonzero": float(
            f1_score(
                yt,
                yp,
                average="weighted",
                zero_division=0,
            )
        ),
    }


def sims_metrics(y, p):
    y = np.clip(
        np.asarray(y, float),
        -1,
        1,
    )

    p = np.clip(
        np.asarray(p, float),
        -1,
        1,
    )

    yt = (
        y > 0
    ).astype(int)

    yp = (
        p > 0
    ).astype(int)

    bins3 = np.asarray(
        [-1.01, -0.1, 0.1, 1.01]
    )

    bins5 = np.asarray(
        [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
    )

    y3 = np.digitize(
        y,
        bins3,
        right=True,
    )

    p3 = np.digitize(
        p,
        bins3,
        right=True,
    )

    y5 = np.digitize(
        y,
        bins5,
        right=True,
    )

    p5 = np.digitize(
        p,
        bins5,
        right=True,
    )

    return {
        "MAE": float(
            np.mean(
                np.abs(y - p)
            )
        ),
        "Corr": corr(y, p),
        "Acc2": float(
            accuracy_score(
                yt,
                yp,
            )
        ),
        "F1": float(
            f1_score(
                yt,
                yp,
                average="weighted",
                zero_division=0,
            )
        ),
        "Acc3": float(
            accuracy_score(
                y3,
                p3,
            )
        ),
        "Acc5": float(
            accuracy_score(
                y5,
                p5,
            )
        ),
    }


def ensemble_dataset(dataset):
    frames = []

    for seed in SEEDS:
        path = (
            ROOT
            / "outputs/baseline_bert"
            / dataset
            / f"seed_{seed}"
            / "predictions.csv"
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        df = pd.read_csv(path)

        pred_col = prediction_col(df)
        lab_col = label_col(df)

        if "id" in df.columns:
            temp = df[
                ["id", lab_col, pred_col]
            ].copy()

            temp.columns = [
                "id",
                "label",
                f"seed_{seed}",
            ]

            frames.append(temp)
        else:
            temp = df[
                [lab_col, pred_col]
            ].copy()

            temp["row_id"] = np.arange(
                len(temp)
            )

            temp.columns = [
                "label",
                f"seed_{seed}",
                "id",
            ]

            temp = temp[
                [
                    "id",
                    "label",
                    f"seed_{seed}",
                ]
            ]

            frames.append(temp)

    merged = frames[0]

    for frame in frames[1:]:
        merged = merged.merge(
            frame,
            on="id",
            suffixes=("", "_new"),
        )

        if "label_new" in merged:
            if not np.allclose(
                merged["label"],
                merged["label_new"],
            ):
                raise RuntimeError(
                    f"{dataset}: labels disagree"
                )

            merged = merged.drop(
                columns=["label_new"]
            )

    columns = [
        f"seed_{s}"
        for s in SEEDS
    ]

    merged[
        "uniform_mean"
    ] = merged[
        columns
    ].mean(axis=1)

    return {
        "samples": len(merged),
        "seeds": SEEDS,
        "metrics": standard_metrics(
            merged["label"].to_numpy(),
            merged["uniform_mean"].to_numpy(),
        ),
    }


result = {
    "protocol": (
        "fixed uniform arithmetic mean; "
        "no fitted ensemble weights; "
        "no model selection"
    ),
    "status": (
        "post-hoc exploratory ensemble; "
        "does not replace frozen primary "
        "single-model protocol"
    ),
}


for dataset in [
    "mosi",
    "mosei",
]:
    try:
        result[dataset] = (
            ensemble_dataset(
                dataset
            )
        )
    except Exception as e:
        result[dataset] = {
            "error": repr(e)
        }


chsims_path = (
    ROOT
    / "outputs/chsims_oof/"
      "frozen_vision_test/"
      "predictions.csv"
)

if chsims_path.exists():
    df = pd.read_csv(
        chsims_path
    )

    required = [
        "label",
        "vision_seed_1",
        "vision_seed_42",
        "vision_seed_2026",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        result["chsims"] = {
            "error": (
                "missing columns "
                + str(missing)
            )
        }
    else:
        pred = df[
            [
                "vision_seed_1",
                "vision_seed_42",
                "vision_seed_2026",
            ]
        ].mean(axis=1).to_numpy()

        result["chsims"] = {
            "samples": len(df),
            "residual_seeds": [
                1,
                42,
                2026,
            ],
            "metrics": sims_metrics(
                df["label"].to_numpy(),
                pred,
            ),
        }


OUT.write_text(
    json.dumps(
        result,
        indent=2,
    )
)

print(json.dumps(result, indent=2))
print("SAVED:", OUT)
print(
    "NO ENSEMBLE WEIGHT OPTIMIZATION "
    "WAS PERFORMED."
)
