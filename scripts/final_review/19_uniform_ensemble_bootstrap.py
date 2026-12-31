import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/insuper/CSER-Net")

OUT = (
    ROOT
    / "outputs/final_review/"
      "uniform_ensemble_bootstrap.json"
)

SEEDS = [1, 12, 42, 111, 2026]
N_BOOT = 10000
BOOT_SEED = 20261013


def pred_col(df):
    for c in [
        "prediction",
        "pred",
        "test_prediction",
        "y_pred",
    ]:
        if c in df.columns:
            return c

    raise RuntimeError(
        f"Prediction column not found: "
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
        "Label column not found"
    )


def bootstrap_gain(
    y,
    predictions,
    seed,
):
    y = np.asarray(y, dtype=float)

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    ensemble = predictions.mean(
        axis=1
    )

    mean_seed_abs_error = (
        np.abs(
            predictions
            - y[:, None]
        )
        .mean(axis=1)
    )

    ensemble_abs_error = np.abs(
        ensemble - y
    )

    sample_gain = (
        mean_seed_abs_error
        - ensemble_abs_error
    )

    observed = float(
        sample_gain.mean()
    )

    rng = np.random.default_rng(
        seed
    )

    boots = np.empty(
        N_BOOT,
        dtype=float,
    )

    n = len(y)

    for i in range(N_BOOT):
        idx = rng.integers(
            0,
            n,
            size=n,
        )

        boots[i] = float(
            sample_gain[idx].mean()
        )

    ci = np.quantile(
        boots,
        [0.025, 0.975],
    )

    return {
        "samples": int(n),
        "average_single_seed_mae": float(
            mean_seed_abs_error.mean()
        ),
        "uniform_ensemble_mae": float(
            ensemble_abs_error.mean()
        ),
        "mae_gain": observed,
        "relative_mae_reduction_pct": float(
            100
            * observed
            / mean_seed_abs_error.mean()
        ),
        "bootstrap_95_ci": [
            float(ci[0]),
            float(ci[1]),
        ],
        "bootstrap_probability_gain_gt_zero": float(
            np.mean(
                boots > 0
            )
        ),
    }


def english_dataset(dataset):
    merged = None

    for seed in SEEDS:
        path = (
            ROOT
            / "outputs/baseline_bert"
            / dataset
            / f"seed_{seed}"
            / "predictions.csv"
        )

        df = pd.read_csv(path)

        pc = pred_col(df)
        lc = label_col(df)

        temp = pd.DataFrame(
            {
                "id": df["id"].astype(str),
                "label": df[lc].astype(float),
                f"seed_{seed}": df[pc].astype(float),
            }
        )

        if merged is None:
            merged = temp
        else:
            merged = merged.merge(
                temp,
                on=[
                    "id",
                    "label",
                ],
                how="inner",
            )

    prediction_matrix = (
        merged[
            [
                f"seed_{s}"
                for s in SEEDS
            ]
        ]
        .to_numpy()
    )

    return bootstrap_gain(
        merged["label"].to_numpy(),
        prediction_matrix,
        BOOT_SEED,
    )


result = {
    "protocol": (
        "paired sample bootstrap comparing "
        "fixed uniform ensemble error against "
        "the per-sample mean error of independently "
        "trained seed models"
    ),
    "n_boot": N_BOOT,
    "bootstrap_seed": BOOT_SEED,
}


for dataset in [
    "mosi",
    "mosei",
]:
    result[dataset] = (
        english_dataset(dataset)
    )


chsims = pd.read_csv(
    ROOT
    / "outputs/chsims_oof/"
      "frozen_vision_test/"
      "predictions.csv"
)

prediction_matrix = chsims[
    [
        "vision_seed_1",
        "vision_seed_42",
        "vision_seed_2026",
    ]
].to_numpy()

result["chsims"] = bootstrap_gain(
    chsims["label"].to_numpy(),
    prediction_matrix,
    BOOT_SEED,
)


OUT.write_text(
    json.dumps(
        result,
        indent=2,
    )
)

print(json.dumps(result, indent=2))
print("SAVED:", OUT)

print(
    "IMPORTANT: this is a post-hoc "
    "fixed ensemble analysis. "
    "No ensemble weights were fitted."
)
