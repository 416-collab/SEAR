from pathlib import Path

import numpy as np
import pandas as pd

from paper_numbers_helpers import (
    ROOT,
    aggregate_metrics,
    sims_metrics,
    standard_metrics,
)


SEEDS = [1, 12, 42, 111, 2026]


def english_dataset(dataset):
    predictions = []
    labels = None
    ids = None
    per_seed = {}

    for seed in SEEDS:
        p = (
            ROOT
            / "outputs/baseline_bert"
            / dataset
            / f"seed_{seed}"
            / "predictions.csv"
        )

        df = pd.read_csv(p)

        pred_col = None

        for c in [
            "prediction",
            "pred",
            "test_prediction",
            "y_pred",
        ]:
            if c in df.columns:
                pred_col = c
                break

        if pred_col is None:
            raise RuntimeError(
                f"No prediction column: {p}"
            )

        y = df["label"].to_numpy(float)
        pred = df[pred_col].to_numpy(float)

        if labels is None:
            labels = y
            ids = df["id"].astype(str).tolist()
        else:
            if not np.allclose(labels, y):
                raise RuntimeError(
                    f"Label mismatch: {dataset} seed {seed}"
                )

            if ids != df["id"].astype(str).tolist():
                raise RuntimeError(
                    f"ID mismatch: {dataset} seed {seed}"
                )

        predictions.append(pred)

        per_seed[str(seed)] = standard_metrics(
            y,
            pred,
        )

    matrix = np.column_stack(predictions)

    ensemble = matrix.mean(axis=1)

    return {
        "samples": int(len(labels)),
        "seeds": SEEDS,
        "primary_independent_seed_metrics": per_seed,
        "primary_mean_std": aggregate_metrics(
            list(per_seed.values())
        ),
        "posthoc_fixed_uniform_ensemble_supplementary":
            standard_metrics(
                labels,
                ensemble,
            ),
        "ensemble_note": (
            "Post-hoc fixed equal-weight seed ensemble. "
            "No ensemble weights were fitted. "
            "Do not replace the primary mean±SD table."
        ),
    }


def chsims_dataset():
    p = (
        ROOT
        / "outputs/chsims_oof"
        / "frozen_vision_test"
        / "predictions.csv"
    )

    df = pd.read_csv(p)

    y = df["label"].to_numpy(float)

    base = sims_metrics(
        y,
        df["base_prediction"].to_numpy(float),
    )

    seeds = [1, 42, 2026]

    per_seed = {}

    preds = []

    for seed in seeds:
        pred = df[
            f"vision_seed_{seed}"
        ].to_numpy(float)

        preds.append(pred)

        per_seed[str(seed)] = sims_metrics(
            y,
            pred,
        )

    ensemble = np.column_stack(preds).mean(axis=1)

    return {
        "samples": int(len(y)),
        "official_base": base,
        "residual_seeds": seeds,
        "primary_residual_seed_metrics": per_seed,
        "primary_residual_mean_std": aggregate_metrics(
            list(per_seed.values())
        ),
        "posthoc_fixed_uniform_ensemble_supplementary":
            sims_metrics(
                y,
                ensemble,
            ),
        "ensemble_note": (
            "Supplementary only. "
            "The fixed ensemble is not promoted "
            "as the primary CH-SIMS estimator."
        ),
    }


def build_predictive():
    return {
        "CMU_MOSI": english_dataset("mosi"),
        "CMU_MOSEI": english_dataset("mosei"),
        "CH_SIMS": chsims_dataset(),
    }
