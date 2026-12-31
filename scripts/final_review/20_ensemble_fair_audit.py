import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path("/home/insuper/CSER-Net")

OUT = (
    ROOT
    / "outputs/final_review/"
      "ensemble_fair_audit.json"
)

SEEDS = [1, 12, 42, 111, 2026]

N_BOOT = 10000
RNG_SEED = 20261013


def corr(y, p):
    if np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return 0.0

    return float(
        np.corrcoef(y, p)[0, 1]
    )


def standard_metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)

    nz = y != 0

    yt = (y[nz] > 0).astype(int)
    yp = (p[nz] > 0).astype(int)

    return {
        "MAE": float(
            np.mean(np.abs(y - p))
        ),
        "Corr": corr(y, p),
        "Acc2_nonzero": float(
            accuracy_score(yt, yp)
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

    yt = (y > 0).astype(int)
    yp = (p > 0).astype(int)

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
            np.mean(np.abs(y - p))
        ),
        "Corr": corr(y, p),
        "Acc2": float(
            accuracy_score(yt, yp)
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
            accuracy_score(y3, p3)
        ),
        "Acc5": float(
            accuracy_score(y5, p5)
        ),
    }


def prediction_column(df):
    for c in [
        "prediction",
        "pred",
        "test_prediction",
        "y_pred",
    ]:
        if c in df.columns:
            return c

    raise RuntimeError(
        f"Prediction column missing: {list(df.columns)}"
    )


def validation_mae(seed_dir):
    candidates = [
        seed_dir / "metrics.json",
        seed_dir / "summary.json",
    ]

    for path in candidates:
        if not path.exists():
            continue

        obj = json.loads(path.read_text())

        paths = [
            ("validation", "mae"),
            ("valid", "mae"),
            ("val", "mae"),
            ("validation_metrics", "mae"),
            ("valid_metrics", "mae"),
        ]

        for keys in paths:
            cur = obj

            good = True

            for key in keys:
                if not isinstance(cur, dict) or key not in cur:
                    good = False
                    break

                cur = cur[key]

            if good:
                return float(cur)

    return None


def bootstrap_ensemble_vs_reference(
    y,
    ensemble,
    reference,
):
    y = np.asarray(y, float)

    ensemble_loss = np.abs(
        y - ensemble
    )

    reference_loss = np.abs(
        y - reference
    )

    diff = (
        reference_loss
        - ensemble_loss
    )

    observed = float(
        diff.mean()
    )

    rng = np.random.default_rng(
        RNG_SEED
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
            diff[idx].mean()
        )

    ci = np.quantile(
        boots,
        [0.025, 0.975],
    )

    return {
        "reference_minus_ensemble_mae_gain": observed,
        "bootstrap_95_ci": [
            float(ci[0]),
            float(ci[1]),
        ],
        "probability_gain_gt_zero": float(
            np.mean(
                boots > 0
            )
        ),
    }


def english(dataset):
    merged = None
    val_maes = {}

    for seed in SEEDS:
        seed_dir = (
            ROOT
            / "outputs/baseline_bert"
            / dataset
            / f"seed_{seed}"
        )

        path = (
            seed_dir
            / "predictions.csv"
        )

        df = pd.read_csv(path)

        pc = prediction_column(df)

        temp = pd.DataFrame({
            "id": df["id"].astype(str),
            "label": df["label"].astype(float),
            f"seed_{seed}": df[pc].astype(float),
        })

        if merged is None:
            merged = temp
        else:
            merged = merged.merge(
                temp,
                on=["id", "label"],
                how="inner",
            )

        val_maes[str(seed)] = (
            validation_mae(seed_dir)
        )

    y = merged["label"].to_numpy()

    preds = {
        str(seed): merged[
            f"seed_{seed}"
        ].to_numpy()
        for seed in SEEDS
    }

    individual = {
        seed: standard_metrics(
            y,
            p,
        )
        for seed, p in preds.items()
    }

    ensemble = np.mean(
        np.column_stack(
            [
                preds[str(seed)]
                for seed in SEEDS
            ]
        ),
        axis=1,
    )

    ensemble_metrics = (
        standard_metrics(
            y,
            ensemble,
        )
    )

    best_test_seed = min(
        individual,
        key=lambda s: individual[s]["MAE"],
    )

    available_val = {
        seed: value
        for seed, value
        in val_maes.items()
        if value is not None
    }

    selected_seed = None
    selected_comparison = None

    if available_val:
        selected_seed = min(
            available_val,
            key=available_val.get,
        )

        selected_comparison = (
            bootstrap_ensemble_vs_reference(
                y,
                ensemble,
                preds[selected_seed],
            )
        )

    return {
        "samples": len(y),
        "validation_mae_by_seed": val_maes,
        "individual_test_metrics": individual,
        "uniform_ensemble": ensemble_metrics,
        "best_test_seed_descriptive_only": best_test_seed,
        "best_test_seed_mae": individual[
            best_test_seed
        ]["MAE"],
        "ensemble_beats_best_test_mae": bool(
            ensemble_metrics["MAE"]
            <
            individual[best_test_seed]["MAE"]
        ),
        "validation_selected_seed": selected_seed,
        "ensemble_vs_validation_selected_seed": (
            selected_comparison
        ),
    }


result = {
    "protocol": (
        "fixed uniform seed ensemble; "
        "no fitted weights"
    ),
    "important_note": (
        "Best-test-seed comparisons are descriptive only. "
        "Inferential comparison, where possible, uses the "
        "single seed selected exclusively by validation MAE."
    ),
    "mosi": english("mosi"),
    "mosei": english("mosei"),
}


# ----------------------------------------------------------
# CH-SIMS FINAL RESIDUAL PREDICTIONS
# ----------------------------------------------------------

df = pd.read_csv(
    ROOT
    / "outputs/chsims_oof/"
      "frozen_vision_test/"
      "predictions.csv"
)

y = df["label"].to_numpy()

residual_seeds = [1, 42, 2026]

preds = {
    str(seed): df[
        f"vision_seed_{seed}"
    ].to_numpy()
    for seed in residual_seeds
}

individual = {
    seed: sims_metrics(
        y,
        p,
    )
    for seed, p in preds.items()
}

ensemble = np.mean(
    np.column_stack(
        [
            preds[str(seed)]
            for seed in residual_seeds
        ]
    ),
    axis=1,
)

ensemble_metrics = sims_metrics(
    y,
    ensemble,
)

best_seed = min(
    individual,
    key=lambda s: individual[s]["MAE"],
)

result["chsims"] = {
    "samples": len(y),
    "individual_test_metrics": individual,
    "uniform_ensemble": ensemble_metrics,
    "best_test_seed_descriptive_only": best_seed,
    "best_test_seed_mae": individual[
        best_seed
    ]["MAE"],
    "ensemble_beats_best_test_mae": bool(
        ensemble_metrics["MAE"]
        <
        individual[best_seed]["MAE"]
    ),
    "important_note": (
        "No single residual seed is selected as the "
        "confirmatory model on the basis of test performance."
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
