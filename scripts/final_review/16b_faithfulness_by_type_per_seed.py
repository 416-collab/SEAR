import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/insuper/CSER-Net")

BASE = (
    ROOT
    / "outputs/chsims_semantic/"
      "deletion_faithfulness"
)

OUT = (
    ROOT
    / "outputs/final_review/"
      "chsims_faithfulness_by_type_per_seed.json"
)

SEEDS = [1, 42, 2026]
TYPES = ["content", "appraisal"]


def summarize(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
        }

    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
    }


def seed_summary(seed):
    path = (
        BASE
        / f"seed_{seed}_rows.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    result = {
        "seed": seed,
        "rows": int(len(df)),
        "same_type": {},
        "top_by_type": {},
        "bottom_by_type": {},
    }

    for node_type in TYPES:
        top = df[
            df["top_type"] == node_type
        ]["top_prediction_change"].abs()

        bottom = df[
            df["bottom_type"] == node_type
        ]["bottom_prediction_change"].abs()

        result["top_by_type"][node_type] = (
            summarize(top)
        )

        result["bottom_by_type"][node_type] = (
            summarize(bottom)
        )

        same = df[
            (df["top_type"] == node_type)
            &
            (df["bottom_type"] == node_type)
        ].copy()

        if len(same) == 0:
            result["same_type"][node_type] = {
                "n": 0
            }
            continue

        top_change = (
            same["top_prediction_change"]
            .abs()
            .to_numpy()
        )

        bottom_change = (
            same["bottom_prediction_change"]
            .abs()
            .to_numpy()
        )

        result["same_type"][node_type] = {
            "n": int(len(same)),
            "mean_top_change": float(
                top_change.mean()
            ),
            "mean_bottom_change": float(
                bottom_change.mean()
            ),
            "top_bottom_ratio": float(
                top_change.mean()
                /
                max(
                    bottom_change.mean(),
                    1e-12,
                )
            ),
            "fraction_top_gt_bottom": float(
                np.mean(
                    top_change
                    >
                    bottom_change
                )
            ),
        }

    return result


per_seed = {
    str(seed): seed_summary(seed)
    for seed in SEEDS
}


aggregate = {}

for node_type in TYPES:
    aggregate[node_type] = {}

    for metric in [
        "mean_top_change",
        "mean_bottom_change",
        "top_bottom_ratio",
        "fraction_top_gt_bottom",
    ]:
        values = [
            per_seed[str(seed)][
                "same_type"
            ][node_type].get(metric)
            for seed in SEEDS
        ]

        values = [
            x
            for x in values
            if x is not None
        ]

        aggregate[
            node_type
        ][metric] = {
            "mean": float(
                np.mean(values)
            ),
            "std": float(
                np.std(
                    values,
                    ddof=1,
                )
            )
            if len(values) > 1
            else 0.0,
        }

    aggregate[node_type][
        "eligible_pairs_per_seed"
    ] = [
        per_seed[str(seed)][
            "same_type"
        ][node_type]["n"]
        for seed in SEEDS
    ]


result = {
    "dataset": "CH-SIMS",
    "analysis": (
        "descriptive subtype faithfulness "
        "summarised per independent residual seed"
    ),
    "seeds": SEEDS,
    "per_seed": per_seed,
    "aggregate_across_seeds": aggregate,
    "important_note": (
        "Seed-level summaries are the reporting unit. "
        "The pooled 611 rows are not treated as "
        "611 statistically independent observations."
    ),
}


OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    )
)

print(json.dumps(result, indent=2))
print("SAVED:", OUT)
