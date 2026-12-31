import json
from pathlib import Path

import numpy as np


ROOT = Path("/home/insuper/CSER-Net")

SEEDS = [
    1,
    12,
    42,
    111,
    2026
]

METRICS = [
    "mae",
    "corr",
    "acc2_nonzero",
    "f1_nonzero",
    "acc2_all",
    "f1_all"
]


rows = []

for seed in SEEDS:
    path = (
        ROOT
        / "outputs/baseline_bert/chsims"
        / f"seed_{seed}"
        / "metrics.json"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    rows.append(
        json.loads(
            path.read_text()
        )
    )


def stats(values):
    x = np.asarray(
        values,
        dtype=float
    )

    return {
        "mean": float(x.mean()),
        "std": float(
            x.std(ddof=1)
        )
    }


summary = {
    "dataset": "chsims",
    "seeds": SEEDS,
    "best_epochs": [
        row["best_epoch"]
        for row in rows
    ],
    "validation": {},
    "test": {}
}


for split in [
    "validation",
    "test"
]:
    for metric in METRICS:
        summary[
            split
        ][
            metric
        ] = stats(
            [
                row[
                    split
                ][
                    metric
                ]
                for row in rows
            ]
        )


out = (
    ROOT
    / "outputs/baseline_bert/chsims"
    / "five_seed_summary.json"
)

out.write_text(
    json.dumps(
        summary,
        indent=2
    )
)


print(
    "CH-SIMS B0 FIVE-SEED FINAL SUMMARY"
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
