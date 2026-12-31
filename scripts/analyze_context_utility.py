import csv
from pathlib import Path

import numpy as np


def load_predictions(path):
    data = {}

    with open(path) as f:
        reader = csv.DictReader(f)

        for row in reader:
            sid = row["id"]

            data[sid] = {
                "label": float(row["label"]),
                "prediction": float(row["prediction"]),
                "gate_1": float(row.get("gate_1", 0.0)),
                "gate_2": float(row.get("gate_2", 0.0)),
            }

    return data


b0 = load_predictions(
    Path(
        "outputs/baseline_bert/mosi/seed_42/predictions.csv"
    )
)

b1 = load_predictions(
    Path(
        "outputs/b1_context/mosi/k2/seed_42/predictions.csv"
    )
)

b2v1 = load_predictions(
    Path(
        "outputs/b2_context_gate/mosi/k2/seed_42/predictions.csv"
    )
)

b2v2 = load_predictions(
    Path(
        "outputs/b2v2_context_validity/mosi/k2/seed_42/predictions.csv"
    )
)

ids = sorted(
    set(b0)
    & set(b1)
    & set(b2v1)
    & set(b2v2)
)

utility_b1 = []
utility_b2v1 = []
utility_b2v2 = []
gate_v1 = []
gate_v2 = []

for sid in ids:
    y = b0[sid]["label"]

    e0 = abs(
        b0[sid]["prediction"] - y
    )

    e1 = abs(
        b1[sid]["prediction"] - y
    )

    e2 = abs(
        b2v1[sid]["prediction"] - y
    )

    e3 = abs(
        b2v2[sid]["prediction"] - y
    )

    utility_b1.append(
        e0 - e1
    )

    utility_b2v1.append(
        e0 - e2
    )

    utility_b2v2.append(
        e0 - e3
    )

    gate_v1.append(
        max(
            b2v1[sid]["gate_1"],
            b2v1[sid]["gate_2"]
        )
    )

    gate_v2.append(
        b2v2[sid]["gate_1"]
        + b2v2[sid]["gate_2"]
    )


def report(name, x):
    x = np.asarray(x)

    print(name)
    print(
        "mean utility:",
        x.mean()
    )

    print(
        "helped:",
        (x > 0).mean()
    )

    print(
        "hurt:",
        (x < 0).mean()
    )

    print(
        "unchanged:",
        (x == 0).mean()
    )

    print()


report(
    "B1",
    utility_b1
)

report(
    "B2-v1",
    utility_b2v1
)

report(
    "B2-v2",
    utility_b2v2
)

u1 = np.asarray(
    utility_b2v1
)

u2 = np.asarray(
    utility_b2v2
)

g1 = np.asarray(
    gate_v1
)

g2 = np.asarray(
    gate_v2
)

print(
    "B2-v1 gate vs utility correlation:",
    np.corrcoef(
        g1,
        u1
    )[0, 1]
)

print(
    "B2-v2 validity vs utility correlation:",
    np.corrcoef(
        g2,
        u2
    )[0, 1]
)
