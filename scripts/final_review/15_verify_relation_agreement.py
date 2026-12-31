import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/home/insuper/CSER-Net")
SEEDS = [1, 42, 2026]

CLASSES = [
    "IRRELEVANT",
    "NEUTRAL",
    "SUPPORT",
    "CONTRADICT",
]

OUT = (
    ROOT
    / "outputs/final_review/"
      "chsims_verified_relation_agreement.json"
)


def relation_value(d):
    for key in [
        "relation",
        "relation_label",
        "relation_type",
    ]:
        if key in d and d[key] in CLASSES:
            return d[key]
    return None


def node_locator(d, path):
    tokens = d.get("token_indices", [])

    if isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()

    if torch.is_tensor(tokens):
        tokens = tokens.detach().cpu().tolist()

    if not isinstance(tokens, (list, tuple)):
        tokens = []

    return (
        int(d.get("start", -1)),
        int(d.get("end", -1)),
        str(d.get("type", "")),
        str(d.get("surface", "")),
        tuple(int(x) for x in tokens),
        tuple(path[-4:]),
    )


def collect(obj):
    rows = {}

    def walk(x, current_id=None, path=()):
        if isinstance(x, dict):
            sid = x.get("id", current_id)

            relation = relation_value(x)

            if relation is not None and sid is not None:
                locator = node_locator(x, path)
                key = (str(sid),) + locator

                rows[key] = relation

            for k, v in x.items():
                walk(
                    v,
                    sid,
                    path + (str(k),)
                )

        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(
                    v,
                    current_id,
                    path + (str(i),)
                )

    test = obj["splits"]["test"]
    walk(test, None, ("test",))

    return rows


def fleiss_kappa(label_matrix):
    n, raters = label_matrix.shape
    categories = len(CLASSES)

    counts = np.zeros(
        (n, categories),
        dtype=float,
    )

    index = {
        name: i
        for i, name in enumerate(CLASSES)
    }

    for i in range(n):
        for j in range(raters):
            counts[
                i,
                index[label_matrix[i, j]]
            ] += 1

    p_i = (
        (
            np.sum(counts ** 2, axis=1)
            - raters
        )
        / (
            raters
            * (raters - 1)
        )
    )

    p_bar = float(
        np.mean(p_i)
    )

    p_j = (
        np.sum(counts, axis=0)
        / (n * raters)
    )

    p_e = float(
        np.sum(p_j ** 2)
    )

    if abs(1 - p_e) < 1e-12:
        return float("nan")

    return float(
        (p_bar - p_e)
        / (1 - p_e)
    )


maps = {}

for seed in SEEDS:
    path = (
        ROOT
        / "outputs/chsims_semantic/relations/"
          f"seed_{seed}_relations.pt"
    )

    obj = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    maps[seed] = collect(obj)

    print(
        f"seed={seed}",
        "relation nodes=",
        len(maps[seed]),
    )


common = set.intersection(
    *[
        set(maps[s])
        for s in SEEDS
    ]
)

common = sorted(common)

matrix = np.asarray(
    [
        [
            maps[s][k]
            for s in SEEDS
        ]
        for k in common
    ],
    dtype=object,
)

exact = np.all(
    matrix == matrix[:, [0]],
    axis=1,
)

majority = []

for row in matrix:
    counts = Counter(row.tolist())
    majority.append(
        max(counts.values()) >= 2
    )

pairwise = {}

for i in range(len(SEEDS)):
    for j in range(i + 1, len(SEEDS)):
        a = SEEDS[i]
        b = SEEDS[j]

        pairwise[
            f"{a}_vs_{b}"
        ] = float(
            np.mean(
                matrix[:, i]
                == matrix[:, j]
            )
        )


distributions = {}

for col, seed in enumerate(SEEDS):
    counts = Counter(
        matrix[:, col].tolist()
    )

    distributions[str(seed)] = {
        name: {
            "count": int(
                counts.get(name, 0)
            ),
            "fraction": float(
                counts.get(name, 0)
                / len(common)
            ),
        }
        for name in CLASSES
    }


result = {
    "dataset": "CH-SIMS",
    "seeds": SEEDS,
    "common_relation_nodes": len(common),
    "exact_all_three_agreement": float(
        np.mean(exact)
    ),
    "majority_at_least_two_of_three": float(
        np.mean(majority)
    ),
    "pairwise_agreement": pairwise,
    "mean_pairwise_agreement": float(
        np.mean(
            list(pairwise.values())
        )
    ),
    "fleiss_kappa": fleiss_kappa(
        matrix
    ),
    "distributions": distributions,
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
