import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr


ROOT = Path("/home/insuper/CSER-Net")
SEEDS = [1, 42, 2026]
OUT = ROOT / "outputs/final_review/chsims_raw_effect_stability.json"


def pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if len(a) < 2:
        return float("nan")

    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")

    return float(np.corrcoef(a, b)[0, 1])


def spear(a, b):
    if len(a) < 2:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def icc21(matrix):
    x = np.asarray(matrix, dtype=float)

    n, k = x.shape

    if n < 2 or k < 2:
        return float("nan")

    grand = x.mean()
    row_means = x.mean(axis=1)
    col_means = x.mean(axis=0)

    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)

    residual = (
        x
        - row_means[:, None]
        - col_means[None, :]
        + grand
    )

    ss_error = np.sum(residual ** 2)

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    denominator = (
        ms_rows
        + (k - 1) * ms_error
        + (k * (ms_cols - ms_error) / n)
    )

    if abs(denominator) < 1e-12:
        return float("nan")

    return float(
        (ms_rows - ms_error)
        / denominator
    )


def node_key(sample_id, node, index):
    token_indices = tuple(
        int(x)
        for x in node.get("token_indices", [])
    )

    return (
        str(sample_id),
        int(node.get("start", -1)),
        int(node.get("end", -1)),
        str(node.get("type", "")),
        str(node.get("surface", "")),
        token_indices,
        int(index),
    )


def load_seed(seed):
    path = (
        ROOT
        / f"outputs/chsims_semantic/qvr/seed_{seed}.pt"
    )

    obj = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    rows = {}

    for sample in obj["splits"]["test"]:
        sid = sample["id"]
        metadata = sample["metadata"]
        scalar = sample["scalar_features"].float().numpy()

        q = sample["q"].float().numpy()
        v = sample["v"].float().numpy()
        r = sample["r"].float().numpy()

        if len(metadata) != len(scalar):
            raise RuntimeError(
                f"metadata/scalar mismatch seed={seed} id={sid}"
            )

        for i, node in enumerate(metadata):
            key = node_key(sid, node, i)

            robust_effect = float(
                node.get(
                    "robust_effect",
                    scalar[i, 3]
                )
            )

            robust_abs = float(
                node.get(
                    "robust_absolute_effect",
                    scalar[i, 4]
                )
            )

            rows[key] = {
                "mu": robust_effect,
                "a": robust_abs,
                "q": float(q[i]),
                "v": float(v[i]),
                "r": float(r[i]),
                "S": float(q[i] * r[i]),
                "C": float(q[i] * r[i] * v[i]),
            }

    return rows


maps = {
    seed: load_seed(seed)
    for seed in SEEDS
}

common = set.intersection(
    *[
        set(maps[s].keys())
        for s in SEEDS
    ]
)

common = sorted(common)

print("COMMON TEST NODES:", len(common))

quantities = [
    "mu",
    "a",
    "q",
    "v",
    "r",
    "S",
    "C",
]

result = {
    "dataset": "CH-SIMS",
    "seeds": SEEDS,
    "nodes_common_to_all_seeds": len(common),
    "interpretation": {
        "mu": "raw robust signed perturbation effect",
        "a": "raw robust absolute perturbation effect",
        "q": "bounded relevance",
        "v": "bounded direction",
        "r": "perturbation reliability",
        "S": "q*r evidence strength",
        "C": "q*r*v signed contribution",
    },
    "metrics": {},
}


for quantity in quantities:
    pairwise = []

    for a_seed, b_seed in combinations(SEEDS, 2):
        a_values = [
            maps[a_seed][k][quantity]
            for k in common
        ]

        b_values = [
            maps[b_seed][k][quantity]
            for k in common
        ]

        pairwise.append(
            {
                "seed_a": a_seed,
                "seed_b": b_seed,
                "pearson": pearson(
                    a_values,
                    b_values
                ),
                "spearman": spear(
                    a_values,
                    b_values
                ),
                "mean_absolute_difference": float(
                    np.mean(
                        np.abs(
                            np.asarray(a_values)
                            - np.asarray(b_values)
                        )
                    )
                ),
            }
        )

    matrix = np.asarray(
        [
            [
                maps[s][k][quantity]
                for s in SEEDS
            ]
            for k in common
        ],
        dtype=float,
    )

    result["metrics"][quantity] = {
        "pairwise": pairwise,
        "pearson_mean": float(
            np.nanmean(
                [x["pearson"] for x in pairwise]
            )
        ),
        "spearman_mean": float(
            np.nanmean(
                [x["spearman"] for x in pairwise]
            )
        ),
        "mad_mean": float(
            np.nanmean(
                [
                    x["mean_absolute_difference"]
                    for x in pairwise
                ]
            )
        ),
        "icc_2_1": icc21(matrix),
    }


mu_matrix = np.asarray(
    [
        [
            maps[s][k]["mu"]
            for s in SEEDS
        ]
        for k in common
    ],
    dtype=float,
)

nonzero = np.all(
    np.abs(mu_matrix) > 1e-12,
    axis=1,
)

if np.any(nonzero):
    signs = np.sign(
        mu_matrix[nonzero]
    )

    all_same = np.all(
        signs == signs[:, [0]],
        axis=1,
    )

    result["raw_effect_sign_agreement"] = {
        "eligible_nonzero_nodes": int(
            np.sum(nonzero)
        ),
        "all_three_same_sign": float(
            np.mean(all_same)
        ),
    }


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    )
)

print(json.dumps(result, indent=2))
print("SAVED:", OUT)
