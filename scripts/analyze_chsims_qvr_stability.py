import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/home/insuper/CSER-Net")

SEEDS = [1, 42, 2026]

CACHE = {
    seed: torch.load(
        ROOT
        / "outputs/chsims_semantic/qvr"
        / f"seed_{seed}.pt",
        map_location="cpu",
        weights_only=False
    )
    for seed in SEEDS
}


def node_key(sample, node):
    return (
        str(sample["id"]),
        int(node["start"]),
        int(node["end"]),
        str(node["type"]),
        str(node["surface"])
    )


def collect(seed, split):
    rows = {}

    for sample in CACHE[seed]["splits"][split]:
        for node in sample["metadata"]:
            key = node_key(
                sample,
                node
            )

            rows[key] = {
                "q": float(
                    node["relevance_q"]
                ),
                "v": float(
                    node["valence_v"]
                ),
                "r": float(
                    node["reliability_r"]
                ),
                "strength": float(
                    node["evidence_strength"]
                ),
                "score": float(
                    node["signed_contribution"]
                )
            }

    return rows


def corr(x, y):
    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    if (
        len(x) < 2
        or np.std(x) == 0
        or np.std(y) == 0
    ):
        return 0.0

    return float(
        np.corrcoef(
            x,
            y
        )[0, 1]
    )


def pair_stats(a, b):
    keys = sorted(
        set(a)
        & set(b)
    )

    result = {
        "nodes": len(keys)
    }

    for metric in [
        "q",
        "v",
        "r",
        "strength",
        "score"
    ]:
        x = [
            a[k][metric]
            for k in keys
        ]

        y = [
            b[k][metric]
            for k in keys
        ]

        result[
            f"{metric}_corr"
        ] = corr(
            x,
            y
        )

        result[
            f"{metric}_mae"
        ] = float(
            np.mean(
                np.abs(
                    np.asarray(x)
                    - np.asarray(y)
                )
            )
        )

    signs_a = np.sign(
        [
            a[k]["v"]
            for k in keys
        ]
    )

    signs_b = np.sign(
        [
            b[k]["v"]
            for k in keys
        ]
    )

    result[
        "v_sign_agreement"
    ] = float(
        np.mean(
            signs_a
            == signs_b
        )
    )

    return result


def all_seed_stats(split):
    data = {
        seed: collect(
            seed,
            split
        )
        for seed in SEEDS
    }

    key_sets = [
        set(
            data[seed]
        )
        for seed in SEEDS
    ]

    common = sorted(
        set.intersection(
            *key_sets
        )
    )

    if any(
        key_set
        != key_sets[0]
        for key_set
        in key_sets[1:]
    ):
        raise RuntimeError(
            f"Node alignment differs across seeds: {split}"
        )

    all_same_sign = []

    q_values = []
    v_values = []
    r_values = []
    strength_values = []
    score_values = []

    for key in common:
        qs = np.asarray(
            [
                data[s][key]["q"]
                for s in SEEDS
            ]
        )

        vs = np.asarray(
            [
                data[s][key]["v"]
                for s in SEEDS
            ]
        )

        rs = np.asarray(
            [
                data[s][key]["r"]
                for s in SEEDS
            ]
        )

        strengths = np.asarray(
            [
                data[s][key]["strength"]
                for s in SEEDS
            ]
        )

        scores = np.asarray(
            [
                data[s][key]["score"]
                for s in SEEDS
            ]
        )

        all_same_sign.append(
            len(
                set(
                    np.sign(
                        vs
                    ).tolist()
                )
            )
            == 1
        )

        q_values.append(
            float(
                np.std(
                    qs,
                    ddof=1
                )
            )
        )

        v_values.append(
            float(
                np.std(
                    vs,
                    ddof=1
                )
            )
        )

        r_values.append(
            float(
                np.std(
                    rs,
                    ddof=1
                )
            )
        )

        strength_values.append(
            float(
                np.std(
                    strengths,
                    ddof=1
                )
            )
        )

        score_values.append(
            float(
                np.std(
                    scores,
                    ddof=1
                )
            )
        )

    pairwise = {}

    for a, b in combinations(
        SEEDS,
        2
    ):
        pairwise[
            f"{a}_vs_{b}"
        ] = pair_stats(
            data[a],
            data[b]
        )

    return {
        "nodes": len(
            common
        ),
        "all_3_v_sign_agreement": float(
            np.mean(
                all_same_sign
            )
        ),
        "mean_cross_seed_std": {
            "q": float(
                np.mean(
                    q_values
                )
            ),
            "v": float(
                np.mean(
                    v_values
                )
            ),
            "r": float(
                np.mean(
                    r_values
                )
            ),
            "strength": float(
                np.mean(
                    strength_values
                )
            ),
            "score": float(
                np.mean(
                    score_values
                )
            )
        },
        "pairwise": pairwise
    }


summary = {
    "dataset": "chsims",
    "protocol": (
        "three_seed_frozen_qvr_"
        "continuous_stability"
    ),
    "seeds": SEEDS,
    "splits": {
        split: all_seed_stats(
            split
        )
        for split in [
            "train",
            "valid",
            "test"
        ]
    }
}


out = (
    ROOT
    / "outputs/chsims_semantic/qvr/"
      "qvr_stability.json"
)

out.write_text(
    json.dumps(
        summary,
        indent=2
    )
)


print(
    "CH-SIMS Q/V/R "
    "THREE-SEED STABILITY"
)

print(
    json.dumps(
        summary,
        indent=2
    )
)

print()
print(
    "OUTPUT:",
    out
)
