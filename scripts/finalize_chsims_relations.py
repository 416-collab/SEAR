import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch


ROOT = Path(
    "/home/insuper/CSER-Net"
)

QVR_ROOT = (
    ROOT
    / "outputs/chsims_semantic/qvr"
)

OUT_ROOT = (
    ROOT
    / "outputs/chsims_semantic/relations"
)

SEEDS = [
    1,
    42,
    2026
]

RELATIONS = [
    "IRRELEVANT",
    "NEUTRAL",
    "SUPPORT",
    "CONTRADICT"
]


def node_key(
    sample,
    node
):
    return (
        str(
            sample[
                "id"
            ]
        ),
        int(
            node[
                "start"
            ]
        ),
        int(
            node[
                "end"
            ]
        ),
        str(
            node[
                "type"
            ]
        ),
        str(
            node[
                "surface"
            ]
        )
    )


def derive_thresholds(
    train_samples
):
    strengths = []
    valences = []

    for sample in train_samples:
        q = sample[
            "q"
        ].float().numpy()

        v = sample[
            "v"
        ].float().numpy()

        r = sample[
            "r"
        ].float().numpy()

        if len(
            q
        ) == 0:
            continue

        strength = (
            q
            * r
        )

        positive_strength = (
            strength[
                strength
                > 0
            ]
        )

        absolute_valence = (
            np.abs(
                v
            )
        )

        positive_valence = (
            absolute_valence[
                absolute_valence
                > 0
            ]
        )

        strengths.extend(
            positive_strength.tolist()
        )

        valences.extend(
            positive_valence.tolist()
        )

    if not strengths:
        raise RuntimeError(
            "No positive train "
            "evidence strengths"
        )

    if not valences:
        raise RuntimeError(
            "No positive train "
            "valence values"
        )

    relevance = float(
        np.quantile(
            strengths,
            0.25
        )
    )

    neutral = float(
        np.quantile(
            valences,
            0.25
        )
    )

    return (
        relevance,
        neutral
    )


def relation_label(
    strength,
    valence,
    prediction,
    relevance_threshold,
    neutral_threshold
):
    if (
        strength
        <= relevance_threshold
    ):
        return "IRRELEVANT"

    if (
        abs(
            valence
        )
        <= neutral_threshold
    ):
        return "NEUTRAL"

    if (
        valence
        * prediction
        > 0
    ):
        return "SUPPORT"

    return "CONTRADICT"


def process_seed(
    seed
):
    path = (
        QVR_ROOT
        / f"seed_{seed}.pt"
    )

    cache = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    (
        relevance_threshold,
        neutral_threshold
    ) = derive_thresholds(
        cache[
            "splits"
        ][
            "train"
        ]
    )

    split_stats = {}

    relation_map = {}

    for split in [
        "train",
        "valid",
        "test"
    ]:
        counts = Counter()

        relation_map[
            split
        ] = {}

        samples = cache[
            "splits"
        ][
            split
        ]

        for sample in samples:
            prediction = float(
                sample[
                    "original_final_prediction"
                ]
            )

            for node in sample[
                "metadata"
            ]:
                strength = float(
                    node[
                        "evidence_strength"
                    ]
                )

                valence = float(
                    node[
                        "valence_v"
                    ]
                )

                relation = relation_label(
                    strength,
                    valence,
                    prediction,
                    relevance_threshold,
                    neutral_threshold
                )

                node[
                    "relation"
                ] = relation

                key = node_key(
                    sample,
                    node
                )

                relation_map[
                    split
                ][
                    key
                ] = relation

                counts[
                    relation
                ] += 1

        total = sum(
            counts.values()
        )

        split_stats[
            split
        ] = {
            "nodes": int(
                total
            ),
            "counts": {
                relation: int(
                    counts[
                        relation
                    ]
                )
                for relation in RELATIONS
            },
            "proportions": {
                relation: float(
                    counts[
                        relation
                    ]
                    / total
                    if total
                    else 0.0
                )
                for relation in RELATIONS
            }
        }

    output_path = (
        OUT_ROOT
        / f"seed_{seed}_relations.pt"
    )

    torch.save(
        {
            "dataset": (
                "chsims"
            ),
            "seed": (
                seed
            ),
            "protocol": (
                "mosei_relation_rule_"
                "transferred_unchanged"
            ),
            "threshold_source": (
                "seed_specific_train_only"
            ),
            "relevance_threshold": (
                relevance_threshold
            ),
            "neutral_threshold": (
                neutral_threshold
            ),
            "relation_rule": {
                "IRRELEVANT": (
                    "strength <= "
                    "relevance_threshold"
                ),
                "NEUTRAL": (
                    "abs(v) <= "
                    "neutral_threshold"
                ),
                "SUPPORT": (
                    "v * prediction > 0"
                ),
                "CONTRADICT": (
                    "otherwise"
                )
            },
            "splits": (
                cache[
                    "splits"
                ]
            )
        },
        output_path
    )

    return {
        "seed": seed,
        "relevance_threshold": (
            relevance_threshold
        ),
        "neutral_threshold": (
            neutral_threshold
        ),
        "split_stats": (
            split_stats
        ),
        "relation_map": (
            relation_map
        ),
        "output": str(
            output_path
        )
    }


def agreement_stats(
    seed_results,
    split
):
    maps = {
        seed: (
            seed_results[
                seed
            ][
                "relation_map"
            ][
                split
            ]
        )
        for seed in SEEDS
    }

    key_sets = [
        set(
            maps[
                seed
            ]
        )
        for seed in SEEDS
    ]

    if any(
        key_set
        != key_sets[
            0
        ]
        for key_set
        in key_sets[
            1:
        ]
    ):
        raise RuntimeError(
            "Node alignment differs "
            f"across seeds: {split}"
        )

    keys = sorted(
        key_sets[
            0
        ]
    )

    exact_same = 0
    majority = 0
    all_different = 0

    exact_category = Counter()

    for key in keys:
        labels = [
            maps[
                seed
            ][
                key
            ]
            for seed in SEEDS
        ]

        counts = Counter(
            labels
        )

        maximum = max(
            counts.values()
        )

        if maximum == 3:
            exact_same += 1

            exact_category[
                labels[
                    0
                ]
            ] += 1

        if maximum >= 2:
            majority += 1

        if maximum == 1:
            all_different += 1

    pairwise = {}

    for a, b in combinations(
        SEEDS,
        2
    ):
        same = [
            maps[
                a
            ][
                key
            ]
            ==
            maps[
                b
            ][
                key
            ]
            for key in keys
        ]

        pairwise[
            f"{a}_vs_{b}"
        ] = float(
            np.mean(
                same
            )
        )

    return {
        "nodes": len(
            keys
        ),
        "all_3_same_fraction": float(
            exact_same
            / len(
                keys
            )
        ),
        "at_least_2_of_3_same_fraction": float(
            majority
            / len(
                keys
            )
        ),
        "all_3_different_fraction": float(
            all_different
            / len(
                keys
            )
        ),
        "pairwise_relation_agreement": (
            pairwise
        ),
        "exact_3_of_3_category_counts": {
            relation: int(
                exact_category[
                    relation
                ]
            )
            for relation in RELATIONS
        }
    }


def mean_std(
    values
):
    x = np.asarray(
        values,
        dtype=float
    )

    return {
        "mean": float(
            x.mean()
        ),
        "std": float(
            x.std(
                ddof=1
            )
        )
    }


def main():
    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    seed_results = {}

    for seed in SEEDS:
        print(
            "PROCESSING SEED:",
            seed
        )

        seed_results[
            seed
        ] = process_seed(
            seed
        )

    agreement = {
        split: agreement_stats(
            seed_results,
            split
        )
        for split in [
            "train",
            "valid",
            "test"
        ]
    }

    aggregate_test_distribution = {}

    for relation in RELATIONS:
        values = [
            seed_results[
                seed
            ][
                "split_stats"
            ][
                "test"
            ][
                "proportions"
            ][
                relation
            ]
            for seed in SEEDS
        ]

        aggregate_test_distribution[
            relation
        ] = mean_std(
            values
        )

    thresholds = {
        "relevance": mean_std(
            [
                seed_results[
                    seed
                ][
                    "relevance_threshold"
                ]
                for seed in SEEDS
            ]
        ),
        "neutral": mean_std(
            [
                seed_results[
                    seed
                ][
                    "neutral_threshold"
                ]
                for seed in SEEDS
            ]
        )
    }

    serializable_seeds = {}

    for seed in SEEDS:
        row = dict(
            seed_results[
                seed
            ]
        )

        row.pop(
            "relation_map"
        )

        serializable_seeds[
            str(
                seed
            )
        ] = row

    summary = {
        "dataset": "chsims",
        "protocol": (
            "MOSEI categorical "
            "semantic relation rule "
            "transferred unchanged"
        ),
        "threshold_derivation": (
            "seed-specific TRAIN-only "
            "25th percentile of positive "
            "evidence strength and positive "
            "absolute valence"
        ),
        "test_used_for_threshold_selection": (
            False
        ),
        "relation_rule": {
            "IRRELEVANT": (
                "q*r <= train relevance threshold"
            ),
            "NEUTRAL": (
                "|v| <= train neutral threshold"
            ),
            "SUPPORT": (
                "v * frozen prediction > 0"
            ),
            "CONTRADICT": (
                "remaining non-neutral "
                "relevant evidence"
            )
        },
        "seeds": (
            serializable_seeds
        ),
        "thresholds": (
            thresholds
        ),
        "agreement": (
            agreement
        ),
        "aggregate_test_relation_distribution": (
            aggregate_test_distribution
        )
    }

    output = (
        OUT_ROOT
        / "three_seed_relation_summary.json"
    )

    output.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "=" * 70
    )

    print(
        "CH-SIMS FINAL SEMANTIC "
        "RELATION SUMMARY"
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        )
    )

    print()
    print(
        "OUTPUT:",
        output
    )

    print(
        "NO TEST-BASED THRESHOLD "
        "OR MODEL SELECTION."
    )


if __name__ == "__main__":
    main()
