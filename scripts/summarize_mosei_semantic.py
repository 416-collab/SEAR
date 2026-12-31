import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path("/home/insuper/CSER-Net")
BASE = ROOT / "outputs/mosei_semantic_explanations"

SEEDS = [1, 12, 42, 111, 2026]

RELATIONS = [
    "IRRELEVANT",
    "NEUTRAL",
    "SUPPORT",
    "CONTRADICT"
]

FAITH_METRICS = [
    "mean_top_prediction_change",
    "mean_bottom_prediction_change",
    "mean_random_prediction_change",
    "top_bottom_change_ratio",
    "top_random_change_ratio",
    "fraction_top_gt_bottom",
    "fraction_top_gt_random",
    "mean_top_removal_error_change",
    "mean_bottom_removal_error_change",
    "mean_random_removal_error_change",
    "top_deletion_sign_agreement_with_v",
    "bottom_deletion_sign_agreement_with_v",
    "random_deletion_sign_agreement_with_v",
    "top_support_direction_consistency",
    "top_contradict_direction_consistency",
]


def mean_std(values):
    values = [
        float(x)
        for x in values
        if x is not None
    ]

    if not values:
        return {
            "mean": None,
            "std": None
        }

    x = np.asarray(
        values,
        dtype=float
    )

    return {
        "mean": float(
            x.mean()
        ),
        "std": float(
            x.std(ddof=1)
            if len(x) > 1
            else 0.0
        )
    }


summaries = {}
relation_maps = {}


for seed in SEEDS:
    seed_dir = BASE / f"seed_{seed}"

    summary_path = (
        seed_dir
        / "summary.json"
    )

    relation_path = (
        seed_dir
        / "relations_test.json.gz"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            summary_path
        )

    if not relation_path.exists():
        raise FileNotFoundError(
            relation_path
        )

    summaries[seed] = json.loads(
        summary_path.read_text()
    )

    with gzip.open(
        relation_path,
        "rt",
        encoding="utf-8"
    ) as f:
        rows = json.load(f)

    relation_maps[seed] = {
        row["key"]: row
        for row in rows
    }


sets = [
    set(
        relation_maps[seed].keys()
    )
    for seed in SEEDS
]

common_keys = set.intersection(
    *sets
)

union_keys = set.union(
    *sets
)


pairwise_relation_agreements = []

continuous_correlations = {
    "q": [],
    "v": [],
    "r": [],
    "strength": [],
    "score": []
}

all_five_same = 0
at_least_four_same = 0
majority_relation_counts = Counter()


for key in common_keys:
    labels = [
        relation_maps[
            seed
        ][
            key
        ][
            "relation"
        ]
        for seed in SEEDS
    ]

    counts = Counter(
        labels
    )

    majority_relation, majority_n = (
        counts.most_common(1)[0]
    )

    majority_relation_counts[
        majority_relation
    ] += 1

    if majority_n == 5:
        all_five_same += 1

    if majority_n >= 4:
        at_least_four_same += 1


keys_sorted = sorted(
    common_keys
)


for i in range(
    len(SEEDS)
):
    for j in range(
        i + 1,
        len(SEEDS)
    ):
        seed_a = SEEDS[i]
        seed_b = SEEDS[j]

        labels_a = np.asarray(
            [
                relation_maps[
                    seed_a
                ][key][
                    "relation"
                ]
                for key in keys_sorted
            ],
            dtype=object
        )

        labels_b = np.asarray(
            [
                relation_maps[
                    seed_b
                ][key][
                    "relation"
                ]
                for key in keys_sorted
            ],
            dtype=object
        )

        if len(
            labels_a
        ) > 0:
            pairwise_relation_agreements.append(
                float(
                    np.mean(
                        labels_a
                        == labels_b
                    )
                )
            )

        for metric in (
            continuous_correlations
        ):
            x = np.asarray(
                [
                    relation_maps[
                        seed_a
                    ][key][
                        metric
                    ]
                    for key in keys_sorted
                ],
                dtype=float
            )

            y = np.asarray(
                [
                    relation_maps[
                        seed_b
                    ][key][
                        metric
                    ]
                    for key in keys_sorted
                ],
                dtype=float
            )

            if (
                len(x) > 1
                and np.std(x) > 0
                and np.std(y) > 0
            ):
                continuous_correlations[
                    metric
                ].append(
                    float(
                        np.corrcoef(
                            x,
                            y
                        )[0, 1]
                    )
                )


relation_distribution = {}

faithfulness = {}


for split_name in [
    "validation",
    "test"
]:
    relation_distribution[
        split_name
    ] = {}

    faithfulness[
        split_name
    ] = {}

    for relation in RELATIONS:
        relation_distribution[
            split_name
        ][
            relation
        ] = mean_std(
            [
                summaries[
                    seed
                ][
                    split_name
                ][
                    "relation_fractions"
                ][
                    relation
                ]
                for seed in SEEDS
            ]
        )

    for metric in FAITH_METRICS:
        faithfulness[
            split_name
        ][
            metric
        ] = mean_std(
            [
                summaries[
                    seed
                ][
                    split_name
                ][
                    "faithfulness"
                ].get(
                    metric
                )
                for seed in SEEDS
            ]
        )


thresholds = {
    "relevance": mean_std(
        [
            summaries[
                seed
            ][
                "relevance_threshold"
            ]
            for seed in SEEDS
        ]
    ),
    "neutral": mean_std(
        [
            summaries[
                seed
            ][
                "neutral_threshold"
            ]
            for seed in SEEDS
        ]
    ),
    "per_seed": {
        str(seed): {
            "relevance": summaries[
                seed
            ][
                "relevance_threshold"
            ],
            "neutral": summaries[
                seed
            ][
                "neutral_threshold"
            ]
        }
        for seed in SEEDS
    }
}


continuous_summary = {
    metric: mean_std(
        values
    )
    for metric, values
    in continuous_correlations.items()
}


test_top_bottom_ratio = [
    summaries[
        seed
    ][
        "test"
    ][
        "faithfulness"
    ][
        "top_bottom_change_ratio"
    ]
    for seed in SEEDS
]

test_top_gt_bottom = [
    summaries[
        seed
    ][
        "test"
    ][
        "faithfulness"
    ][
        "fraction_top_gt_bottom"
    ]
    for seed in SEEDS
]

test_top_sign = [
    summaries[
        seed
    ][
        "test"
    ][
        "faithfulness"
    ].get(
        "top_deletion_sign_agreement_with_v"
    )
    for seed in SEEDS
]

test_support = [
    summaries[
        seed
    ][
        "test"
    ][
        "faithfulness"
    ].get(
        "top_support_direction_consistency"
    )
    for seed in SEEDS
]

test_contradict = [
    summaries[
        seed
    ][
        "test"
    ][
        "faithfulness"
    ].get(
        "top_contradict_direction_consistency"
    )
    for seed in SEEDS
]


summary = {
    "dataset": "mosei",
    "seeds": SEEDS,
    "protocol": (
        "robust_semantic_qvr_"
        "with_independent_phrase_deletion"
    ),
    "architecture_changed": False,
    "test_used_for_architecture_selection": False,
    "relation_claim_scope": (
        "operational_model_conditioned_"
        "not_semantic_ground_truth"
    ),

    "thresholds": thresholds,

    "relation_distribution": (
        relation_distribution
    ),

    "cross_seed_stability": {
        "common_nodes": int(
            len(common_keys)
        ),
        "union_nodes": int(
            len(union_keys)
        ),
        "common_fraction_of_union": float(
            len(common_keys)
            / max(
                len(union_keys),
                1
            )
        ),

        "all_5_same_relation_fraction": float(
            all_five_same
            / max(
                len(common_keys),
                1
            )
        ),

        "at_least_4_of_5_same_relation_fraction": float(
            at_least_four_same
            / max(
                len(common_keys),
                1
            )
        ),

        "mean_pairwise_relation_agreement": (
            float(
                np.mean(
                    pairwise_relation_agreements
                )
            )
            if pairwise_relation_agreements
            else None
        ),

        "majority_relation_counts": {
            relation: int(
                majority_relation_counts[
                    relation
                ]
            )
            for relation in RELATIONS
        },

        "continuous_score_pairwise_correlations": (
            continuous_summary
        )
    },

    "faithfulness": faithfulness,

    "decision_diagnostics": {
        "top_bottom_ratio_gt_1_seeds": int(
            np.sum(
                np.asarray(
                    test_top_bottom_ratio
                )
                > 1.0
            )
        ),

        "top_gt_bottom_above_50pct_seeds": int(
            np.sum(
                np.asarray(
                    test_top_gt_bottom
                )
                > 0.50
            )
        ),

        "mean_test_top_bottom_ratio": float(
            np.mean(
                test_top_bottom_ratio
            )
        ),

        "mean_test_fraction_top_gt_bottom": float(
            np.mean(
                test_top_gt_bottom
            )
        ),

        "mean_test_top_sign_agreement": (
            float(
                np.mean(
                    [
                        x
                        for x in test_top_sign
                        if x is not None
                    ]
                )
            )
        ),

        "mean_test_support_direction_consistency": (
            float(
                np.mean(
                    [
                        x
                        for x in test_support
                        if x is not None
                    ]
                )
            )
        ),

        "mean_test_contradict_direction_consistency": (
            float(
                np.mean(
                    [
                        x
                        for x in test_contradict
                        if x is not None
                    ]
                )
            )
        ),

        "random_control_warning": (
            "current random comparator may overlap "
            "with bottom node; top-vs-bottom is "
            "the primary faithfulness comparison"
        )
    }
}


out = (
    BASE
    / "five_seed_semantic_summary.json"
)


out.write_text(
    json.dumps(
        summary,
        indent=2
    )
)


print(
    "MOSEI FIVE-SEED SEMANTIC EXPLANATION SUMMARY"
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
