import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path("data/context")
FILES = [
    ROOT / f"mosi_oof_context_utility_v2_fold_{i}.json"
    for i in range(5)
]

SOURCE_NAMES = {
    0: "semantic",
    1: "recent",
    2: "semantic_fill"
}


def stats(values):
    x = np.asarray(values, dtype=float)

    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "median": float(np.median(x)),
        "mean_abs": float(np.abs(x).mean()),
        "helpful_fraction": float(np.mean(x > 0)),
        "harmful_fraction": float(np.mean(x < 0)),
        "strong_helpful_005": float(np.mean(x > 0.05)),
        "strong_harmful_005": float(np.mean(x < -0.05))
    }


def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if len(a) < 2:
        return 0.0

    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0

    return float(
        np.corrcoef(a, b)[0, 1]
    )


pairs = []

for path in FILES:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open() as f:
        data = json.load(f)

    pairs.extend(
        data["pairs"]
    )


utilities = [
    x["utility"]
    for x in pairs
]

similarities = [
    x["similarity"]
    for x in pairs
]

log_distances = [
    np.log1p(
        x["distance"]
    )
    for x in pairs
]


by_fold = defaultdict(list)
by_source = defaultdict(list)
by_order = defaultdict(list)
by_target = defaultdict(list)

for row in pairs:
    by_fold[
        int(row["fold"])
    ].append(
        row["utility"]
    )

    by_source[
        int(row["source_code"])
    ].append(
        row["utility"]
    )

    by_order[
        int(row["candidate_order"])
    ].append(
        row["utility"]
    )

    by_target[
        row["id"]
    ].append(
        row["utility"]
    )


best_utility = []
worst_utility = []
oracle_gain = []
targets_any_helpful = []
targets_any_strong_helpful = []

for sid, values in by_target.items():
    x = np.asarray(
        values,
        dtype=float
    )

    best = float(
        x.max()
    )

    worst = float(
        x.min()
    )

    best_utility.append(
        best
    )

    worst_utility.append(
        worst
    )

    oracle_gain.append(
        max(
            0.0,
            best
        )
    )

    targets_any_helpful.append(
        best > 0
    )

    targets_any_strong_helpful.append(
        best > 0.05
    )


result = {
    "protocol": "strict_video_group_oof_counterfactual",
    "n_pairs": len(pairs),
    "n_targets": len(by_target),
    "overall": stats(
        utilities
    ),
    "utility_correlations": {
        "similarity": safe_corr(
            similarities,
            utilities
        ),
        "log_distance": safe_corr(
            log_distances,
            utilities
        )
    },
    "target_level": {
        "mean_best_utility": float(
            np.mean(
                best_utility
            )
        ),
        "mean_worst_utility": float(
            np.mean(
                worst_utility
            )
        ),
        "oracle_positive_gain": float(
            np.mean(
                oracle_gain
            )
        ),
        "targets_with_any_helpful": float(
            np.mean(
                targets_any_helpful
            )
        ),
        "targets_with_any_strong_helpful": float(
            np.mean(
                targets_any_strong_helpful
            )
        )
    },
    "by_fold": {
        str(k): stats(v)
        for k, v in sorted(
            by_fold.items()
        )
    },
    "by_source": {
        SOURCE_NAMES.get(
            k,
            str(k)
        ): stats(v)
        for k, v in sorted(
            by_source.items()
        )
    },
    "by_candidate_order": {
        str(k): stats(v)
        for k, v in sorted(
            by_order.items()
        )
    },
    "pairs": pairs
}


out = ROOT / "mosi_oof_context_utility_v2.json"

with out.open(
    "w"
) as f:
    json.dump(
        result,
        f,
        indent=2
    )


print(
    "PAIRS:",
    result["n_pairs"]
)

print(
    "TARGETS:",
    result["n_targets"]
)

print()

print(
    "OVERALL:"
)

print(
    json.dumps(
        result["overall"],
        indent=2
    )
)

print()

print(
    "UTILITY CORRELATIONS:"
)

print(
    json.dumps(
        result[
            "utility_correlations"
        ],
        indent=2
    )
)

print()

print(
    "TARGET LEVEL:"
)

print(
    json.dumps(
        result[
            "target_level"
        ],
        indent=2
    )
)

print()

print(
    "BY SOURCE:"
)

print(
    json.dumps(
        result[
            "by_source"
        ],
        indent=2
    )
)

print()

print(
    "BY CANDIDATE ORDER:"
)

print(
    json.dumps(
        result[
            "by_candidate_order"
        ],
        indent=2
    )
)

print()

print(
    "OUTPUT:",
    out
)
