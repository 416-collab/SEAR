import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path("/home/insuper/CSER-Net")

BASE = (
    ROOT
    / "outputs/chsims_semantic/"
      "deletion_faithfulness"
)

OUT = (
    ROOT
    / "outputs/final_review/"
      "chsims_faithfulness_by_type.json"
)


def first_col(df, names):
    lower = {
        c.lower(): c
        for c in df.columns
    }

    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]

    return None


def seed_from_path(path):
    text = str(path)

    m = re.search(
        r"seed[_\-]?(\d+)",
        text,
    )

    if m:
        return int(m.group(1))

    return None


def qvr_type_map(seed):
    path = (
        ROOT
        / f"outputs/chsims_semantic/qvr/seed_{seed}.pt"
    )

    obj = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    mapping = defaultdict(set)

    for sample in obj["splits"]["test"]:
        sid = str(sample["id"])

        for node in sample["metadata"]:
            surface = str(
                node.get("surface", "")
            )

            node_type = str(
                node.get("type", "")
            )

            if surface and node_type:
                mapping[
                    (sid, surface)
                ].add(node_type)

    return mapping


def infer_type(
    row,
    prefix,
    mapping,
    id_col,
    type_col,
    surface_col,
):
    if type_col is not None:
        value = str(
            row[type_col]
        ).lower()

        if value in [
            "content",
            "appraisal",
        ]:
            return value

    if (
        surface_col is not None
        and id_col is not None
    ):
        key = (
            str(row[id_col]),
            str(row[surface_col]),
        )

        values = mapping.get(
            key,
            set()
        )

        if len(values) == 1:
            return next(
                iter(values)
            )

    return "unknown"


files = sorted(
    BASE.rglob("*.csv")
)

if not files:
    raise RuntimeError(
        f"No deletion CSV files found under {BASE}"
    )


all_rows = []

for path in files:
    seed = seed_from_path(path)

    if seed not in [1, 42, 2026]:
        continue

    df = pd.read_csv(path)

    print()
    print("FILE:", path)
    print("COLUMNS:", list(df.columns))

    id_col = first_col(
        df,
        [
            "id",
            "sample_id",
        ],
    )

    top_change_col = first_col(
        df,
        [
            "top_prediction_change",
            "top_change",
            "top_abs_change",
            "top_deletion_change",
        ],
    )

    bottom_change_col = first_col(
        df,
        [
            "bottom_prediction_change",
            "bottom_change",
            "bottom_abs_change",
            "bottom_deletion_change",
        ],
    )

    top_type_col = first_col(
        df,
        [
            "top_type",
            "top_node_type",
            "top_semantic_type",
        ],
    )

    bottom_type_col = first_col(
        df,
        [
            "bottom_type",
            "bottom_node_type",
            "bottom_semantic_type",
        ],
    )

    top_surface_col = first_col(
        df,
        [
            "top_surface",
            "top_node_surface",
            "top_text",
            "top_phrase",
        ],
    )

    bottom_surface_col = first_col(
        df,
        [
            "bottom_surface",
            "bottom_node_surface",
            "bottom_text",
            "bottom_phrase",
        ],
    )

    if (
        top_change_col is None
        or bottom_change_col is None
    ):
        print(
            "SKIP: change columns not found"
        )
        continue

    mapping = qvr_type_map(seed)

    for _, row in df.iterrows():
        top_type = infer_type(
            row,
            "top",
            mapping,
            id_col,
            top_type_col,
            top_surface_col,
        )

        bottom_type = infer_type(
            row,
            "bottom",
            mapping,
            id_col,
            bottom_type_col,
            bottom_surface_col,
        )

        all_rows.append(
            {
                "seed": seed,
                "top_type": top_type,
                "bottom_type": bottom_type,
                "top_change": abs(
                    float(
                        row[top_change_col]
                    )
                ),
                "bottom_change": abs(
                    float(
                        row[bottom_change_col]
                    )
                ),
            }
        )


if not all_rows:
    raise RuntimeError(
        "No usable deletion rows were found."
    )


result = {
    "dataset": "CH-SIMS",
    "analysis": (
        "post-hoc descriptive audit of "
        "existing independent deletion rows"
    ),
    "total_rows": len(all_rows),
    "top_evidence_by_type": {},
    "bottom_evidence_by_type": {},
    "same_type_pairs": {},
}


for node_type in [
    "content",
    "appraisal",
]:
    top = [
        x["top_change"]
        for x in all_rows
        if x["top_type"] == node_type
    ]

    bottom = [
        x["bottom_change"]
        for x in all_rows
        if x["bottom_type"] == node_type
    ]

    result[
        "top_evidence_by_type"
    ][node_type] = {
        "n": len(top),
        "mean_change": (
            float(np.mean(top))
            if top
            else None
        ),
        "median_change": (
            float(np.median(top))
            if top
            else None
        ),
    }

    result[
        "bottom_evidence_by_type"
    ][node_type] = {
        "n": len(bottom),
        "mean_change": (
            float(np.mean(bottom))
            if bottom
            else None
        ),
        "median_change": (
            float(np.median(bottom))
            if bottom
            else None
        ),
    }

    same = [
        x
        for x in all_rows
        if (
            x["top_type"] == node_type
            and x["bottom_type"] == node_type
        )
    ]

    if same:
        top_values = np.asarray(
            [
                x["top_change"]
                for x in same
            ],
            dtype=float,
        )

        bottom_values = np.asarray(
            [
                x["bottom_change"]
                for x in same
            ],
            dtype=float,
        )

        result[
            "same_type_pairs"
        ][node_type] = {
            "n": len(same),
            "mean_top_change": float(
                top_values.mean()
            ),
            "mean_bottom_change": float(
                bottom_values.mean()
            ),
            "top_bottom_ratio": float(
                top_values.mean()
                / max(
                    bottom_values.mean(),
                    1e-12,
                )
            ),
            "fraction_top_gt_bottom": float(
                np.mean(
                    top_values
                    > bottom_values
                )
            ),
        }
    else:
        result[
            "same_type_pairs"
        ][node_type] = {
            "n": 0
        }


result["unknown_type_counts"] = {
    "top": int(
        sum(
            x["top_type"] == "unknown"
            for x in all_rows
        )
    ),
    "bottom": int(
        sum(
            x["bottom_type"] == "unknown"
            for x in all_rows
        )
    ),
}


OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    )
)

print()
print(json.dumps(result, indent=2))
print("SAVED:", OUT)
