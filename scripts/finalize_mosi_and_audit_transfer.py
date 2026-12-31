import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/home/insuper/CSER-Net")

VISION_JSON = ROOT / (
    "outputs/cser_text_conditioned/mosi/"
    "vision_reference_stability.json"
)

CONTEXT_JSON = ROOT / (
    "outputs/cser_context_selector/mosi/"
    "context_selector_suite.json"
)

GRAPH_JSON = ROOT / (
    "outputs/cser_relation_graph/mosi/"
    "relation_graph_suite.json"
)

OUT_DIR = ROOT / "outputs/final_freeze"
OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


DATASETS = {
    "MOSEI": Path(
        "/home/insuper/CSER_DATA/"
        "processed/MOSEI/unaligned_50.pkl"
    ),
    "CHSIMS": Path(
        "/home/insuper/CSER_DATA/"
        "processed/CHSIMS/unaligned_39.pkl"
    )
}


SCRIPTS = [
    "scripts/train_bert_baseline.py",
    "scripts/build_dynamic_evidence_nodes.py",
    "scripts/build_counterfactual_evidence_cache.py",
    "scripts/build_robust_evidence_cache.py",
    "scripts/build_av_evidence_cache.py",
    "scripts/train_text_conditioned_nonverbal_suite.py"
]


def load_json(path):
    with path.open("r") as f:
        return json.load(f)


def shape_of(value):
    if hasattr(value, "shape"):
        return list(value.shape)

    if isinstance(value, (list, tuple)):
        return [len(value)]

    return None


def summarize_value(value):
    result = {
        "type": type(value).__name__
    }

    shape = shape_of(value)

    if shape is not None:
        result["shape"] = shape

    if isinstance(value, np.ndarray):
        result["dtype"] = str(value.dtype)

        if (
            value.size > 0
            and np.issubdtype(
                value.dtype,
                np.number
            )
        ):
            result["min"] = float(
                np.nanmin(value)
            )
            result["max"] = float(
                np.nanmax(value)
            )

    elif torch.is_tensor(value):
        result["dtype"] = str(value.dtype)

    elif isinstance(value, list) and value:
        result["first_type"] = type(
            value[0]
        ).__name__

        if isinstance(
            value[0],
            str
        ):
            result["first_value"] = value[0][
                :300
            ]

    return result


def audit_dataset(path):
    with path.open("rb") as f:
        data = pickle.load(f)

    result = {
        "path": str(path),
        "top_type": type(data).__name__
    }

    if not isinstance(data, dict):
        return result

    result["top_keys"] = list(
        data.keys()
    )

    split_info = {}

    for split in [
        "train",
        "valid",
        "test"
    ]:
        if split not in data:
            continue

        block = data[split]

        info = {
            "type": type(block).__name__
        }

        if isinstance(block, dict):
            info["keys"] = list(
                block.keys()
            )

            fields = {}

            for key, value in block.items():
                fields[key] = summarize_value(
                    value
                )

            info["fields"] = fields

        elif isinstance(block, list):
            info["length"] = len(block)

            if block and isinstance(
                block[0],
                dict
            ):
                info["first_keys"] = list(
                    block[0].keys()
                )

        split_info[split] = info

    result["splits"] = split_info

    return result


def audit_script(path):
    text = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    arguments = re.findall(
        r'add_argument\(\s*["\']([^"\']+)',
        text
    )

    hardcoded = []

    for token in [
        "mosi",
        "MOSI",
        "mosei",
        "MOSEI",
        "chsim",
        "CHSIM"
    ]:
        count = text.count(token)

        if count:
            hardcoded.append(
                {
                    "token": token,
                    "count": count
                }
            )

    return {
        "path": str(path),
        "arguments": arguments,
        "dataset_tokens": hardcoded
    }


vision = load_json(
    VISION_JSON
)

context = load_json(
    CONTEXT_JSON
)

graph = load_json(
    GRAPH_JSON
)


graph_faithfulness = []

for item in graph.get(
    "results",
    []
):
    faith = item.get(
        "faithfulness",
        {}
    )

    graph_faithfulness.append(
        {
            "seed": item.get(
                "seed"
            ),
            "samples": faith.get(
                "samples"
            ),
            "ratio": faith.get(
                "top_bottom_change_ratio"
            ),
            "top_gt_bottom": faith.get(
                "fraction_top_gt_bottom"
            ),
            "top_error_change": faith.get(
                "mean_top_removal_error_change"
            ),
            "bottom_error_change": faith.get(
                "mean_bottom_removal_error_change"
            )
        }
    )


manifest = {
    "status": "MOSI_ARCHITECTURE_SEARCH_FROZEN",

    "predictive_core": (
        "Frozen B0 + null-gated selective vision residual"
    ),

    "b0_validation_mae": 0.654665,

    "vision_validation_mean_mae": vision.get(
        "mean_validation_mae"
    ),

    "vision_validation_mean_gain": vision.get(
        "mean_gain"
    ),

    "vision_validation_wins": vision.get(
        "wins_vs_b0"
    ),

    "context_predictive_path": False,

    "context_reason": {
        "mean_gain": context.get(
            "mean_gain"
        ),
        "wins": context.get(
            "wins"
        )
    },

    "relation_graph_predictive_path": False,

    "relation_graph_reason": {
        "mean_gain": graph.get(
            "mean_gain"
        ),
        "wins": graph.get(
            "wins"
        ),
        "meaningful_wins": graph.get(
            "meaningful_wins_ge_0_001"
        )
    },

    "semantic_explanation_layer": (
        "Robust dynamic text q/v/r + "
        "SUPPORT/CONTRADICT/NEUTRAL/IRRELEVANT "
        "relation graph"
    ),

    "vision_node_relation_labels": False,

    "graph_faithfulness_by_seed": (
        graph_faithfulness
    ),

    "test_used_for_future_architecture_selection": False
}


manifest_path = (
    OUT_DIR
    / "mosi_architecture_manifest.json"
)

with manifest_path.open(
    "w"
) as f:
    json.dump(
        manifest,
        f,
        indent=2
    )


dataset_audit = {
    name: audit_dataset(path)
    for name, path
    in DATASETS.items()
}


script_audit = {}

for relative in SCRIPTS:
    path = ROOT / relative

    script_audit[
        relative
    ] = (
        audit_script(path)
        if path.exists()
        else {
            "missing": True
        }
    )


transfer = {
    "datasets": dataset_audit,
    "scripts": script_audit
}


transfer_path = (
    OUT_DIR
    / "crossdataset_transfer_audit.json"
)

with transfer_path.open(
    "w"
) as f:
    json.dump(
        transfer,
        f,
        indent=2
    )


print(
    "=" * 72
)

print(
    "MOSI ARCHITECTURE FREEZE"
)

print(
    "=" * 72
)

print(
    json.dumps(
        manifest,
        indent=2
    )
)


print()
print(
    "=" * 72
)

print(
    "MOSEI DATASET AUDIT"
)

print(
    "=" * 72
)

print(
    json.dumps(
        dataset_audit[
            "MOSEI"
        ],
        indent=2
    )[
        :12000
    ]
)


print()
print(
    "=" * 72
)

print(
    "CHSIMS DATASET AUDIT"
)

print(
    "=" * 72
)

print(
    json.dumps(
        dataset_audit[
            "CHSIMS"
        ],
        indent=2
    )[
        :12000
    ]
)


print()
print(
    "=" * 72
)

print(
    "CURRENT SCRIPT TRANSFER AUDIT"
)

print(
    "=" * 72
)

print(
    json.dumps(
        script_audit,
        indent=2
    )
)


print()
print(
    "MANIFEST:",
    manifest_path
)

print(
    "TRANSFER AUDIT:",
    transfer_path
)
