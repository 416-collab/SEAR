import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer


ROOT = Path(
    "/home/insuper/CSER-Net"
)

sys.path.insert(
    0,
    str(ROOT)
)


from scripts.chsims_semantic_utils import (
    align_to_stored,
    extract_candidates,
    attach_token_indices,
)


DATA_PATH = Path(
    "/home/insuper/CSER_DATA/"
    "processed/CHSIMS/unaligned_39.pkl"
)

TOKENIZER_PATH = Path(
    "/home/insuper/CSER_DATA/"
    "pretrained/bert-base-chinese"
)

OUT_PATH = (
    ROOT
    / "outputs/chsims_semantic/"
      "train_candidate_audit.json"
)


with DATA_PATH.open(
    "rb"
) as f:
    data = pickle.load(
        f
    )


tokenizer = AutoTokenizer.from_pretrained(
    TOKENIZER_PATH,
    local_files_only=True,
    use_fast=True
)


split = data[
    "train"
]

rows = []

alignment_counts = Counter()
type_counts = Counter()
pos_counts = Counter()

total_candidates = 0
total_usable = 0
total_unaligned = 0

node_counts = []


for index in range(
    len(
        split[
            "id"
        ]
    )
):
    sample_id = str(
        split[
            "id"
        ][
            index
        ]
    )

    raw_text = str(
        split[
            "raw_text"
        ][
            index
        ]
    )

    stored = torch.as_tensor(
        split[
            "text_bert"
        ][
            index
        ]
    ).long()

    alignment = align_to_stored(
        raw_text,
        stored,
        tokenizer
    )

    alignment_counts[
        alignment[
            "status"
        ]
    ] += 1

    if (
        alignment[
            "status"
        ]
        == "unresolved"
    ):
        rows.append(
            {
                "id": sample_id,
                "raw_text": raw_text,
                "alignment": (
                    alignment[
                        "status"
                    ]
                ),
                "nodes": []
            }
        )

        node_counts.append(
            0
        )

        continue

    candidates = extract_candidates(
        alignment[
            "model_text"
        ]
    )

    (
        usable,
        unaligned
    ) = attach_token_indices(
        candidates,
        alignment[
            "offsets"
        ],
        stored
    )

    total_candidates += len(
        candidates
    )

    total_usable += len(
        usable
    )

    total_unaligned += (
        unaligned
    )

    node_counts.append(
        len(
            usable
        )
    )

    for node in usable:
        type_counts[
            node[
                "type"
            ]
        ] += 1

        pos_counts[
            node[
                "pos"
            ]
        ] += 1

    rows.append(
        {
            "id": sample_id,
            "raw_text": raw_text,
            "model_text": (
                alignment[
                    "model_text"
                ]
            ),
            "alignment": (
                alignment[
                    "status"
                ]
            ),
            "removed_suffix": (
                alignment[
                    "removed_suffix"
                ]
            ),
            "nodes": usable
        }
    )


counts = np.asarray(
    node_counts,
    dtype=float
)


stats = {
    "dataset": "chsims",
    "split": "train",
    "design_scope": (
        "train_only_candidate_design_audit"
    ),
    "samples": len(
        rows
    ),
    "alignment_counts": dict(
        alignment_counts
    ),
    "candidate_nodes_before_alignment": (
        int(
            total_candidates
        )
    ),
    "final_aligned_nodes": int(
        total_usable
    ),
    "unaligned_nodes": int(
        total_unaligned
    ),
    "samples_with_evidence": int(
        np.sum(
            counts > 0
        )
    ),
    "sample_coverage": float(
        np.mean(
            counts > 0
        )
    ),
    "mean_nodes_per_sample": float(
        counts.mean()
    ),
    "median_nodes_per_sample": float(
        np.median(
            counts
        )
    ),
    "max_nodes_per_sample": int(
        counts.max()
    ),
    "type_counts": dict(
        type_counts
    ),
    "top_pos_tags": (
        pos_counts.most_common(
            20
        )
    )
}


examples = [
    row
    for row in rows
    if len(
        row[
            "nodes"
        ]
    ) >= 3
][
    :15
]


result = {
    "stats": stats,
    "examples": examples
}


OUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUT_PATH.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


print(
    "CH-SIMS TRAIN SEMANTIC "
    "CANDIDATE AUDIT"
)

print(
    json.dumps(
        stats,
        indent=2,
        ensure_ascii=False
    )
)


print()
print(
    "SEMANTIC EXAMPLES"
)

for row in examples:
    print()
    print(
        row[
            "id"
        ],
        "|",
        row[
            "raw_text"
        ]
    )

    for node in row[
        "nodes"
    ]:
        print(
            " ",
            node[
                "type"
            ],
            "|",
            node[
                "surface"
            ],
            "| POS=",
            node[
                "pos"
            ],
            "| TOKENS=",
            node[
                "token_indices"
            ]
        )


print()
print(
    "OUTPUT:",
    OUT_PATH
)
