import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_cser_core import (
    CSEREvidenceDataset,
    make_collate,
    move_batch
)

from scripts.train_text_conditioned_nonverbal_suite import (
    make_model
)


TEXT_CACHE = "data/evidence/mosi_robust_evidence.pt"
AV_CACHE = "data/evidence/mosi_av_evidence.pt"
CONTEXT_PATH = "data/context/mosi_candidates_v3.json"

CHECKPOINT = (
    "outputs/cser_text_conditioned/mosi/"
    "vision_reference/seed_42/checkpoint.pt"
)

OUT_DIR = Path(
    "outputs/cser_analysis/mosi"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def run_vision(
    model,
    batch,
    vision_mask
):
    text_mask = torch.zeros_like(
        batch["text_mask"]
    )

    audio_mask = torch.zeros_like(
        batch["audio_mask"]
    )

    return model(
        base_prediction=batch[
            "base_prediction"
        ],
        target_embedding=batch[
            "target_embedding"
        ],
        text_embeddings=batch[
            "text_embeddings"
        ],
        text_qvr=batch[
            "text_qvr"
        ],
        text_type_ids=batch[
            "text_type_ids"
        ],
        text_mask=text_mask,
        audio_embeddings=batch[
            "audio_embeddings"
        ],
        audio_positions=batch[
            "audio_positions"
        ],
        audio_mask=audio_mask,
        vision_embeddings=batch[
            "vision_embeddings"
        ],
        vision_positions=batch[
            "vision_positions"
        ],
        vision_mask=vision_mask,
        condition_text=False
    )


def positive_quantile(
    values,
    q,
    fallback
):
    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(
            values
        )
    ]

    values = values[
        values > 0
    ]

    if len(
        values
    ) == 0:
        return float(
            fallback
        )

    return float(
        np.quantile(
            values,
            q
        )
    )


def relation(
    strength,
    valence,
    prediction,
    relevance_threshold,
    neutral_threshold
):
    if strength <= relevance_threshold:
        return "IRRELEVANT"

    if abs(
        valence
    ) <= neutral_threshold:
        return "NEUTRAL"

    if abs(
        prediction
    ) <= 1e-8:
        return "NEUTRAL"

    if (
        valence
        * prediction
        > 0
    ):
        return "SUPPORT"

    return "CONTRADICT"


def text_thresholds(
    cache
):
    strengths = []
    valences = []

    for sample in cache[
        "train"
    ]:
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

        strengths.extend(
            (
                q
                * r
            ).tolist()
        )

        valences.extend(
            np.abs(
                v
            ).tolist()
        )

    return {
        "relevance": positive_quantile(
            strengths,
            0.25,
            0.05
        ),
        "neutral": positive_quantile(
            valences,
            0.25,
            0.10
        )
    }


def vision_thresholds(
    model,
    loader,
    device
):
    strengths = []
    valences = []

    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(
                batch,
                device
            )

            output = run_vision(
                model,
                batch,
                batch[
                    "vision_mask"
                ]
            )

            mask = batch[
                "vision_mask"
            ]

            contribution = output[
                "vision"
            ][
                "contribution"
            ]

            polarity = output[
                "vision"
            ][
                "polarity"
            ]

            strengths.extend(
                contribution[
                    mask
                ].abs().cpu().tolist()
            )

            valences.extend(
                polarity[
                    mask
                ].abs().cpu().tolist()
            )

    return {
        "relevance": positive_quantile(
            strengths,
            0.25,
            0.001
        ),
        "neutral": positive_quantile(
            valences,
            0.25,
            0.05
        )
    }


def make_map(
    samples
):
    return {
        str(
            sample[
                "id"
            ]
        ): sample
        for sample in samples
    }


def context_schema():
    path = Path(
        CONTEXT_PATH
    )

    result = {
        "exists": path.exists()
    }

    if not path.exists():
        return result

    with path.open(
        "r"
    ) as f:
        data = json.load(
            f
        )

    result[
        "top_level_keys"
    ] = list(
        data.keys()
    )

    for key in [
        "dataset",
        "representation",
        "protocol",
        "candidate_pool",
        "stats"
    ]:
        if key in data:
            result[
                key
            ] = data[
                key
            ]

    splits = data.get(
        "splits"
    )

    result[
        "splits_type"
    ] = type(
        splits
    ).__name__

    if isinstance(
        splits,
        dict
    ):
        result[
            "split_keys"
        ] = list(
            splits.keys()
        )

        examples = {}

        for split in [
            "train",
            "valid",
            "test"
        ]:
            value = splits.get(
                split
            )

            if value is None:
                continue

            entry = {
                "type": type(
                    value
                ).__name__,
                "length": len(
                    value
                )
            }

            if isinstance(
                value,
                list
            ):
                entry[
                    "first_two"
                ] = value[
                    :2
                ]

            elif isinstance(
                value,
                dict
            ):
                keys = list(
                    value.keys()
                )

                entry[
                    "first_keys"
                ] = keys[
                    :2
                ]

                entry[
                    "first_values"
                ] = {
                    key: value[
                        key
                    ]
                    for key in keys[
                        :2
                    ]
                }

            examples[
                split
            ] = entry

        result[
            "examples"
        ] = examples

    return result


device = torch.device(
    "cuda:0"
)


train_dataset = CSEREvidenceDataset(
    "train"
)

valid_dataset = CSEREvidenceDataset(
    "valid"
)


collate = make_collate(
    train_dataset.text_dim,
    train_dataset.audio_dim,
    train_dataset.vision_dim
)


train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    collate_fn=collate
)


valid_loader = DataLoader(
    valid_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    collate_fn=collate
)


model = make_model(
    train_dataset,
    device
)


checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False
)


model.load_state_dict(
    checkpoint[
        "model"
    ]
)


text_cache = torch.load(
    TEXT_CACHE,
    map_location="cpu",
    weights_only=False
)[
    "splits"
]


av_cache = torch.load(
    AV_CACHE,
    map_location="cpu",
    weights_only=False
)[
    "splits"
]


text_threshold = text_thresholds(
    text_cache
)


vision_threshold = vision_thresholds(
    model,
    train_loader,
    device
)


text_map = make_map(
    text_cache[
        "valid"
    ]
)


av_map = make_map(
    av_cache[
        "valid"
    ]
)


relation_counts = {
    "text": {
        "SUPPORT": 0,
        "CONTRADICT": 0,
        "NEUTRAL": 0,
        "IRRELEVANT": 0
    },
    "vision": {
        "SUPPORT": 0,
        "CONTRADICT": 0,
        "NEUTRAL": 0,
        "IRRELEVANT": 0
    }
}


top_changes = []
bottom_changes = []
top_error_changes = []
bottom_error_changes = []
top_wins = []

exported = []


model.eval()


with torch.no_grad():
    for batch in valid_loader:
        batch = move_batch(
            batch,
            device
        )

        full_output = run_vision(
            model,
            batch,
            batch[
                "vision_mask"
            ]
        )

        prediction = full_output[
            "prediction"
        ]

        contribution = full_output[
            "vision"
        ][
            "contribution"
        ]

        polarity = full_output[
            "vision"
        ][
            "polarity"
        ]

        reliability = full_output[
            "vision"
        ][
            "reliability"
        ]

        attention = full_output[
            "vision"
        ][
            "attention"
        ]

        vision_mask = batch[
            "vision_mask"
        ]

        top_mask = vision_mask.clone()
        bottom_mask = vision_mask.clone()

        top_indices = []
        bottom_indices = []

        for i in range(
            vision_mask.shape[
                0
            ]
        ):
            valid = torch.where(
                vision_mask[
                    i
                ]
            )[0]

            if len(
                valid
            ) == 0:
                top_indices.append(
                    None
                )

                bottom_indices.append(
                    None
                )

                continue

            values = contribution[
                i,
                valid
            ].abs()

            top_index = int(
                valid[
                    torch.argmax(
                        values
                    )
                ]
            )

            bottom_index = int(
                valid[
                    torch.argmin(
                        values
                    )
                ]
            )

            top_indices.append(
                top_index
            )

            bottom_indices.append(
                bottom_index
            )

            top_mask[
                i,
                top_index
            ] = False

            bottom_mask[
                i,
                bottom_index
            ] = False

        top_prediction = run_vision(
            model,
            batch,
            top_mask
        )[
            "prediction"
        ]

        bottom_prediction = run_vision(
            model,
            batch,
            bottom_mask
        )[
            "prediction"
        ]

        for i, raw_id in enumerate(
            batch[
                "ids"
            ]
        ):
            sample_id = str(
                raw_id
            )

            y = float(
                batch[
                    "label"
                ][
                    i
                ].cpu()
            )

            pred = float(
                prediction[
                    i
                ].cpu()
            )

            pred_top = float(
                top_prediction[
                    i
                ].cpu()
            )

            pred_bottom = float(
                bottom_prediction[
                    i
                ].cpu()
            )

            top_change = abs(
                pred
                - pred_top
            )

            bottom_change = abs(
                pred
                - pred_bottom
            )

            top_changes.append(
                top_change
            )

            bottom_changes.append(
                bottom_change
            )

            top_error_change = (
                abs(
                    y
                    - pred_top
                )
                - abs(
                    y
                    - pred
                )
            )

            bottom_error_change = (
                abs(
                    y
                    - pred_bottom
                )
                - abs(
                    y
                    - pred
                )
            )

            top_error_changes.append(
                top_error_change
            )

            bottom_error_changes.append(
                bottom_error_change
            )

            top_wins.append(
                float(
                    top_change
                    > bottom_change
                )
            )

            text_nodes = []

            for node in text_map[
                sample_id
            ][
                "metadata"
            ]:
                q = float(
                    node[
                        "relevance_q"
                    ]
                )

                v = float(
                    node[
                        "valence_v"
                    ]
                )

                r = float(
                    node[
                        "reliability_r"
                    ]
                )

                strength = (
                    q
                    * r
                )

                label = relation(
                    strength,
                    v,
                    pred,
                    text_threshold[
                        "relevance"
                    ],
                    text_threshold[
                        "neutral"
                    ]
                )

                relation_counts[
                    "text"
                ][
                    label
                ] += 1

                text_nodes.append(
                    {
                        "surface": node[
                            "surface"
                        ],
                        "canonical": node[
                            "canonical"
                        ],
                        "type": node[
                            "type"
                        ],
                        "q": q,
                        "v": v,
                        "r": r,
                        "strength": strength,
                        "relation": label
                    }
                )

            vision_nodes = []

            count = int(
                vision_mask[
                    i
                ].sum().cpu()
            )

            source_nodes = av_map[
                sample_id
            ][
                "vision_nodes"
            ]

            for j in range(
                count
            ):
                source = source_nodes[
                    j
                ]

                node_contribution = float(
                    contribution[
                        i,
                        j
                    ].cpu()
                )

                node_polarity = float(
                    polarity[
                        i,
                        j
                    ].cpu()
                )

                node_reliability = float(
                    reliability[
                        i,
                        j
                    ].cpu()
                )

                node_attention = float(
                    attention[
                        i,
                        j
                    ].cpu()
                )

                strength = abs(
                    node_contribution
                )

                label = relation(
                    strength,
                    node_polarity,
                    pred,
                    vision_threshold[
                        "relevance"
                    ],
                    vision_threshold[
                        "neutral"
                    ]
                )

                relation_counts[
                    "vision"
                ][
                    label
                ] += 1

                vision_nodes.append(
                    {
                        "segment_index": int(
                            source[
                                "segment_index"
                            ]
                        ),
                        "start_fraction": float(
                            source[
                                "start_fraction"
                            ]
                        ),
                        "end_fraction": float(
                            source[
                                "end_fraction"
                            ]
                        ),
                        "attention": node_attention,
                        "reliability": node_reliability,
                        "polarity": node_polarity,
                        "contribution": node_contribution,
                        "strength": strength,
                        "relation": label
                    }
                )

            exported.append(
                {
                    "id": sample_id,
                    "label": y,
                    "b0_prediction": float(
                        batch[
                            "base_prediction"
                        ][
                            i
                        ].cpu()
                    ),
                    "vision_prediction": pred,
                    "text_evidence": text_nodes,
                    "vision_evidence": vision_nodes,
                    "faithfulness": {
                        "top_segment": top_indices[
                            i
                        ],
                        "bottom_segment": bottom_indices[
                            i
                        ],
                        "top_prediction_change": (
                            top_change
                        ),
                        "bottom_prediction_change": (
                            bottom_change
                        ),
                        "top_error_change": (
                            top_error_change
                        ),
                        "bottom_error_change": (
                            bottom_error_change
                        )
                    }
                }
            )


top_changes = np.asarray(
    top_changes
)


bottom_changes = np.asarray(
    bottom_changes
)


top_error_changes = np.asarray(
    top_error_changes
)


bottom_error_changes = np.asarray(
    bottom_error_changes
)


faithfulness = {
    "samples": len(
        exported
    ),
    "mean_top_prediction_change": float(
        top_changes.mean()
    ),
    "mean_bottom_prediction_change": float(
        bottom_changes.mean()
    ),
    "top_bottom_change_ratio": float(
        top_changes.mean()
        / (
            bottom_changes.mean()
            + 1e-12
        )
    ),
    "fraction_top_gt_bottom": float(
        np.mean(
            top_wins
        )
    ),
    "mean_top_removal_error_change": float(
        top_error_changes.mean()
    ),
    "mean_bottom_removal_error_change": float(
        bottom_error_changes.mean()
    ),
    "fraction_top_removal_worsens": float(
        np.mean(
            top_error_changes > 0
        )
    ),
    "fraction_bottom_removal_worsens": float(
        np.mean(
            bottom_error_changes > 0
        )
    )
}


schema = context_schema()


with (
    OUT_DIR
    / "validation_evidence_graph_ready.json"
).open(
    "w"
) as f:
    json.dump(
        {
            "text_thresholds": (
                text_threshold
            ),
            "vision_thresholds": (
                vision_threshold
            ),
            "samples": exported
        },
        f,
        indent=2
    )


with (
    OUT_DIR
    / "vision_faithfulness_context_audit.json"
).open(
    "w"
) as f:
    json.dump(
        {
            "text_thresholds": (
                text_threshold
            ),
            "vision_thresholds": (
                vision_threshold
            ),
            "faithfulness": (
                faithfulness
            ),
            "relation_counts": (
                relation_counts
            ),
            "context_schema": (
                schema
            )
        },
        f,
        indent=2
    )


print(
    "=" * 72
)

print(
    "TRAIN-DERIVED RELATION THRESHOLDS"
)

print(
    "=" * 72
)

print(
    json.dumps(
        {
            "text": text_threshold,
            "vision": vision_threshold
        },
        indent=2
    )
)


print()
print(
    "=" * 72
)

print(
    "VISION FAITHFULNESS"
)

print(
    "=" * 72
)

print(
    json.dumps(
        faithfulness,
        indent=2
    )
)


print()
print(
    "RELATION COUNTS"
)

print(
    json.dumps(
        relation_counts,
        indent=2
    )
)


print()
print(
    "=" * 72
)

print(
    "EXACT CONTEXT SCHEMA"
)

print(
    "=" * 72
)

print(
    json.dumps(
        schema,
        indent=2
    )[
        :20000
    ]
)
