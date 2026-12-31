import csv
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


ROOT = Path(
    "/home/insuper/CSER-Net"
)

sys.path.insert(
    0,
    str(ROOT)
)


from data.loaders.mmsa_pickle import (
    MMSAPickleDataset
)

from models.bert_tav_regression import (
    BertTAVRegression
)

from scripts.chsims_semantic_utils_frozen_v3 import (
    align_to_stored,
    extract_candidates,
    attach_token_indices,
)

from scripts.train_chsims_oof_vision_residual import (
    SelectiveVisionResidual,
    vision_features,
)


DATA_PATH = (
    "/home/insuper/CSER_DATA/"
    "processed/CHSIMS/unaligned_39.pkl"
)

BERT_PATH = (
    "/home/insuper/CSER_DATA/"
    "pretrained/bert-base-chinese"
)

BASE_CHECKPOINT = (
    ROOT
    / "outputs/chsims_oof/base_seed_42/"
      "full_train_checkpoint.pt"
)

RESIDUAL_ROOT = (
    ROOT
    / "outputs/chsims_oof/selective_vision"
)

FROZEN_TEST_CSV = (
    ROOT
    / "outputs/chsims_oof/"
      "frozen_vision_test/predictions.csv"
)

OUT_ROOT = (
    ROOT
    / "outputs/chsims_semantic/qvr"
)

SEEDS = [
    1,
    42,
    2026
]

PERTURBATIONS = [
    "mask",
    "unk",
    "attention_drop"
]

CLIP_MIN = -1.0
CLIP_MAX = 1.0


def clean_text(value):
    if isinstance(
        value,
        bytes
    ):
        return value.decode(
            "utf-8",
            errors="ignore"
        )

    return str(
        value
    )


def reliability_from_effects(
    effects
):
    # Exact transferred robust-text rule.
    effects = np.asarray(
        effects,
        dtype=float
    )

    active = (
        np.abs(
            effects
        )
        >= 0.01
    )

    coverage = float(
        np.mean(
            active
        )
    )

    if not np.any(
        active
    ):
        return 0.0

    active_effects = (
        effects[
            active
        ]
    )

    signs = np.sign(
        active_effects
    )

    sign_agreement = float(
        abs(
            signs.mean()
        )
    )

    center = float(
        np.median(
            effects
        )
    )

    magnitude = float(
        np.median(
            np.abs(
                effects
            )
        )
    )

    dispersion = float(
        np.median(
            np.abs(
                effects
                - center
            )
        )
    )

    stability = math.exp(
        -dispersion
        / (
            magnitude
            + 0.05
        )
    )

    reliability = (
        coverage
        * sign_agreement
        * stability
    )

    return float(
        np.clip(
            reliability,
            0.0,
            1.0
        )
    )


def load_base_model(
    dataset,
    device
):
    model = BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=(
            dataset.audio.shape[
                -1
            ]
        ),
        vision_dim=(
            dataset.vision.shape[
                -1
            ]
        ),
        dropout=0.3
    ).to(
        device
    )

    checkpoint = torch.load(
        BASE_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    model.eval()

    return (
        model,
        checkpoint
    )


def load_residual(
    seed,
    device
):
    path = (
        RESIDUAL_ROOT
        / f"seed_{seed}"
        / "checkpoint.pt"
    )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    model = SelectiveVisionResidual(
        feature_dim=int(
            checkpoint[
                "feature_dim"
            ]
        ),
        hidden_dim=128,
        dropout=0.2
    ).to(
        device
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    model.eval()

    return (
        model,
        checkpoint
    )


def encode_original_tokens(
    model,
    stored,
    device
):
    x = stored.unsqueeze(
        0
    ).to(
        device
    )

    input_ids = x[
        :,
        0,
        :
    ].long()

    attention_mask = x[
        :,
        1,
        :
    ].long()

    token_type_ids = x[
        :,
        2,
        :
    ].long()

    with torch.no_grad():
        hidden = model.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        ).last_hidden_state

        projected = (
            model.text_proj(
                hidden
            )
        )

        target = (
            model.text_proj(
                hidden[
                    :,
                    0,
                    :
                ]
            )
        )

    return (
        projected[
            0
        ].detach().cpu(),
        target[
            0
        ].detach().cpu()
    )


def make_variants(
    stored,
    nodes,
    mask_id,
    unk_id
):
    variants = [
        stored.clone()
    ]

    mapping = [
        (
            -1,
            "original"
        )
    ]

    for node_index, node in enumerate(
        nodes
    ):
        indices = node[
            "token_indices"
        ]

        masked = stored.clone()

        masked[
            0,
            indices
        ] = int(
            mask_id
        )

        variants.append(
            masked
        )

        mapping.append(
            (
                node_index,
                "mask"
            )
        )

        unknown = stored.clone()

        unknown[
            0,
            indices
        ] = int(
            unk_id
        )

        variants.append(
            unknown
        )

        mapping.append(
            (
                node_index,
                "unk"
            )
        )

        dropped = stored.clone()

        dropped[
            1,
            indices
        ] = 0

        variants.append(
            dropped
        )

        mapping.append(
            (
                node_index,
                "attention_drop"
            )
        )

    return (
        torch.stack(
            variants
        ),
        mapping
    )


def predict_b0_variants(
    model,
    item,
    variants,
    device
):
    count = variants.shape[
        0
    ]

    audio = item[
        "audio"
    ].unsqueeze(
        0
    ).repeat(
        count,
        1,
        1
    ).to(
        device
    )

    vision = item[
        "vision"
    ].unsqueeze(
        0
    ).repeat(
        count,
        1,
        1
    ).to(
        device
    )

    audio_length_value = int(
        item[
            "audio_length"
        ]
    )

    vision_length_value = int(
        item[
            "vision_length"
        ]
    )

    audio_lengths = torch.full(
        (
            count,
        ),
        audio_length_value,
        dtype=torch.long,
        device=device
    )

    vision_lengths = torch.full(
        (
            count,
        ),
        vision_length_value,
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        prediction = model(
            variants.to(
                device
            ),
            audio,
            vision,
            audio_lengths,
            vision_lengths
        )

    return (
        prediction.clamp(
            CLIP_MIN,
            CLIP_MAX
        )
    )


def final_predictions(
    residual_model,
    residual_checkpoint,
    base_predictions,
    raw_vision,
    raw_mask,
    device
):
    mean = torch.as_tensor(
        residual_checkpoint[
            "feature_mean"
        ],
        dtype=torch.float32,
        device=device
    )

    std = torch.as_tensor(
        residual_checkpoint[
            "feature_std"
        ],
        dtype=torch.float32,
        device=device
    )

    vision = torch.as_tensor(
        raw_vision,
        dtype=torch.float32,
        device=device
    )

    mask = torch.as_tensor(
        raw_mask,
        dtype=torch.bool,
        device=device
    )

    vision = (
        vision
        - mean.unsqueeze(
            0
        )
    ) / std.unsqueeze(
        0
    )

    vision = vision.clone()

    vision[
        ~mask
    ] = 0.0

    count = base_predictions.shape[
        0
    ]

    vision = (
        vision.unsqueeze(
            0
        ).repeat(
            count,
            1,
            1
        )
    )

    mask = (
        mask.unsqueeze(
            0
        ).repeat(
            count,
            1
        )
    )

    with torch.no_grad():
        output = residual_model(
            base_predictions,
            vision,
            mask
        )

        prediction = output[
            "prediction"
        ].clamp(
            CLIP_MIN,
            CLIP_MAX
        )

    return prediction


def build_span_embeddings(
    projected_tokens,
    nodes
):
    span_embeddings = []

    for node in nodes:
        indices = node[
            "token_indices"
        ]

        span = projected_tokens[
            indices,
            :
        ].mean(
            dim=0
        )

        span = F.normalize(
            span,
            p=2,
            dim=0
        )

        span_embeddings.append(
            span
        )

    if span_embeddings:
        return torch.stack(
            span_embeddings
        ).to(
            torch.float16
        )

    return torch.empty(
        0,
        256,
        dtype=torch.float16
    )


def make_effect_rows(
    nodes,
    mapping,
    predictions
):
    original = float(
        predictions[
            0
        ]
    )

    by_node = {
        i: {}
        for i in range(
            len(
                nodes
            )
        )
    }

    for position, (
        node_index,
        perturbation
    ) in enumerate(
        mapping
    ):
        if node_index < 0:
            continue

        prediction = float(
            predictions[
                position
            ]
        )

        by_node[
            node_index
        ][
            perturbation
        ] = (
            original
            - prediction
        )

    scalar_features = []

    metadata = []

    robust_abs_values = []

    for node_index, node in enumerate(
        nodes
    ):
        effects = [
            by_node[
                node_index
            ][
                "mask"
            ],
            by_node[
                node_index
            ][
                "unk"
            ],
            by_node[
                node_index
            ][
                "attention_drop"
            ]
        ]

        robust_effect = float(
            np.median(
                effects
            )
        )

        robust_abs = float(
            np.median(
                np.abs(
                    effects
                )
            )
        )

        reliability = (
            reliability_from_effects(
                effects
            )
        )

        robust_abs_values.append(
            robust_abs
        )

        row = dict(
            node
        )

        row.update(
            {
                "original_final_prediction": (
                    original
                ),
                "mask_effect": float(
                    effects[
                        0
                    ]
                ),
                "unk_effect": float(
                    effects[
                        1
                    ]
                ),
                "attention_drop_effect": float(
                    effects[
                        2
                    ]
                ),
                "robust_effect": (
                    robust_effect
                ),
                "robust_absolute_effect": (
                    robust_abs
                ),
                "perturbation_reliability": (
                    reliability
                )
            }
        )

        metadata.append(
            row
        )

        scalar_features.append(
            [
                float(
                    effects[
                        0
                    ]
                ),
                float(
                    effects[
                        1
                    ]
                ),
                float(
                    effects[
                        2
                    ]
                ),
                robust_effect,
                robust_abs,
                reliability
            ]
        )

    if scalar_features:
        scalar_features = (
            torch.tensor(
                scalar_features,
                dtype=torch.float32
            )
        )
    else:
        scalar_features = (
            torch.empty(
                0,
                6,
                dtype=torch.float32
            )
        )

    return (
        scalar_features,
        metadata,
        robust_abs_values
    )


def process_split(
    split,
    raw_data,
    tokenizer,
    base_model,
    residual_models,
    residual_checkpoints,
    device
):
    dataset = MMSAPickleDataset(
        DATA_PATH,
        split
    )

    (
        raw_vision_features,
        raw_vision_masks
    ) = vision_features(
        dataset
    )

    outputs = {
        seed: []
        for seed in SEEDS
    }

    robust_abs_values = {
        seed: []
        for seed in SEEDS
    }

    alignment_counts = Counter()

    node_counts = []

    unaligned_nodes = 0

    for index in range(
        len(
            dataset
        )
    ):
        item = dataset[
            index
        ]

        stored = item[
            "text_bert"
        ].long()

        raw_text = clean_text(
            raw_data[
                split
            ][
                "raw_text"
            ][
                index
            ]
        )

        alignment = (
            align_to_stored(
                raw_text,
                stored,
                tokenizer
            )
        )

        status = alignment[
            "status"
        ]

        alignment_counts[
            status
        ] += 1

        if status == "unresolved":
            raise RuntimeError(
                "UNRESOLVED TOKEN ALIGNMENT: "
                f"{split} index={index} "
                f"id={item['id']}"
            )

        candidates = (
            extract_candidates(
                alignment[
                    "model_text"
                ]
            )
        )

        (
            nodes,
            missed
        ) = attach_token_indices(
            candidates,
            alignment[
                "offsets"
            ],
            stored
        )

        unaligned_nodes += (
            missed
        )

        node_counts.append(
            len(
                nodes
            )
        )

        (
            projected_tokens,
            target_embedding
        ) = encode_original_tokens(
            base_model,
            stored,
            device
        )

        span_embeddings = (
            build_span_embeddings(
                projected_tokens,
                nodes
            )
        )

        type_ids = torch.tensor(
            [
                0
                if node[
                    "type"
                ] == "content"
                else 1
                for node in nodes
            ],
            dtype=torch.long
        )

        (
            variants,
            mapping
        ) = make_variants(
            stored,
            nodes,
            tokenizer.mask_token_id,
            tokenizer.unk_token_id
        )

        base_predictions = (
            predict_b0_variants(
                base_model,
                item,
                variants,
                device
            )
        )

        for seed in SEEDS:
            final = final_predictions(
                residual_models[
                    seed
                ],
                residual_checkpoints[
                    seed
                ],
                base_predictions,
                raw_vision_features[
                    index
                ],
                raw_vision_masks[
                    index
                ],
                device
            )

            (
                scalar_features,
                metadata,
                sample_robust_abs
            ) = make_effect_rows(
                nodes,
                mapping,
                final.detach().cpu()
            )

            robust_abs_values[
                seed
            ].extend(
                sample_robust_abs
            )

            outputs[
                seed
            ].append(
                {
                    "id": str(
                        item[
                            "id"
                        ]
                    ),
                    "raw_text": (
                        raw_text
                    ),
                    "model_text": (
                        alignment[
                            "model_text"
                        ]
                    ),
                    "alignment_status": (
                        status
                    ),
                    "removed_suffix": (
                        alignment[
                            "removed_suffix"
                        ]
                    ),
                    "label": float(
                        item[
                            "label"
                        ]
                    ),
                    "original_base_prediction": float(
                        base_predictions[
                            0
                        ].detach().cpu()
                    ),
                    "original_final_prediction": float(
                        final[
                            0
                        ].detach().cpu()
                    ),
                    "target_embedding": (
                        target_embedding
                        .to(
                            torch.float16
                        )
                    ),
                    "span_embeddings": (
                        span_embeddings
                    ),
                    "scalar_features": (
                        scalar_features
                    ),
                    "type_ids": (
                        type_ids
                    ),
                    "metadata": (
                        metadata
                    )
                }
            )

        if (
            index + 1
        ) % 100 == 0:
            print(
                f"{split}: "
                f"{index + 1}/"
                f"{len(dataset)}",
                flush=True
            )

    counts = np.asarray(
        node_counts,
        dtype=float
    )

    split_stats = {
        "samples": len(
            dataset
        ),
        "alignment_counts": dict(
            alignment_counts
        ),
        "unaligned_nodes": int(
            unaligned_nodes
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
        "maximum_nodes_per_sample": int(
            counts.max()
        )
    }

    return (
        outputs,
        robust_abs_values,
        split_stats
    )


def add_qvr(
    samples,
    tau
):
    q_values = []
    v_values = []
    r_values = []

    for sample in samples:
        scalars = sample[
            "scalar_features"
        ]

        if scalars.shape[
            0
        ] == 0:
            sample[
                "q"
            ] = torch.empty(
                0,
                dtype=torch.float32
            )

            sample[
                "v"
            ] = torch.empty(
                0,
                dtype=torch.float32
            )

            sample[
                "r"
            ] = torch.empty(
                0,
                dtype=torch.float32
            )

            continue

        robust_effect = (
            scalars[
                :,
                3
            ]
        )

        robust_abs = (
            scalars[
                :,
                4
            ]
        )

        reliability = (
            scalars[
                :,
                5
            ]
        )

        q = (
            1.0
            - torch.exp(
                -robust_abs
                / tau
            )
        )

        v = torch.tanh(
            robust_effect
            / tau
        )

        r = reliability.clamp(
            0.0,
            1.0
        )

        sample[
            "q"
        ] = q

        sample[
            "v"
        ] = v

        sample[
            "r"
        ] = r

        for index, node in enumerate(
            sample[
                "metadata"
            ]
        ):
            node[
                "relevance_q"
            ] = float(
                q[
                    index
                ]
            )

            node[
                "valence_v"
            ] = float(
                v[
                    index
                ]
            )

            node[
                "reliability_r"
            ] = float(
                r[
                    index
                ]
            )

            node[
                "evidence_strength"
            ] = float(
                q[
                    index
                ]
                * r[
                    index
                ]
            )

            node[
                "signed_contribution"
            ] = float(
                q[
                    index
                ]
                * r[
                    index
                ]
                * v[
                    index
                ]
            )

        q_values.extend(
            q.tolist()
        )

        v_values.extend(
            v.tolist()
        )

        r_values.extend(
            r.tolist()
        )

    return {
        "mean_q": float(
            np.mean(
                q_values
            )
            if q_values
            else 0.0
        ),
        "mean_abs_v": float(
            np.mean(
                np.abs(
                    v_values
                )
            )
            if v_values
            else 0.0
        ),
        "mean_r": float(
            np.mean(
                r_values
            )
            if r_values
            else 0.0
        ),
        "median_r": float(
            np.median(
                r_values
            )
            if r_values
            else 0.0
        )
    }


def verify_frozen_test(
    seed_outputs
):
    if not FROZEN_TEST_CSV.exists():
        raise FileNotFoundError(
            FROZEN_TEST_CSV
        )

    expected = {}

    with FROZEN_TEST_CSV.open(
        newline=""
    ) as f:
        reader = csv.DictReader(
            f
        )

        for row in reader:
            expected[
                row[
                    "id"
                ]
            ] = row

    report = {}

    for seed in SEEDS:
        maximum = 0.0

        key = (
            f"vision_seed_{seed}"
        )

        for sample in seed_outputs[
            seed
        ]:
            sample_id = sample[
                "id"
            ]

            if sample_id not in expected:
                raise RuntimeError(
                    "Frozen-test ID missing: "
                    f"{sample_id}"
                )

            reference = float(
                expected[
                    sample_id
                ][
                    key
                ]
            )

            observed = float(
                sample[
                    "original_final_prediction"
                ]
            )

            difference = abs(
                observed
                - reference
            )

            maximum = max(
                maximum,
                difference
            )

        report[
            str(
                seed
            )
        ] = {
            "max_abs_difference": (
                maximum
            ),
            "pass": bool(
                maximum
                <= 1e-5
            )
        }

        if maximum > 1e-5:
            raise RuntimeError(
                "Frozen final predictor "
                "reproduction failed for "
                f"seed {seed}: {maximum}"
            )

    return report


def strongest_train_examples(
    samples,
    limit=12
):
    rows = []

    for sample in samples:
        for node in sample[
            "metadata"
        ]:
            rows.append(
                {
                    "id": sample[
                        "id"
                    ],
                    "text": sample[
                        "raw_text"
                    ],
                    "type": node[
                        "type"
                    ],
                    "surface": node[
                        "surface"
                    ],
                    "q": node[
                        "relevance_q"
                    ],
                    "v": node[
                        "valence_v"
                    ],
                    "r": node[
                        "reliability_r"
                    ],
                    "strength": node[
                        "evidence_strength"
                    ],
                    "signed_contribution": node[
                        "signed_contribution"
                    ]
                }
            )

    rows = sorted(
        rows,
        key=lambda x: x[
            "strength"
        ],
        reverse=True
    )

    return rows[
        :limit
    ]


def main():
    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "DEVICE:",
        device
    )

    with open(
        DATA_PATH,
        "rb"
    ) as f:
        raw_data = pickle.load(
            f
        )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            BERT_PATH,
            local_files_only=True,
            use_fast=True
        )
    )

    if tokenizer.mask_token_id is None:
        raise RuntimeError(
            "Tokenizer has no MASK token"
        )

    if tokenizer.unk_token_id is None:
        raise RuntimeError(
            "Tokenizer has no UNK token"
        )

    train_dataset = (
        MMSAPickleDataset(
            DATA_PATH,
            "train"
        )
    )

    (
        base_model,
        base_checkpoint
    ) = load_base_model(
        train_dataset,
        device
    )

    residual_models = {}

    residual_checkpoints = {}

    for seed in SEEDS:
        (
            model,
            checkpoint
        ) = load_residual(
            seed,
            device
        )

        residual_models[
            seed
        ] = model

        residual_checkpoints[
            seed
        ] = checkpoint

    all_outputs = {
        seed: {}
        for seed in SEEDS
    }

    train_robust_abs = {
        seed: []
        for seed in SEEDS
    }

    common_stats = {}

    for split in [
        "train",
        "valid",
        "test"
    ]:
        print()
        print(
            "=" * 70
        )

        print(
            "PROCESSING:",
            split
        )

        (
            outputs,
            robust_abs_values,
            split_stats
        ) = process_split(
            split,
            raw_data,
            tokenizer,
            base_model,
            residual_models,
            residual_checkpoints,
            device
        )

        common_stats[
            split
        ] = split_stats

        for seed in SEEDS:
            all_outputs[
                seed
            ][
                split
            ] = outputs[
                seed
            ]

            if split == "train":
                train_robust_abs[
                    seed
                ].extend(
                    robust_abs_values[
                        seed
                    ]
                )

    frozen_reproduction = (
        verify_frozen_test(
            {
                seed: (
                    all_outputs[
                        seed
                    ][
                        "test"
                    ]
                )
                for seed in SEEDS
            }
        )
    )

    summary = {
        "dataset": "chsims",
        "protocol": (
            "frozen_v3_semantic_nodes_"
            "plus_three_perturbation_"
            "final_predictor_consensus"
        ),
        "candidate_rules": (
            "frozen_v3_train_only"
        ),
        "perturbations": (
            PERTURBATIONS
        ),
        "effect_definition": (
            "original_final_prediction"
            "_minus_perturbed_final_prediction"
        ),
        "tau_source": (
            "train_median_robust_absolute_effect"
        ),
        "q_definition": (
            "1-exp(-robust_abs/tau)"
        ),
        "v_definition": (
            "tanh(robust_effect/tau)"
        ),
        "r_definition": (
            "perturbation_sign_magnitude_stability"
        ),
        "reliability_active_threshold": (
            0.01
        ),
        "base_checkpoint": str(
            BASE_CHECKPOINT
        ),
        "base_train_epochs": (
            base_checkpoint.get(
                "epochs"
            )
        ),
        "residual_seeds": (
            SEEDS
        ),
        "split_stats": (
            common_stats
        ),
        "frozen_test_reproduction": (
            frozen_reproduction
        ),
        "seeds": {}
    }

    for seed in SEEDS:
        values = np.asarray(
            train_robust_abs[
                seed
            ],
            dtype=float
        )

        if values.size == 0:
            raise RuntimeError(
                "No TRAIN robust effects "
                f"for seed {seed}"
            )

        tau = float(
            np.median(
                values
            )
        )

        tau = max(
            tau,
            1e-6
        )

        seed_stats = {}

        for split in [
            "train",
            "valid",
            "test"
        ]:
            seed_stats[
                split
            ] = add_qvr(
                all_outputs[
                    seed
                ][
                    split
                ],
                tau
            )

        output_path = (
            OUT_ROOT
            / f"seed_{seed}.pt"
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
                    "three_perturbation_"
                    "consensus_on_frozen_"
                    "final_predictor"
                ),
                "candidate_protocol": (
                    "frozen_v3"
                ),
                "perturbations": (
                    PERTURBATIONS
                ),
                "tau_source": (
                    "train_median_"
                    "robust_absolute_effect"
                ),
                "tau": (
                    tau
                ),
                "q_definition": (
                    "1-exp(-robust_abs/tau)"
                ),
                "v_definition": (
                    "tanh(robust_effect/tau)"
                ),
                "r_definition": (
                    "perturbation_sign_"
                    "magnitude_stability"
                ),
                "scalar_feature_order": [
                    "mask_effect",
                    "unk_effect",
                    "attention_drop_effect",
                    "robust_effect",
                    "robust_absolute_effect",
                    "perturbation_reliability"
                ],
                "type_mapping": {
                    "content": 0,
                    "appraisal": 1
                },
                "splits": (
                    all_outputs[
                        seed
                    ]
                )
            },
            output_path
        )

        examples = (
            strongest_train_examples(
                all_outputs[
                    seed
                ][
                    "train"
                ]
            )
        )

        summary[
            "seeds"
        ][
            str(
                seed
            )
        ] = {
            "tau": (
                tau
            ),
            "train_robust_abs_mean": float(
                values.mean()
            ),
            "train_robust_abs_median": float(
                np.median(
                    values
                )
            ),
            "train_fraction_robust_abs_ge_001": float(
                np.mean(
                    values
                    >= 0.01
                )
            ),
            "qvr_stats": (
                seed_stats
            ),
            "strongest_train_examples": (
                examples
            ),
            "output": str(
                output_path
            )
        }

    summary_path = (
        OUT_ROOT
        / "qvr_summary.json"
    )

    summary_path.write_text(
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
        "CH-SIMS FINAL Q/V/R SUMMARY"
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
        summary_path
    )

    print()
    print(
        "CANDIDATE RULES: FROZEN"
    )

    print(
        "PREDICTIVE ARCHITECTURE: FROZEN"
    )

    print(
        "NO MODEL SELECTION WAS PERFORMED."
    )


if __name__ == "__main__":
    main()
