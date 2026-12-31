import argparse
import gzip
import json
import pickle
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from models.bert_tav_regression import BertTAVRegression


DATA_PATH = (
    "/home/insuper/CSER_DATA/"
    "processed/MOSEI/unaligned_50.pkl"
)

BERT_PATH = (
    "/home/insuper/CSER_DATA/"
    "pretrained/bert-base-uncased"
)

SEEDS = [
    1,
    12,
    42,
    111,
    2026
]

RELATIONS = [
    "IRRELEVANT",
    "NEUTRAL",
    "SUPPORT",
    "CONTRADICT"
]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_text(value):
    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="ignore"
        )

    return str(value)


def cache_path(seed):
    return (
        ROOT
        / "data/evidence/mosei"
        / f"seed_{seed}"
        / "robust.pt"
    )


def checkpoint_path(seed):
    return (
        ROOT
        / "outputs/baseline_bert/mosei"
        / f"seed_{seed}"
        / "checkpoint.pt"
    )


def output_dir(seed):
    return (
        ROOT
        / "outputs/mosei_semantic_explanations"
        / f"seed_{seed}"
    )


def load_model(dataset, seed, device):
    model = BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=dataset.audio.shape[-1],
        vision_dim=dataset.vision.shape[-1],
        dropout=0.3
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path(seed),
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    model.eval()

    return model


def derive_thresholds(train_samples):
    strengths = []
    valences = []

    for sample in train_samples:
        q = sample["q"].float().numpy()
        v = sample["v"].float().numpy()
        r = sample["r"].float().numpy()

        if len(q) == 0:
            continue

        strength = q * r

        strengths.extend(
            strength[
                strength > 0
            ].tolist()
        )

        absolute_valence = np.abs(v)

        valences.extend(
            absolute_valence[
                absolute_valence > 0
            ].tolist()
        )

    if not strengths:
        raise RuntimeError(
            "No positive train evidence strengths"
        )

    if not valences:
        raise RuntimeError(
            "No positive train valence values"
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

    return relevance, neutral


def relation_label(
    strength,
    valence,
    prediction,
    relevance_threshold,
    neutral_threshold
):
    if strength <= relevance_threshold:
        return "IRRELEVANT"

    if abs(valence) <= neutral_threshold:
        return "NEUTRAL"

    if (
        valence
        * prediction
        > 0
    ):
        return "SUPPORT"

    return "CONTRADICT"


def tokenize_text(
    tokenizer,
    text,
    sequence_length
):
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=sequence_length,
        return_tensors="pt"
    )

    token_type_ids = encoded.get(
        "token_type_ids"
    )

    if token_type_ids is None:
        token_type_ids = torch.zeros_like(
            encoded["input_ids"]
        )

    return torch.stack(
        [
            encoded["input_ids"][0],
            encoded["attention_mask"][0],
            token_type_ids[0]
        ],
        dim=0
    ).long()


def delete_span(
    text,
    start,
    end
):
    modified = (
        text[:start]
        + " "
        + text[end:]
    )

    modified = re.sub(
        r"\s+",
        " ",
        modified
    )

    return modified.strip()


def node_key(
    sample_id,
    node
):
    return "\t".join(
        [
            str(sample_id),
            str(node["type"]),
            str(node["canonical"]),
            str(node["start"]),
            str(node["end"])
        ]
    )


def flush_variants(
    buffer,
    model,
    device,
    faithfulness_rows
):
    if not buffer:
        return

    text = torch.stack(
        [
            row["text_bert"]
            for row in buffer
        ]
    ).to(
        device
    )

    audio = torch.stack(
        [
            row["audio"]
            for row in buffer
        ]
    ).to(
        device
    )

    vision = torch.stack(
        [
            row["vision"]
            for row in buffer
        ]
    ).to(
        device
    )

    audio_lengths = torch.tensor(
        [
            row["audio_length"]
            for row in buffer
        ],
        dtype=torch.long,
        device=device
    )

    vision_lengths = torch.tensor(
        [
            row["vision_length"]
            for row in buffer
        ],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        predictions = model(
            text,
            audio,
            vision,
            audio_lengths,
            vision_lengths
        ).cpu().numpy()

    for row, prediction in zip(
        buffer,
        predictions
    ):
        key = row["sample_key"]

        faithfulness_rows[
            key
        ][
            "deletions"
        ][
            row["kind"]
        ] = {
            "prediction": float(
                prediction
            ),
            "node_index": int(
                row["node_index"]
            ),
            "relation": row[
                "relation"
            ],
            "valence": float(
                row["valence"]
            ),
            "score": float(
                row["score"]
            )
        }

    buffer.clear()


def summarise_faithfulness(
    rows
):
    top_changes = []
    bottom_changes = []
    random_changes = []

    top_error_changes = []
    bottom_error_changes = []
    random_error_changes = []

    top_gt_bottom = []
    top_gt_random = []

    top_sign_agreement = []
    bottom_sign_agreement = []
    random_sign_agreement = []

    support_direction = []
    contradict_direction = []

    random_distinct_bottom = []

    for row in rows.values():
        deletions = row[
            "deletions"
        ]

        if not all(
            key in deletions
            for key in [
                "top",
                "bottom",
                "random"
            ]
        ):
            continue

        base = float(
            row["base_prediction"]
        )

        label = float(
            row["label"]
        )

        values = {}

        for kind in [
            "top",
            "bottom",
            "random"
        ]:
            item = deletions[
                kind
            ]

            prediction = float(
                item["prediction"]
            )

            change = abs(
                base
                - prediction
            )

            error_change = (
                abs(
                    label
                    - prediction
                )
                - abs(
                    label
                    - base
                )
            )

            deletion_effect = (
                base
                - prediction
            )

            valence = float(
                item["valence"]
            )

            sign_agreement = None

            if (
                abs(
                    deletion_effect
                ) > 1e-12
                and abs(
                    valence
                ) > 1e-12
            ):
                sign_agreement = float(
                    np.sign(
                        deletion_effect
                    )
                    == np.sign(
                        valence
                    )
                )

            values[
                kind
            ] = {
                "change": change,
                "error_change": error_change,
                "effect": deletion_effect,
                "sign_agreement": (
                    sign_agreement
                )
            }

            relation = item[
                "relation"
            ]

            if (
                kind == "top"
                and abs(
                    base
                ) > 1e-12
            ):
                if relation == "SUPPORT":
                    support_direction.append(
                        float(
                            deletion_effect
                            * base
                            > 0
                        )
                    )

                elif relation == "CONTRADICT":
                    contradict_direction.append(
                        float(
                            deletion_effect
                            * base
                            < 0
                        )
                    )

        top_changes.append(
            values[
                "top"
            ][
                "change"
            ]
        )

        bottom_changes.append(
            values[
                "bottom"
            ][
                "change"
            ]
        )

        random_changes.append(
            values[
                "random"
            ][
                "change"
            ]
        )

        top_error_changes.append(
            values[
                "top"
            ][
                "error_change"
            ]
        )

        bottom_error_changes.append(
            values[
                "bottom"
            ][
                "error_change"
            ]
        )

        random_error_changes.append(
            values[
                "random"
            ][
                "error_change"
            ]
        )

        top_gt_bottom.append(
            float(
                values[
                    "top"
                ][
                    "change"
                ]
                > values[
                    "bottom"
                ][
                    "change"
                ]
            )
        )

        top_gt_random.append(
            float(
                values[
                    "top"
                ][
                    "change"
                ]
                > values[
                    "random"
                ][
                    "change"
                ]
            )
        )

        if (
            values[
                "top"
            ][
                "sign_agreement"
            ]
            is not None
        ):
            top_sign_agreement.append(
                values[
                    "top"
                ][
                    "sign_agreement"
                ]
            )

        if (
            values[
                "bottom"
            ][
                "sign_agreement"
            ]
            is not None
        ):
            bottom_sign_agreement.append(
                values[
                    "bottom"
                ][
                    "sign_agreement"
                ]
            )

        if (
            values[
                "random"
            ][
                "sign_agreement"
            ]
            is not None
        ):
            random_sign_agreement.append(
                values[
                    "random"
                ][
                    "sign_agreement"
                ]
            )

        random_distinct_bottom.append(
            float(
                deletions[
                    "random"
                ][
                    "node_index"
                ]
                != deletions[
                    "bottom"
                ][
                    "node_index"
                ]
            )
        )

    if not top_changes:
        return {
            "samples": 0
        }

    def mean(values):
        if not values:
            return None

        return float(
            np.mean(
                values
            )
        )

    top_mean = mean(
        top_changes
    )

    bottom_mean = mean(
        bottom_changes
    )

    random_mean = mean(
        random_changes
    )

    return {
        "samples": len(
            top_changes
        ),
        "mean_top_prediction_change": (
            top_mean
        ),
        "mean_bottom_prediction_change": (
            bottom_mean
        ),
        "mean_random_prediction_change": (
            random_mean
        ),
        "top_bottom_change_ratio": float(
            top_mean
            / (
                bottom_mean
                + 1e-12
            )
        ),
        "top_random_change_ratio": float(
            top_mean
            / (
                random_mean
                + 1e-12
            )
        ),
        "fraction_top_gt_bottom": mean(
            top_gt_bottom
        ),
        "fraction_top_gt_random": mean(
            top_gt_random
        ),
        "mean_top_removal_error_change": mean(
            top_error_changes
        ),
        "mean_bottom_removal_error_change": mean(
            bottom_error_changes
        ),
        "mean_random_removal_error_change": mean(
            random_error_changes
        ),
        "top_deletion_sign_agreement_with_v": mean(
            top_sign_agreement
        ),
        "bottom_deletion_sign_agreement_with_v": mean(
            bottom_sign_agreement
        ),
        "random_deletion_sign_agreement_with_v": mean(
            random_sign_agreement
        ),
        "top_support_direction_consistency": mean(
            support_direction
        ),
        "top_support_count": len(
            support_direction
        ),
        "top_contradict_direction_consistency": mean(
            contradict_direction
        ),
        "top_contradict_count": len(
            contradict_direction
        ),
        "random_distinct_from_bottom_fraction": mean(
            random_distinct_bottom
        )
    }


def analyse_split(
    split,
    seed,
    model,
    tokenizer,
    raw_data,
    robust_samples,
    relevance_threshold,
    neutral_threshold,
    device,
    variant_batch_size
):
    dataset = MMSAPickleDataset(
        DATA_PATH,
        split
    )

    if len(
        dataset
    ) != len(
        robust_samples
    ):
        raise RuntimeError(
            f"{split}: dataset/cache length mismatch"
        )

    rng = np.random.default_rng(
        seed
        + (
            1000
            if split == "valid"
            else 2000
        )
    )

    relation_counts = Counter()

    total_nodes = 0
    relevant_nodes = 0
    samples_with_nodes = 0
    samples_with_relevant = 0

    relation_records = []

    faithfulness_rows = {}
    variant_buffer = []

    case_candidates = []

    for index in range(
        len(
            dataset
        )
    ):
        item = dataset[
            index
        ]

        cached = robust_samples[
            index
        ]

        raw_id = str(
            item["id"]
        )

        cached_id = str(
            cached["id"]
        )

        if raw_id != cached_id:
            raise RuntimeError(
                f"{split} ID mismatch "
                f"{index}: "
                f"{raw_id} != {cached_id}"
            )

        metadata = cached[
            "metadata"
        ]

        q = cached[
            "q"
        ].float().numpy()

        v = cached[
            "v"
        ].float().numpy()

        r = cached[
            "r"
        ].float().numpy()

        if not (
            len(
                metadata
            )
            == len(
                q
            )
            == len(
                v
            )
            == len(
                r
            )
        ):
            raise RuntimeError(
                f"{split} node length mismatch "
                f"for {raw_id}"
            )

        if len(
            metadata
        ) == 0:
            continue

        samples_with_nodes += 1

        base_prediction = float(
            metadata[
                0
            ][
                "base_prediction"
            ]
        )

        label = float(
            item[
                "label"
            ]
        )

        text = clean_text(
            raw_data[
                split
            ][
                "raw_text"
            ][
                index
            ]
        )

        strength = (
            q
            * r
        )

        score = (
            strength
            * np.abs(
                v
            )
        )

        node_rows = []

        relevant_indices = []

        for node_index, node in enumerate(
            metadata
        ):
            relation = relation_label(
                float(
                    strength[
                        node_index
                    ]
                ),
                float(
                    v[
                        node_index
                    ]
                ),
                base_prediction,
                relevance_threshold,
                neutral_threshold
            )

            relation_counts[
                relation
            ] += 1

            total_nodes += 1

            if relation != "IRRELEVANT":
                relevant_nodes += 1
                relevant_indices.append(
                    node_index
                )

            row = {
                "key": node_key(
                    raw_id,
                    node
                ),
                "id": raw_id,
                "type": node[
                    "type"
                ],
                "canonical": node[
                    "canonical"
                ],
                "surface": node[
                    "surface"
                ],
                "start": int(
                    node[
                        "start"
                    ]
                ),
                "end": int(
                    node[
                        "end"
                    ]
                ),
                "q": float(
                    q[
                        node_index
                    ]
                ),
                "v": float(
                    v[
                        node_index
                    ]
                ),
                "r": float(
                    r[
                        node_index
                    ]
                ),
                "strength": float(
                    strength[
                        node_index
                    ]
                ),
                "score": float(
                    score[
                        node_index
                    ]
                ),
                "relation": relation,
                "base_prediction": (
                    base_prediction
                ),
                "label": label
            }

            node_rows.append(
                row
            )

            relation_records.append(
                row
            )

        if relevant_indices:
            samples_with_relevant += 1

        if len(
            relevant_indices
        ) < 2:
            continue

        relevant_scores = np.asarray(
            [
                score[
                    node_index
                ]
                for node_index
                in relevant_indices
            ],
            dtype=float
        )

        top_position = int(
            np.argmax(
                relevant_scores
            )
        )

        bottom_position = int(
            np.argmin(
                relevant_scores
            )
        )

        top_index = relevant_indices[
            top_position
        ]

        bottom_index = relevant_indices[
            bottom_position
        ]

        random_pool = [
            node_index
            for node_index in relevant_indices
            if node_index
            != top_index
        ]

        random_index = int(
            rng.choice(
                random_pool
            )
        )

        sample_key = (
            f"{split}:{index}"
        )

        faithfulness_rows[
            sample_key
        ] = {
            "id": raw_id,
            "label": label,
            "base_prediction": (
                base_prediction
            ),
            "deletions": {}
        }

        selected = {
            "top": top_index,
            "bottom": bottom_index,
            "random": random_index
        }

        for kind, node_index in selected.items():
            node = metadata[
                node_index
            ]

            relation = node_rows[
                node_index
            ][
                "relation"
            ]

            deleted_text = delete_span(
                text,
                int(
                    node[
                        "start"
                    ]
                ),
                int(
                    node[
                        "end"
                    ]
                )
            )

            text_bert = tokenize_text(
                tokenizer,
                deleted_text,
                int(
                    item[
                        "text_bert"
                    ].shape[
                        -1
                    ]
                )
            )

            variant_buffer.append(
                {
                    "sample_key": sample_key,
                    "kind": kind,
                    "node_index": (
                        node_index
                    ),
                    "relation": relation,
                    "valence": float(
                        v[
                            node_index
                        ]
                    ),
                    "score": float(
                        score[
                            node_index
                        ]
                    ),
                    "text_bert": text_bert,
                    "audio": item[
                        "audio"
                    ].float(),
                    "vision": item[
                        "vision"
                    ].float(),
                    "audio_length": int(
                        item[
                            "audio_length"
                        ]
                    ),
                    "vision_length": int(
                        item[
                            "vision_length"
                        ]
                    )
                }
            )

        correct = None

        if abs(
            label
        ) > 1e-12:
            correct = bool(
                (
                    base_prediction
                    > 0
                )
                == (
                    label
                    > 0
                )
            )

        case_candidates.append(
            {
                "id": raw_id,
                "text": text,
                "label": label,
                "base_prediction": (
                    base_prediction
                ),
                "sign_correct": correct,
                "max_score": float(
                    np.max(
                        relevant_scores
                    )
                ),
                "relevant_nodes": [
                    node_rows[
                        node_index
                    ]
                    for node_index
                    in sorted(
                        relevant_indices,
                        key=lambda j: (
                            node_rows[
                                j
                            ][
                                "score"
                            ]
                        ),
                        reverse=True
                    )
                ]
            }
        )

        if len(
            variant_buffer
        ) >= variant_batch_size:
            flush_variants(
                variant_buffer,
                model,
                device,
                faithfulness_rows
            )

    flush_variants(
        variant_buffer,
        model,
        device,
        faithfulness_rows
    )

    faithfulness = summarise_faithfulness(
        faithfulness_rows
    )

    relation_fractions = {}

    for relation in RELATIONS:
        relation_fractions[
            relation
        ] = float(
            relation_counts[
                relation
            ]
            / max(
                total_nodes,
                1
            )
        )

    correct_cases = sorted(
        [
            row
            for row in case_candidates
            if row[
                "sign_correct"
            ] is True
        ],
        key=lambda x: x[
            "max_score"
        ],
        reverse=True
    )[
        :10
    ]

    failure_cases = sorted(
        [
            row
            for row in case_candidates
            if row[
                "sign_correct"
            ] is False
        ],
        key=lambda x: x[
            "max_score"
        ],
        reverse=True
    )[
        :10
    ]

    summary = {
        "samples": len(
            dataset
        ),
        "samples_with_nodes": (
            samples_with_nodes
        ),
        "samples_with_relevant_evidence": (
            samples_with_relevant
        ),
        "total_nodes": total_nodes,
        "relevant_nodes": relevant_nodes,
        "relation_counts": {
            relation: int(
                relation_counts[
                    relation
                ]
            )
            for relation in RELATIONS
        },
        "relation_fractions": (
            relation_fractions
        ),
        "faithfulness": faithfulness
    }

    cases = {
        "correct_high_evidence_cases": (
            correct_cases
        ),
        "failure_high_evidence_cases": (
            failure_cases
        )
    }

    return (
        summary,
        relation_records,
        cases
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        required=True
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--variant-batch-size",
        type=int,
        default=96
    )

    args = parser.parse_args()

    seed_all(
        args.seed
    )

    robust_path = cache_path(
        args.seed
    )

    if not robust_path.exists():
        raise FileNotFoundError(
            robust_path
        )

    if not checkpoint_path(
        args.seed
    ).exists():
        raise FileNotFoundError(
            checkpoint_path(
                args.seed
            )
        )

    with open(
        DATA_PATH,
        "rb"
    ) as f:
        raw_data = pickle.load(
            f
        )

    robust = torch.load(
        robust_path,
        map_location="cpu",
        weights_only=False
    )

    relevance_threshold, neutral_threshold = (
        derive_thresholds(
            robust[
                "splits"
            ][
                "train"
            ]
        )
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    reference_dataset = (
        MMSAPickleDataset(
            DATA_PATH,
            "train"
        )
    )

    model = load_model(
        reference_dataset,
        args.seed,
        device
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            BERT_PATH,
            local_files_only=True,
            use_fast=True
        )
    )

    out_dir = output_dir(
        args.seed
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {}

    for split in [
        "valid",
        "test"
    ]:
        print()
        print(
            "=" * 72
        )

        print(
            f"SEMANTIC EXPLANATION "
            f"SEED {args.seed} "
            f"SPLIT {split.upper()}"
        )

        print(
            "=" * 72
        )

        (
            summary,
            relation_records,
            cases
        ) = analyse_split(
            split=split,
            seed=args.seed,
            model=model,
            tokenizer=tokenizer,
            raw_data=raw_data,
            robust_samples=robust[
                "splits"
            ][
                split
            ],
            relevance_threshold=(
                relevance_threshold
            ),
            neutral_threshold=(
                neutral_threshold
            ),
            device=device,
            variant_batch_size=(
                args.variant_batch_size
            )
        )

        results[
            split
        ] = summary

        with gzip.open(
            out_dir
            / f"relations_{split}.json.gz",
            "wt",
            encoding="utf-8"
        ) as f:
            json.dump(
                relation_records,
                f
            )

        with (
            out_dir
            / f"cases_{split}.json"
        ).open(
            "w"
        ) as f:
            json.dump(
                cases,
                f,
                indent=2,
                ensure_ascii=False
            )

        print(
            json.dumps(
                summary,
                indent=2
            )
        )

    final = {
        "dataset": "mosei",
        "seed": args.seed,
        "protocol": (
            "robust_semantic_evidence_"
            "plus_independent_phrase_deletion"
        ),
        "relation_semantics": (
            "operational_model_conditioned_"
            "not_human_ground_truth"
        ),
        "faithfulness_perturbation": (
            "physical_phrase_deletion"
        ),
        "training_perturbations": [
            "mask",
            "unk",
            "attention_drop"
        ],
        "threshold_source": (
            "train_only_25th_percentiles"
        ),
        "relevance_threshold": (
            relevance_threshold
        ),
        "neutral_threshold": (
            neutral_threshold
        ),
        "validation": results[
            "valid"
        ],
        "test": results[
            "test"
        ]
    }

    with (
        out_dir
        / "summary.json"
    ).open(
        "w"
    ) as f:
        json.dump(
            final,
            f,
            indent=2
        )

    print()
    print(
        "=" * 72
    )

    print(
        "SEED SEMANTIC SUMMARY"
    )

    print(
        "=" * 72
    )

    print(
        json.dumps(
            final,
            indent=2
        )
    )

    print(
        "OUTPUT:",
        out_dir
    )


if __name__ == "__main__":
    main()
