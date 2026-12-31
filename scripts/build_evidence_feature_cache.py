import json
import math
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import spacy
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.bert_tav_regression import BertTAVRegression


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
EVIDENCE_PATH = "data/evidence/mosi_dynamic_evidence.json"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"
B0_PATH = "outputs/baseline_bert/mosi/seed_42/checkpoint.pt"

OUT_PT = Path("data/evidence/mosi_evidence_features.pt")
OUT_AUDIT = Path("data/evidence/mosi_evidence_features_audit.json")


GENERIC_CONTENT = {
    "thing", "things", "something", "anything", "everything",
    "nothing", "one", "ones", "way", "fact", "lot",
    "person", "people", "guy", "guys", "reason",
    "im", "gonna", "coz", "there", "here"
}


STRUCTURAL_APPRAISAL = {
    "new", "old", "first", "last", "same", "different",
    "whole", "little", "few", "many", "much", "big",
    "small", "other", "next", "previous"
}


def clean_text(value):
    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="ignore"
        )

    return str(value)


def normalize(text):
    text = text.lower().strip()

    text = re.sub(
        r"[^a-z0-9'\-\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def overlapping_tokens(
    doc,
    start,
    end
):
    return [
        token
        for token in doc
        if (
            token.idx < end
            and token.idx
            + len(token.text)
            > start
        )
    ]


def clean_node(
    node,
    doc
):
    start = int(
        node["start"]
    )

    end = int(
        node["end"]
    )

    tokens = overlapping_tokens(
        doc,
        start,
        end
    )

    if not tokens:
        return None, "no_spacy_alignment"

    if node["type"] == "content":
        selected = []

        for token in tokens:
            lemma = normalize(
                token.lemma_
            )

            if token.pos_ not in {
                "NOUN",
                "PROPN"
            }:
                continue

            if not lemma:
                continue

            if lemma in GENERIC_CONTENT:
                continue

            if token.is_stop:
                continue

            if not any(
                char.isalpha()
                for char in lemma
            ):
                continue

            selected.append(
                (
                    token,
                    lemma
                )
            )

        if not selected:
            return None, "content_without_noun"

        selected = sorted(
            selected,
            key=lambda x: x[0].i
        )

        lemmas = [
            item[1]
            for item in selected
        ]

        canonical = normalize(
            " ".join(
                lemmas
            )
        )

        words = canonical.split()

        if len(words) > 4:
            return None, "content_too_long"

        if len(words) >= 3:
            most_common = Counter(
                words
            ).most_common(
                1
            )[0][1]

            if (
                most_common
                / len(words)
                > 0.60
            ):
                return None, "repetitive_content"

        meaningful_tokens = [
            token
            for token, lemma
            in selected
        ]

        entity_only = all(
            token.pos_ == "PROPN"
            for token in meaningful_tokens
        )

        quality = (
            0.85
            if entity_only
            else 1.0
        )

        cleaned = dict(
            node
        )

        cleaned[
            "canonical"
        ] = canonical

        cleaned[
            "entity_only"
        ] = bool(
            entity_only
        )

        cleaned[
            "linguistic_quality"
        ] = float(
            quality
        )

        return cleaned, None

    base = normalize(
        node.get(
            "head",
            node[
                "canonical"
            ]
        )
    )

    base = base.replace(
        "not ",
        ""
    ).strip()

    if not base:
        return None, "empty_appraisal"

    if base in STRUCTURAL_APPRAISAL:
        return None, "structural_adjective"

    valid_pos = any(
        token.pos_
        in {
            "ADJ",
            "VERB"
        }
        for token in tokens
    )

    if not valid_pos:
        return None, "appraisal_pos_mismatch"

    negated = bool(
        node.get(
            "negated",
            False
        )
    )

    canonical = (
        f"not {base}"
        if negated
        else base
    )

    cleaned = dict(
        node
    )

    cleaned[
        "canonical"
    ] = canonical

    cleaned[
        "linguistic_quality"
    ] = 1.0

    cleaned[
        "entity_only"
    ] = False

    return cleaned, None


def clean_split(
    samples,
    nlp
):
    cleaned_samples = []

    rejected = Counter()

    for sample in samples:
        doc = nlp(
            sample[
                "text"
            ]
        )

        nodes = []

        seen = set()

        for node in sample[
            "nodes"
        ]:
            cleaned, reason = clean_node(
                node,
                doc
            )

            if cleaned is None:
                rejected[
                    reason
                ] += 1
                continue

            key = (
                cleaned[
                    "type"
                ],
                cleaned[
                    "canonical"
                ],
                cleaned[
                    "start"
                ],
                cleaned[
                    "end"
                ]
            )

            if key in seen:
                rejected[
                    "duplicate"
                ] += 1
                continue

            seen.add(
                key
            )

            nodes.append(
                cleaned
            )

        cleaned_samples.append(
            {
                "id": sample[
                    "id"
                ],
                "text": sample[
                    "text"
                ],
                "nodes": nodes
            }
        )

    return (
        cleaned_samples,
        rejected
    )


def build_train_priors(
    train_samples,
    labels
):
    sentiment_values = defaultdict(
        list
    )

    document_frequency = Counter()

    for sample, y in zip(
        train_samples,
        labels
    ):
        seen = set()

        for node in sample[
            "nodes"
        ]:
            key = (
                node[
                    "type"
                ],
                node[
                    "canonical"
                ]
            )

            if key not in seen:
                document_frequency[
                    key
                ] += 1

                seen.add(
                    key
                )

            if node[
                "type"
            ] == "appraisal":
                sentiment_values[
                    key
                ].append(
                    float(y)
                )

    priors = {}

    all_keys = set(
        document_frequency.keys()
    )

    for key in all_keys:
        node_type, canonical = key

        frequency = int(
            document_frequency[
                key
            ]
        )

        prior_valence = 0.0
        prior_confidence = 0.0
        mean_sentiment = 0.0
        sign_consistency = 0.0

        if node_type == "appraisal":
            values = np.asarray(
                sentiment_values.get(
                    key,
                    []
                ),
                dtype=float
            )

            if len(values) > 0:
                mean_sentiment = float(
                    values.mean()
                )

                nonzero = values[
                    np.abs(
                        values
                    ) > 1e-8
                ]

                if len(nonzero) > 0:
                    positive = float(
                        np.mean(
                            nonzero > 0
                        )
                    )

                    negative = float(
                        np.mean(
                            nonzero < 0
                        )
                    )

                    sign_consistency = (
                        2.0
                        * max(
                            positive,
                            negative
                        )
                        - 1.0
                    )

                support_factor = (
                    1.0
                    - math.exp(
                        -len(values)
                        / 5.0
                    )
                )

                prior_confidence = (
                    support_factor
                    * max(
                        0.0,
                        sign_consistency
                    )
                )

                normalized_mean = float(
                    np.clip(
                        mean_sentiment
                        / 3.0,
                        -1.0,
                        1.0
                    )
                )

                prior_valence = (
                    normalized_mean
                    * prior_confidence
                )

        priors[
            f"{node_type}::{canonical}"
        ] = {
            "type": node_type,
            "canonical": canonical,
            "train_document_frequency": frequency,
            "mean_train_sentiment": mean_sentiment,
            "sign_consistency": sign_consistency,
            "prior_valence": prior_valence,
            "prior_confidence": prior_confidence
        }

    return priors


def load_b0(
    train,
    device
):
    model = BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=train[
            "audio"
        ].shape[-1],
        vision_dim=train[
            "vision"
        ].shape[-1],
        dropout=0.3
    ).to(
        device
    )

    checkpoint = torch.load(
        B0_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    model.eval()

    return model


def canonical_embeddings(
    phrases,
    model,
    tokenizer,
    device,
    batch_size
):
    result = {}

    unique = sorted(
        set(
            phrases
        )
    )

    with torch.no_grad():
        for start in range(
            0,
            len(unique),
            batch_size
        ):
            batch = unique[
                start:start + batch_size
            ]

            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=24,
                return_tensors="pt"
            )

            input_ids = encoded[
                "input_ids"
            ].to(
                device
            )

            attention_mask = encoded[
                "attention_mask"
            ].to(
                device
            )

            token_type_ids = encoded.get(
                "token_type_ids"
            )

            if token_type_ids is None:
                token_type_ids = torch.zeros_like(
                    input_ids
                )
            else:
                token_type_ids = token_type_ids.to(
                    device
                )

            output = model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            projected = model.text_proj(
                output.last_hidden_state
            )

            for index, phrase in enumerate(
                batch
            ):
                length = int(
                    attention_mask[
                        index
                    ].sum().item()
                )

                start_token = 1
                end_token = max(
                    start_token + 1,
                    length - 1
                )

                vector = projected[
                    index,
                    start_token:end_token,
                    :
                ].mean(
                    dim=0
                )

                vector = F.normalize(
                    vector,
                    p=2,
                    dim=0
                )

                result[
                    phrase
                ] = vector.cpu()

    return result


def contextualize_split(
    samples,
    priors,
    model,
    tokenizer,
    device,
    batch_size
):
    phrases = [
        node[
            "canonical"
        ]
        for sample in samples
        for node in sample[
            "nodes"
        ]
    ]

    concept_vectors = canonical_embeddings(
        phrases,
        model,
        tokenizer,
        device,
        batch_size
    )

    output_samples = []

    truncated_nodes = 0

    with torch.no_grad():
        for start in range(
            0,
            len(samples),
            batch_size
        ):
            batch_samples = samples[
                start:start + batch_size
            ]

            texts = [
                sample[
                    "text"
                ]
                for sample in batch_samples
            ]

            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=64,
                return_offsets_mapping=True,
                return_tensors="pt"
            )

            offsets = encoded.pop(
                "offset_mapping"
            ).cpu().numpy()

            input_ids = encoded[
                "input_ids"
            ].to(
                device
            )

            attention_mask = encoded[
                "attention_mask"
            ].to(
                device
            )

            token_type_ids = encoded.get(
                "token_type_ids"
            )

            if token_type_ids is None:
                token_type_ids = torch.zeros_like(
                    input_ids
                )
            else:
                token_type_ids = token_type_ids.to(
                    device
                )

            hidden = model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            ).last_hidden_state

            projected = model.text_proj(
                hidden
            )

            for local_index, sample in enumerate(
                batch_samples
            ):
                metadata = []
                context_vectors = []
                canonical_vectors = []
                scalar_features = []
                type_ids = []

                sample_offsets = offsets[
                    local_index
                ]

                for node in sample[
                    "nodes"
                ]:
                    token_indices = []

                    for token_index, (
                        token_start,
                        token_end
                    ) in enumerate(
                        sample_offsets
                    ):
                        if (
                            token_start == 0
                            and token_end == 0
                        ):
                            continue

                        if (
                            token_end
                            > node[
                                "start"
                            ]
                            and token_start
                            < node[
                                "end"
                            ]
                        ):
                            token_indices.append(
                                token_index
                            )

                    if not token_indices:
                        truncated_nodes += 1
                        continue

                    context_vector = projected[
                        local_index,
                        token_indices,
                        :
                    ].mean(
                        dim=0
                    )

                    context_vector = F.normalize(
                        context_vector,
                        p=2,
                        dim=0
                    ).cpu()

                    concept_vector = concept_vectors[
                        node[
                            "canonical"
                        ]
                    ]

                    grounding = float(
                        torch.dot(
                            context_vector,
                            concept_vector
                        ).item()
                    )

                    prior_key = (
                        node[
                            "type"
                        ]
                        + "::"
                        + node[
                            "canonical"
                        ]
                    )

                    prior = priors.get(
                        prior_key
                    )

                    if prior is None:
                        train_frequency = 0
                        prior_valence = 0.0
                        prior_confidence = 0.0
                        seen_train = 0.0
                    else:
                        train_frequency = int(
                            prior[
                                "train_document_frequency"
                            ]
                        )

                        prior_valence = float(
                            prior[
                                "prior_valence"
                            ]
                        )

                        prior_confidence = float(
                            prior[
                                "prior_confidence"
                            ]
                        )

                        seen_train = 1.0

                    support_norm = min(
                        1.0,
                        math.log1p(
                            train_frequency
                        )
                        / math.log(
                            11.0
                        )
                    )

                    scalars = [
                        grounding,
                        float(
                            node[
                                "linguistic_quality"
                            ]
                        ),
                        support_norm,
                        prior_valence,
                        prior_confidence,
                        seen_train
                    ]

                    metadata.append(
                        {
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
                            "grounding_similarity": grounding,
                            "train_document_frequency": train_frequency,
                            "prior_valence": prior_valence,
                            "prior_confidence": prior_confidence,
                            "entity_only": bool(
                                node.get(
                                    "entity_only",
                                    False
                                )
                            )
                        }
                    )

                    context_vectors.append(
                        context_vector
                    )

                    canonical_vectors.append(
                        concept_vector
                    )

                    scalar_features.append(
                        scalars
                    )

                    type_ids.append(
                        0
                        if node[
                            "type"
                        ] == "content"
                        else 1
                    )

                if context_vectors:
                    context_tensor = torch.stack(
                        context_vectors
                    ).to(
                        torch.float16
                    )

                    canonical_tensor = torch.stack(
                        canonical_vectors
                    ).to(
                        torch.float16
                    )

                    scalar_tensor = torch.tensor(
                        scalar_features,
                        dtype=torch.float32
                    )

                    type_tensor = torch.tensor(
                        type_ids,
                        dtype=torch.long
                    )
                else:
                    context_tensor = torch.empty(
                        0,
                        256,
                        dtype=torch.float16
                    )

                    canonical_tensor = torch.empty(
                        0,
                        256,
                        dtype=torch.float16
                    )

                    scalar_tensor = torch.empty(
                        0,
                        6,
                        dtype=torch.float32
                    )

                    type_tensor = torch.empty(
                        0,
                        dtype=torch.long
                    )

                output_samples.append(
                    {
                        "id": sample[
                            "id"
                        ],
                        "context_embeddings": context_tensor,
                        "concept_embeddings": canonical_tensor,
                        "scalar_features": scalar_tensor,
                        "type_ids": type_tensor,
                        "metadata": metadata
                    }
                )

    return (
        output_samples,
        truncated_nodes
    )


def split_stats(
    raw_samples,
    cleaned_samples,
    feature_samples
):
    raw_nodes = sum(
        len(
            sample[
                "nodes"
            ]
        )
        for sample in raw_samples
    )

    cleaned_nodes = sum(
        len(
            sample[
                "nodes"
            ]
        )
        for sample in cleaned_samples
    )

    final_nodes = sum(
        len(
            sample[
                "metadata"
            ]
        )
        for sample in feature_samples
    )

    samples_with_nodes = sum(
        len(
            sample[
                "metadata"
            ]
        ) > 0
        for sample in feature_samples
    )

    grounding = [
        node[
            "grounding_similarity"
        ]
        for sample in feature_samples
        for node in sample[
            "metadata"
        ]
    ]

    return {
        "raw_nodes": int(
            raw_nodes
        ),
        "after_linguistic_filter": int(
            cleaned_nodes
        ),
        "final_feature_nodes": int(
            final_nodes
        ),
        "retention_fraction": float(
            final_nodes
            / raw_nodes
            if raw_nodes > 0
            else 0.0
        ),
        "samples_with_evidence": int(
            samples_with_nodes
        ),
        "sample_coverage": float(
            samples_with_nodes
            / len(
                feature_samples
            )
        ),
        "mean_nodes_per_sample": float(
            final_nodes
            / len(
                feature_samples
            )
        ),
        "mean_grounding_similarity": float(
            np.mean(
                grounding
            )
            if grounding
            else 0.0
        ),
        "median_grounding_similarity": float(
            np.median(
                grounding
            )
            if grounding
            else 0.0
        )
    }


def main():
    with open(
        DATA_PATH,
        "rb"
    ) as f:
        data = pickle.load(
            f
        )

    with open(
        EVIDENCE_PATH,
        "r"
    ) as f:
        evidence = json.load(
            f
        )

    nlp = spacy.load(
        "en_core_web_sm",
        disable=[
            "ner"
        ]
    )

    cleaned = {}
    rejection_stats = {}

    for split in [
        "train",
        "valid",
        "test"
    ]:
        cleaned[
            split
        ], rejection_stats[
            split
        ] = clean_split(
            evidence[
                "splits"
            ][split],
            nlp
        )

    labels = np.asarray(
        data[
            "train"
        ][
            "regression_labels"
        ]
    ).reshape(
        -1
    )

    priors = build_train_priors(
        cleaned[
            "train"
        ],
        labels
    )

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = load_b0(
        data[
            "train"
        ],
        device
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BERT_PATH,
        local_files_only=True,
        use_fast=True
    )

    feature_splits = {}
    truncated = {}
    stats = {}

    for split in [
        "train",
        "valid",
        "test"
    ]:
        feature_splits[
            split
        ], truncated[
            split
        ] = contextualize_split(
            cleaned[
                split
            ],
            priors,
            model,
            tokenizer,
            device,
            32
        )

        stats[
            split
        ] = split_stats(
            evidence[
                "splits"
            ][split],
            cleaned[
                split
            ],
            feature_splits[
                split
            ]
        )

        stats[
            split
        ][
            "truncated_or_unaligned_nodes"
        ] = int(
            truncated[
                split
            ]
        )

        stats[
            split
        ][
            "rejections"
        ] = dict(
            rejection_stats[
                split
            ]
        )

    OUT_PT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "protocol": "cser_dynamic_evidence_features_v1",
            "scalar_feature_order": [
                "grounding_similarity",
                "linguistic_quality",
                "train_support_norm",
                "prior_valence",
                "prior_confidence",
                "seen_in_train"
            ],
            "type_mapping": {
                "content": 0,
                "appraisal": 1
            },
            "train_priors": priors,
            "splits": feature_splits
        },
        OUT_PT
    )

    appraisal_priors = [
        value
        for value in priors.values()
        if (
            value[
                "type"
            ] == "appraisal"
            and value[
                "train_document_frequency"
            ] >= 3
        )
    ]

    positive = sorted(
        appraisal_priors,
        key=lambda x: x[
            "prior_valence"
        ],
        reverse=True
    )[:15]

    negative = sorted(
        appraisal_priors,
        key=lambda x: x[
            "prior_valence"
        ]
    )[:15]

    audit = {
        "stats": stats,
        "n_train_priors": len(
            priors
        ),
        "top_positive_appraisal_priors": positive,
        "top_negative_appraisal_priors": negative
    }

    with OUT_AUDIT.open(
        "w"
    ) as f:
        json.dump(
            audit,
            f,
            indent=2
        )

    print(
        json.dumps(
            stats,
            indent=2
        )
    )

    print()
    print(
        "TRAIN PRIORS:",
        len(
            priors
        )
    )

    print()
    print(
        "TOP POSITIVE APPRAISAL"
    )

    for item in positive[
        :10
    ]:
        print(
            item[
                "canonical"
            ],
            "freq=",
            item[
                "train_document_frequency"
            ],
            "valence=",
            f"{item['prior_valence']:.4f}",
            "confidence=",
            f"{item['prior_confidence']:.4f}"
        )

    print()
    print(
        "TOP NEGATIVE APPRAISAL"
    )

    for item in negative[
        :10
    ]:
        print(
            item[
                "canonical"
            ],
            "freq=",
            item[
                "train_document_frequency"
            ],
            "valence=",
            f"{item['prior_valence']:.4f}",
            "confidence=",
            f"{item['prior_confidence']:.4f}"
        )

    print()
    print(
        "CLEAN EXAMPLES"
    )

    shown = 0

    for sample in feature_splits[
        "train"
    ]:
        if len(
            sample[
                "metadata"
            ]
        ) < 2:
            continue

        print(
            sample[
                "id"
            ]
        )

        for node in sample[
            "metadata"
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
                "->",
                node[
                    "canonical"
                ],
                "| ground=",
                f"{node['grounding_similarity']:.3f}",
                "| prior=",
                f"{node['prior_valence']:.3f}",
                "| conf=",
                f"{node['prior_confidence']:.3f}"
            )

        print()

        shown += 1

        if shown >= 8:
            break

    print(
        "FEATURE CACHE:",
        OUT_PT
    )

    print(
        "AUDIT:",
        OUT_AUDIT
    )


if __name__ == "__main__":
    main()
