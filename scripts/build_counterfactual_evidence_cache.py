import json
import math
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import spacy
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from models.bert_tav_regression import BertTAVRegression


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"
B0_PATH = "outputs/baseline_bert/mosi/seed_42/checkpoint.pt"

OUT_PATH = Path(
    "data/evidence/mosi_counterfactual_evidence.pt"
)

AUDIT_PATH = Path(
    "data/evidence/mosi_counterfactual_evidence_audit.json"
)


GENERIC_NOUNS = {
    "thing", "things", "something", "anything",
    "everything", "nothing", "one", "ones",
    "way", "fact", "lot", "person", "people",
    "guy", "guys", "reason"
}


ARTIFACTS = {
    "im", "ive", "id", "ill", "hes", "shes",
    "weve", "youve", "theyve", "youre",
    "theyre", "were", "werent", "isnt",
    "wasnt", "dont", "doesnt", "didnt",
    "cant", "wont", "wouldnt", "couldnt",
    "shouldnt", "thats", "theres", "therere",
    "gonna", "wanna", "gotta", "coz", "cuz",
    "huh", "uh", "um"
}


STRUCTURAL_ADJECTIVES = {
    "new", "old", "first", "last", "same",
    "different", "whole", "little", "few",
    "many", "much", "big", "small", "other",
    "next", "previous"
}


EVALUATIVE_VERBS = {
    "like", "love", "hate", "dislike",
    "enjoy", "prefer", "recommend",
    "appreciate", "disappoint", "bore",
    "annoy", "impress", "surprise",
    "amaze", "entertain", "suck"
}


INTENSIFIERS = {
    "very", "really", "extremely",
    "totally", "absolutely",
    "quite", "pretty", "so"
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


def valid_lemma(token):
    lemma = normalize(
        token.lemma_
    )

    if not lemma:
        return False

    if lemma in ARTIFACTS:
        return False

    if token.is_stop:
        return False

    if not any(
        char.isalpha()
        for char in lemma
    ):
        return False

    return True


def extract_content(doc):
    nodes = []

    for chunk in doc.noun_chunks:
        head = chunk.root

        if head.pos_ not in {
            "NOUN",
            "PROPN"
        }:
            continue

        head_lemma = normalize(
            head.lemma_
        )

        if (
            not valid_lemma(head)
            or head_lemma
            in GENERIC_NOUNS
        ):
            continue

        selected = []

        for token in chunk:
            if token.i > head.i:
                continue

            if token == head:
                selected.append(
                    token
                )

            elif (
                token.dep_ == "compound"
                and token.pos_
                in {
                    "NOUN",
                    "PROPN"
                }
                and valid_lemma(
                    token
                )
            ):
                selected.append(
                    token
                )

        if not selected:
            continue

        selected = sorted(
            selected,
            key=lambda token: token.i
        )

        lemmas = [
            normalize(
                token.lemma_
            )
            for token in selected
        ]

        if any(
            lemma in ARTIFACTS
            for lemma in lemmas
        ):
            continue

        if len(
            lemmas
        ) > 4:
            continue

        if (
            len(
                set(
                    lemmas
                )
            )
            < len(
                lemmas
            )
            / 2.0
        ):
            continue

        canonical = normalize(
            " ".join(
                lemmas
            )
        )

        if not canonical:
            continue

        start = min(
            token.idx
            for token in selected
        )

        end = max(
            token.idx
            + len(
                token.text
            )
            for token in selected
        )

        nodes.append(
            {
                "type": "content",
                "canonical": canonical,
                "surface": doc.text[
                    start:end
                ],
                "start": int(
                    start
                ),
                "end": int(
                    end
                )
            }
        )

    return nodes


def extract_appraisal(doc):
    nodes = []

    for token in doc:
        lemma = normalize(
            token.lemma_
        )

        adjective = (
            token.pos_ == "ADJ"
            and valid_lemma(
                token
            )
            and lemma
            not in STRUCTURAL_ADJECTIVES
        )

        evaluation_verb = (
            token.pos_ == "VERB"
            and lemma
            in EVALUATIVE_VERBS
        )

        if not (
            adjective
            or evaluation_verb
        ):
            continue

        modifiers = []

        negated = False

        for child in token.children:
            child_lemma = normalize(
                child.lemma_
            )

            if child.dep_ == "neg":
                modifiers.append(
                    child
                )

                negated = True

            elif (
                child.dep_ == "advmod"
                and child_lemma
                in INTENSIFIERS
            ):
                modifiers.append(
                    child
                )

        selected = sorted(
            modifiers
            + [
                token
            ],
            key=lambda item: item.i
        )

        canonical = (
            f"not {lemma}"
            if negated
            else lemma
        )

        start = min(
            item.idx
            for item in selected
        )

        end = max(
            item.idx
            + len(
                item.text
            )
            for item in selected
        )

        nodes.append(
            {
                "type": "appraisal",
                "canonical": canonical,
                "surface": doc.text[
                    start:end
                ],
                "start": int(
                    start
                ),
                "end": int(
                    end
                ),
                "negated": bool(
                    negated
                )
            }
        )

    return nodes


def extract_nodes(
    text,
    nlp
):
    doc = nlp(
        text
    )

    nodes = (
        extract_content(
            doc
        )
        + extract_appraisal(
            doc
        )
    )

    unique = {}

    for node in nodes:
        key = (
            node[
                "type"
            ],
            node[
                "canonical"
            ],
            node[
                "start"
            ],
            node[
                "end"
            ]
        )

        unique[
            key
        ] = node

    return sorted(
        unique.values(),
        key=lambda node: (
            node[
                "start"
            ],
            node[
                "end"
            ],
            node[
                "type"
            ]
        )
    )


def build_train_frequency(
    train_texts,
    nlp
):
    frequency = Counter()

    extracted = []

    for text in train_texts:
        nodes = extract_nodes(
            text,
            nlp
        )

        extracted.append(
            nodes
        )

        seen = set()

        for node in nodes:
            key = (
                node[
                    "type"
                ],
                node[
                    "canonical"
                ]
            )

            if key in seen:
                continue

            seen.add(
                key
            )

            frequency[
                key
            ] += 1

    return extracted, frequency


def load_b0(
    dataset,
    device
):
    model = BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=dataset.audio.shape[
            -1
        ],
        vision_dim=dataset.vision.shape[
            -1
        ],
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


def tokenize_exact(
    tokenizer,
    text,
    sequence_length
):
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=sequence_length,
        return_offsets_mapping=True,
        return_tensors="pt"
    )

    offsets = encoded[
        "offset_mapping"
    ][
        0
    ].numpy()

    token_type_ids = encoded.get(
        "token_type_ids"
    )

    if token_type_ids is None:
        token_type_ids = torch.zeros_like(
            encoded[
                "input_ids"
            ]
        )

    text_bert = torch.stack(
        [
            encoded[
                "input_ids"
            ][0],
            encoded[
                "attention_mask"
            ][0],
            token_type_ids[
                0
            ]
        ],
        dim=0
    )

    return (
        text_bert,
        offsets
    )


def node_token_indices(
    node,
    offsets
):
    indices = []

    for index, (
        start,
        end
    ) in enumerate(
        offsets
    ):
        if (
            start == 0
            and end == 0
        ):
            continue

        if (
            end
            > node[
                "start"
            ]
            and start
            < node[
                "end"
            ]
        ):
            indices.append(
                index
            )

    return indices


def encode_original_tokens(
    model,
    text_bert,
    device
):
    x = text_bert.unsqueeze(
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

        projected = model.text_proj(
            hidden
        )

        target = model.text_proj(
            hidden[
                :,
                0,
                :
            ]
        )

    return (
        projected[
            0
        ],
        target[
            0
        ]
    )


def predict_variants(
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

    audio_length = item[
        "audio_length"
    ].reshape(
        1
    ).repeat(
        count
    ).to(
        device
    )

    vision_length = item[
        "vision_length"
    ].reshape(
        1
    ).repeat(
        count
    ).to(
        device
    )

    with torch.no_grad():
        prediction = model(
            variants.to(
                device
            ),
            audio,
            vision,
            audio_length,
            vision_length
        )

    return prediction.cpu()


def process_split(
    split,
    texts,
    pre_extracted,
    train_frequency,
    tokenizer,
    model,
    device
):
    dataset = MMSAPickleDataset(
        DATA_PATH,
        split
    )

    output = []

    exact_matches = 0
    mismatches = 0
    unaligned_nodes = 0
    total_nodes = 0

    effects = []
    abs_effects = []

    mask_id = tokenizer.mask_token_id

    for index in range(
        len(dataset)
    ):
        item = dataset[
            index
        ]

        text = texts[
            index
        ]

        if pre_extracted is None:
            nodes = extract_nodes(
                text,
                NLP
            )
        else:
            nodes = pre_extracted[
                index
            ]

        stored = item[
            "text_bert"
        ].long()

        sequence_length = stored.shape[
            -1
        ]

        local, offsets = tokenize_exact(
            tokenizer,
            text,
            sequence_length
        )

        tokenization_match = bool(
            torch.equal(
                stored.cpu(),
                local.long()
            )
        )

        if tokenization_match:
            exact_matches += 1
        else:
            mismatches += 1

        usable = []

        for node in nodes:
            total_nodes += 1

            token_indices = node_token_indices(
                node,
                offsets
            )

            token_indices = [
                token_index
                for token_index
                in token_indices
                if (
                    token_index > 0
                    and stored[
                        1,
                        token_index
                    ].item()
                    > 0
                )
            ]

            if not token_indices:
                unaligned_nodes += 1
                continue

            usable.append(
                (
                    node,
                    token_indices
                )
            )

        projected_tokens, target_embedding = (
            encode_original_tokens(
                model,
                stored,
                device
            )
        )

        variants = [
            stored.clone()
        ]

        for node, token_indices in usable:
            masked = stored.clone()

            masked[
                0,
                token_indices
            ] = int(
                mask_id
            )

            variants.append(
                masked
            )

        variants = torch.stack(
            variants
        )

        predictions = predict_variants(
            model,
            item,
            variants,
            device
        )

        base_prediction = float(
            predictions[
                0
            ]
        )

        metadata = []
        span_embeddings = []
        scalar_features = []
        type_ids = []

        for local_index, (
            node,
            token_indices
        ) in enumerate(
            usable,
            start=1
        ):
            masked_prediction = float(
                predictions[
                    local_index
                ]
            )

            effect = (
                base_prediction
                - masked_prediction
            )

            abs_effect = abs(
                effect
            )

            effects.append(
                effect
            )

            abs_effects.append(
                abs_effect
            )

            span = projected_tokens[
                token_indices,
                :
            ].mean(
                dim=0
            )

            span = F.normalize(
                span,
                p=2,
                dim=0
            ).cpu()

            key = (
                node[
                    "type"
                ],
                node[
                    "canonical"
                ]
            )

            frequency = int(
                train_frequency.get(
                    key,
                    0
                )
            )

            support_norm = min(
                1.0,
                math.log1p(
                    frequency
                )
                / math.log(
                    11.0
                )
            )

            seen_train = (
                1.0
                if frequency > 0
                else 0.0
            )

            scalar = [
                float(
                    effect
                ),
                float(
                    abs_effect
                ),
                float(
                    support_norm
                ),
                float(
                    seen_train
                )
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
                    "token_indices": [
                        int(x)
                        for x in token_indices
                    ],
                    "base_prediction": (
                        base_prediction
                    ),
                    "masked_prediction": (
                        masked_prediction
                    ),
                    "counterfactual_effect": (
                        float(
                            effect
                        )
                    ),
                    "absolute_effect": float(
                        abs_effect
                    ),
                    "train_document_frequency": (
                        frequency
                    )
                }
            )

            span_embeddings.append(
                span
            )

            scalar_features.append(
                scalar
            )

            type_ids.append(
                0
                if node[
                    "type"
                ] == "content"
                else 1
            )

        if span_embeddings:
            span_tensor = torch.stack(
                span_embeddings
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
            span_tensor = torch.empty(
                0,
                256,
                dtype=torch.float16
            )

            scalar_tensor = torch.empty(
                0,
                4,
                dtype=torch.float32
            )

            type_tensor = torch.empty(
                0,
                dtype=torch.long
            )

        output.append(
            {
                "id": item[
                    "id"
                ],
                "target_embedding": (
                    target_embedding
                    .cpu()
                    .to(
                        torch.float16
                    )
                ),
                "span_embeddings": span_tensor,
                "scalar_features": scalar_tensor,
                "type_ids": type_tensor,
                "metadata": metadata
            }
        )

    effect_array = np.asarray(
        effects,
        dtype=float
    )

    abs_array = np.asarray(
        abs_effects,
        dtype=float
    )

    node_counts = np.asarray(
        [
            len(
                item[
                    "metadata"
                ]
            )
            for item in output
        ],
        dtype=float
    )

    stats = {
        "samples": len(
            output
        ),
        "exact_tokenization_matches": (
            exact_matches
        ),
        "tokenization_mismatches": (
            mismatches
        ),
        "exact_match_fraction": float(
            exact_matches
            / len(
                output
            )
        ),
        "candidate_nodes": int(
            total_nodes
        ),
        "unaligned_nodes": int(
            unaligned_nodes
        ),
        "final_nodes": int(
            node_counts.sum()
        ),
        "samples_with_evidence": int(
            np.sum(
                node_counts > 0
            )
        ),
        "sample_coverage": float(
            np.mean(
                node_counts > 0
            )
        ),
        "mean_nodes_per_sample": float(
            node_counts.mean()
        ),
        "mean_effect": float(
            effect_array.mean()
            if len(
                effect_array
            )
            else 0.0
        ),
        "mean_absolute_effect": float(
            abs_array.mean()
            if len(
                abs_array
            )
            else 0.0
        ),
        "median_absolute_effect": float(
            np.median(
                abs_array
            )
            if len(
                abs_array
            )
            else 0.0
        ),
        "fraction_abs_effect_gt_001": float(
            np.mean(
                abs_array > 0.01
            )
            if len(
                abs_array
            )
            else 0.0
        ),
        "fraction_abs_effect_gt_005": float(
            np.mean(
                abs_array > 0.05
            )
            if len(
                abs_array
            )
            else 0.0
        ),
        "fraction_abs_effect_gt_010": float(
            np.mean(
                abs_array > 0.10
            )
            if len(
                abs_array
            )
            else 0.0
        )
    }

    return output, stats


with open(
    DATA_PATH,
    "rb"
) as f:
    RAW_DATA = pickle.load(
        f
    )


NLP = spacy.load(
    "en_core_web_sm",
    disable=[
        "ner"
    ]
)


train_texts = [
    clean_text(
        value
    )
    for value in RAW_DATA[
        "train"
    ][
        "raw_text"
    ]
]


train_nodes, train_frequency = (
    build_train_frequency(
        train_texts,
        NLP
    )
)


device = torch.device(
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)


train_dataset = MMSAPickleDataset(
    DATA_PATH,
    "train"
)


model = load_b0(
    train_dataset,
    device
)


tokenizer = AutoTokenizer.from_pretrained(
    BERT_PATH,
    local_files_only=True,
    use_fast=True
)


splits = {}
stats = {}


for split in [
    "train",
    "valid",
    "test"
]:
    texts = [
        clean_text(
            value
        )
        for value in RAW_DATA[
            split
        ][
            "raw_text"
        ]
    ]

    pre_extracted = (
        train_nodes
        if split == "train"
        else None
    )

    split_output, split_stats = (
        process_split(
            split,
            texts,
            pre_extracted,
            train_frequency,
            tokenizer,
            model,
            device
        )
    )

    splits[
        split
    ] = split_output

    stats[
        split
    ] = split_stats


OUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


torch.save(
    {
        "protocol": (
            "strict_dynamic_spans_plus_b0_counterfactual_masking"
        ),
        "span_embedding_dim": 256,
        "scalar_feature_order": [
            "counterfactual_effect",
            "absolute_effect",
            "train_support_norm",
            "seen_in_train"
        ],
        "type_mapping": {
            "content": 0,
            "appraisal": 1
        },
        "splits": splits
    },
    OUT_PATH
)


examples = []


for sample in splits[
    "train"
]:
    if len(
        sample[
            "metadata"
        ]
    ) < 2:
        continue

    nodes = sorted(
        sample[
            "metadata"
        ],
        key=lambda node: node[
            "absolute_effect"
        ],
        reverse=True
    )

    examples.append(
        {
            "id": sample[
                "id"
            ],
            "nodes": nodes[
                :5
            ]
        }
    )

    if len(
        examples
    ) >= 10:
        break


audit = {
    "stats": stats,
    "examples": examples
}


with AUDIT_PATH.open(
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
    "TOP COUNTERFACTUAL EXAMPLES"
)


for sample in examples:
    print()
    print(
        sample[
            "id"
        ]
    )

    for node in sample[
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
            "->",
            node[
                "canonical"
            ],
            "| effect=",
            f"{node['counterfactual_effect']:.4f}",
            "| abs=",
            f"{node['absolute_effect']:.4f}"
        )


print()
print(
    "FEATURE CACHE:",
    OUT_PATH
)

print(
    "AUDIT:",
    AUDIT_PATH
)
