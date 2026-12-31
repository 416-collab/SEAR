import argparse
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
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.bert_tav_regression import BertTAVRegression


DATASETS = {
    "mosi": {
        "path": "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl",
        "checkpoint": "outputs/baseline_bert/mosi/seed_42/checkpoint.pt"
    }
}

BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"

GENERIC_HEADS = {
    "thing",
    "something",
    "anything",
    "everything",
    "nothing",
    "one",
    "lot",
    "way",
    "fact",
    "someone",
    "anyone",
    "everyone",
    "person",
    "people",
    "guy"
}

EVALUATIVE_VERBS = {
    "like",
    "love",
    "hate",
    "dislike",
    "enjoy",
    "prefer",
    "recommend",
    "appreciate",
    "disappoint",
    "bore",
    "annoy",
    "impress",
    "surprise",
    "amaze",
    "entertain"
}


def clean_text(value):
    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="ignore"
        )

    return str(value)


def normalize_phrase(text):
    text = text.lower()
    text = text.replace(
        "n't",
        " not"
    )
    text = re.sub(
        r"[^a-z0-9'\-\s]",
        " ",
        text
    )
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def canonical_tokens(tokens):
    output = []

    for token in tokens:
        if token.is_punct:
            continue

        lemma = token.lemma_.lower().strip()

        if token.dep_ == "neg":
            lemma = "not"

        if not lemma:
            continue

        output.append(
            lemma
        )

    return normalize_phrase(
        " ".join(output)
    )


def valid_phrase(phrase):
    if not phrase:
        return False

    words = phrase.split()

    if len(words) == 0:
        return False

    if len(words) > 5:
        return False

    if len(phrase) < 2:
        return False

    return True


def trim_chunk(tokens):
    tokens = list(tokens)

    while tokens and (
        tokens[0].pos_
        in {
            "DET",
            "PRON",
            "AUX",
            "PART"
        }
    ):
        tokens = tokens[1:]

    while tokens and (
        tokens[-1].pos_
        in {
            "DET",
            "PRON",
            "AUX"
        }
    ):
        tokens = tokens[:-1]

    return tokens


def make_candidate(
    tokens,
    kind
):
    if not tokens:
        return None

    tokens = sorted(
        tokens,
        key=lambda x: x.i
    )

    phrase = canonical_tokens(
        tokens
    )

    if not valid_phrase(
        phrase
    ):
        return None

    start_char = min(
        token.idx
        for token in tokens
    )

    end_char = max(
        token.idx
        + len(token.text)
        for token in tokens
    )

    return {
        "phrase": phrase,
        "kind": kind,
        "start": int(
            start_char
        ),
        "end": int(
            end_char
        )
    }


def extract_candidates(doc):
    candidates = []

    for chunk in doc.noun_chunks:
        tokens = trim_chunk(
            chunk
        )

        if not tokens:
            continue

        head = chunk.root

        if head.pos_ not in {
            "NOUN",
            "PROPN"
        }:
            continue

        if head.lemma_.lower() in GENERIC_HEADS:
            continue

        content = [
            token
            for token in tokens
            if token.pos_
            in {
                "NOUN",
                "PROPN",
                "ADJ",
                "NUM"
            }
        ]

        if not content:
            continue

        candidate = make_candidate(
            tokens,
            "noun"
        )

        if candidate is not None:
            candidates.append(
                candidate
            )

    for token in doc:
        if token.pos_ == "ADJ":
            modifiers = [
                child
                for child in token.children
                if child.dep_
                in {
                    "advmod",
                    "neg"
                }
            ]

            tokens = modifiers + [
                token
            ]

            candidate = make_candidate(
                tokens,
                "adjective"
            )

            if candidate is not None:
                candidates.append(
                    candidate
                )

        if (
            token.pos_ == "VERB"
            and token.lemma_.lower()
            in EVALUATIVE_VERBS
        ):
            modifiers = [
                child
                for child in token.children
                if child.dep_
                in {
                    "advmod",
                    "neg"
                }
            ]

            tokens = modifiers + [
                token
            ]

            candidate = make_candidate(
                tokens,
                "evaluation_verb"
            )

            if candidate is not None:
                candidates.append(
                    candidate
                )

    unique = {}

    for candidate in candidates:
        key = (
            candidate[
                "phrase"
            ],
            candidate[
                "start"
            ],
            candidate[
                "end"
            ]
        )

        unique[
            key
        ] = candidate

    return list(
        unique.values()
    )


def build_inventory(
    texts,
    nlp
):
    per_utterance = []
    doc_frequency = Counter()
    type_counts = defaultdict(
        Counter
    )

    for doc in nlp.pipe(
        texts,
        batch_size=128
    ):
        candidates = extract_candidates(
            doc
        )

        per_utterance.append(
            candidates
        )

        seen = set()

        for candidate in candidates:
            phrase = candidate[
                "phrase"
            ]

            type_counts[
                phrase
            ][
                candidate[
                    "kind"
                ]
            ] += 1

            if phrase not in seen:
                doc_frequency[
                    phrase
                ] += 1

                seen.add(
                    phrase
                )

    return (
        per_utterance,
        doc_frequency,
        type_counts
    )


def load_b0(
    train,
    checkpoint_path,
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
        checkpoint_path,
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


def contextual_phrase_embeddings(
    texts,
    per_utterance,
    allowed_phrases,
    model,
    tokenizer,
    device,
    batch_size
):
    allowed = set(
        allowed_phrases
    )

    vectors = defaultdict(
        list
    )

    with torch.no_grad():
        for start in range(
            0,
            len(texts),
            batch_size
        ):
            batch_texts = texts[
                start:
                start + batch_size
            ]

            encoded = tokenizer(
                batch_texts,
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

            output = model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            projected = model.text_proj(
                output.last_hidden_state
            )

            for local_idx in range(
                len(batch_texts)
            ):
                global_idx = (
                    start
                    + local_idx
                )

                sample_offsets = offsets[
                    local_idx
                ]

                for candidate in per_utterance[
                    global_idx
                ]:
                    phrase = candidate[
                        "phrase"
                    ]

                    if phrase not in allowed:
                        continue

                    span_start = candidate[
                        "start"
                    ]

                    span_end = candidate[
                        "end"
                    ]

                    token_indices = []

                    for token_idx, (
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
                            token_end > span_start
                            and token_start < span_end
                        ):
                            token_indices.append(
                                token_idx
                            )

                    if not token_indices:
                        continue

                    vector = projected[
                        local_idx,
                        token_indices,
                        :
                    ].mean(
                        dim=0
                    )

                    vector = F.normalize(
                        vector,
                        p=2,
                        dim=0
                    )

                    vectors[
                        phrase
                    ].append(
                        vector.cpu().numpy()
                    )

    phrase_embeddings = {}
    occurrence_counts = {}

    for phrase in allowed_phrases:
        occurrences = vectors.get(
            phrase,
            []
        )

        if not occurrences:
            continue

        matrix = np.stack(
            occurrences
        )

        vector = matrix.mean(
            axis=0
        )

        vector = (
            vector
            / (
                np.linalg.norm(
                    vector
                )
                + 1e-12
            )
        )

        phrase_embeddings[
            phrase
        ] = vector.astype(
            np.float32
        )

        occurrence_counts[
            phrase
        ] = len(
            occurrences
        )

    return (
        phrase_embeddings,
        occurrence_counts
    )


def cluster_bank(
    phrases,
    embeddings,
    frequencies,
    occurrence_counts,
    phrase_types,
    k,
    seed
):
    clusterer = KMeans(
        n_clusters=k,
        random_state=seed,
        n_init=100,
        max_iter=1000
    )

    labels = clusterer.fit_predict(
        embeddings
    )

    centers = clusterer.cluster_centers_

    centers = (
        centers
        / (
            np.linalg.norm(
                centers,
                axis=1,
                keepdims=True
            )
            + 1e-12
        )
    )

    similarity = (
        embeddings
        @ centers.T
    )

    max_frequency = max(
        frequencies[
            phrase
        ]
        for phrase in phrases
    )

    clusters = []

    cluster_sizes = []

    for cluster_id in range(
        k
    ):
        indices = np.where(
            labels
            == cluster_id
        )[0]

        cluster_sizes.append(
            len(indices)
        )

        ranked = []

        for idx in indices:
            centrality = float(
                similarity[
                    idx,
                    cluster_id
                ]
            )

            frequency_score = (
                math.log1p(
                    frequencies[
                        phrases[idx]
                    ]
                )
                / math.log1p(
                    max_frequency
                )
            )

            score = (
                0.85
                * centrality
                + 0.15
                * frequency_score
            )

            ranked.append(
                (
                    score,
                    idx
                )
            )

        ranked.sort(
            reverse=True
        )

        representative_idx = ranked[
            0
        ][1]

        top_phrases = []

        for score, idx in ranked[
            :12
        ]:
            phrase = phrases[
                idx
            ]

            top_phrases.append(
                {
                    "phrase": phrase,
                    "frequency": int(
                        frequencies[
                            phrase
                        ]
                    ),
                    "occurrences": int(
                        occurrence_counts[
                            phrase
                        ]
                    ),
                    "type": phrase_types[
                        phrase
                    ],
                    "centroid_similarity": float(
                        similarity[
                            idx,
                            cluster_id
                        ]
                    ),
                    "representative_score": float(
                        score
                    )
                }
            )

        clusters.append(
            {
                "concept_id": int(
                    cluster_id
                ),
                "label": phrases[
                    representative_idx
                ],
                "size": int(
                    len(indices)
                ),
                "top_phrases": top_phrases
            }
        )

    silhouette = silhouette_score(
        embeddings,
        labels,
        metric="cosine"
    )

    mean_assigned_similarity = float(
        np.mean(
            [
                similarity[
                    i,
                    labels[i]
                ]
                for i in range(
                    len(phrases)
                )
            ]
        )
    )

    return {
        "k": int(
            k
        ),
        "silhouette_cosine": float(
            silhouette
        ),
        "minimum_cluster_size": int(
            min(
                cluster_sizes
            )
        ),
        "maximum_cluster_size": int(
            max(
                cluster_sizes
            )
        ),
        "mean_assigned_centroid_similarity": (
            mean_assigned_similarity
        ),
        "clusters": clusters
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=DATASETS.keys(),
        default="mosi"
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--min-freq",
        type=int,
        default=2
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    cfg = DATASETS[
        args.dataset
    ]

    with open(
        cfg[
            "path"
        ],
        "rb"
    ) as f:
        obj = pickle.load(
            f
        )

    train = obj[
        "train"
    ]

    texts = [
        clean_text(
            value
        )
        for value in train[
            "raw_text"
        ]
    ]

    nlp = spacy.load(
        "en_core_web_sm",
        disable=[
            "ner"
        ]
    )

    (
        per_utterance,
        frequencies,
        type_counts
    ) = build_inventory(
        texts,
        nlp
    )

    phrases = [
        phrase
        for phrase, frequency
        in frequencies.items()
        if frequency
        >= args.min_freq
    ]

    phrases = sorted(
        phrases,
        key=lambda phrase: (
            -frequencies[
                phrase
            ],
            phrase
        )
    )

    phrase_types = {
        phrase: type_counts[
            phrase
        ].most_common(
            1
        )[0][0]
        for phrase in phrases
    }

    print(
        "TRAIN UTTERANCES:",
        len(
            texts
        )
    )

    print(
        "CONTENT PHRASES BEFORE EMBEDDING:",
        len(
            phrases
        )
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    model = load_b0(
        train,
        cfg[
            "checkpoint"
        ],
        device
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BERT_PATH,
        local_files_only=True,
        use_fast=True
    )

    (
        phrase_embedding_map,
        occurrence_counts
    ) = contextual_phrase_embeddings(
        texts,
        per_utterance,
        phrases,
        model,
        tokenizer,
        device,
        args.batch_size
    )

    phrases = [
        phrase
        for phrase in phrases
        if phrase
        in phrase_embedding_map
    ]

    embeddings = np.stack(
        [
            phrase_embedding_map[
                phrase
            ]
            for phrase in phrases
        ]
    )

    print(
        "PHRASES WITH CONTEXTUAL EMBEDDINGS:",
        len(
            phrases
        )
    )

    out_root = Path(
        f"data/concepts/{args.dataset}_v2"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        out_root
        / "contextual_phrase_embeddings.npy",
        embeddings
    )

    inventory = []

    for phrase in phrases:
        inventory.append(
            {
                "phrase": phrase,
                "document_frequency": int(
                    frequencies[
                        phrase
                    ]
                ),
                "occurrences": int(
                    occurrence_counts[
                        phrase
                    ]
                ),
                "type": phrase_types[
                    phrase
                ]
            }
        )

    with (
        out_root
        / "phrase_inventory.json"
    ).open(
        "w"
    ) as f:
        json.dump(
            inventory,
            f,
            indent=2
        )

    results = []

    for k in [
        8,
        12,
        16
    ]:
        if len(
            phrases
        ) <= k:
            continue

        result = cluster_bank(
            phrases,
            embeddings,
            frequencies,
            occurrence_counts,
            phrase_types,
            k,
            args.seed
        )

        results.append(
            result
        )

        with (
            out_root
            / f"concept_bank_k{k}.json"
        ).open(
            "w"
        ) as f:
            json.dump(
                result,
                f,
                indent=2
            )

        print()
        print(
            f"K={k} "
            f"silhouette={result['silhouette_cosine']:.6f} "
            f"min_cluster={result['minimum_cluster_size']} "
            f"mean_center_sim={result['mean_assigned_centroid_similarity']:.6f}"
        )

        for cluster in result[
            "clusters"
        ]:
            top = [
                item[
                    "phrase"
                ]
                for item in cluster[
                    "top_phrases"
                ][
                    :6
                ]
            ]

            print(
                cluster[
                    "concept_id"
                ],
                f"[n={cluster['size']}]",
                cluster[
                    "label"
                ],
                "|",
                " ; ".join(
                    top
                )
            )

    eligible = [
        result
        for result in results
        if result[
            "minimum_cluster_size"
        ] >= 5
    ]

    if not eligible:
        eligible = results

    selected = max(
        eligible,
        key=lambda result: result[
            "silhouette_cosine"
        ]
    )

    summary = {
        "dataset": args.dataset,
        "source_split": "train_only",
        "representation": "contextual_phrase_tokens_from_frozen_b0_task_finetuned_bert",
        "phrase_policy": "content_nouns_appraisal_adjectives_evaluative_verbs",
        "min_frequency": args.min_freq,
        "n_train_utterances": len(
            texts
        ),
        "n_contextualized_phrases": len(
            phrases
        ),
        "tested_k": [
            {
                "k": result[
                    "k"
                ],
                "silhouette_cosine": result[
                    "silhouette_cosine"
                ],
                "minimum_cluster_size": result[
                    "minimum_cluster_size"
                ],
                "mean_assigned_centroid_similarity": result[
                    "mean_assigned_centroid_similarity"
                ]
            }
            for result in results
        ],
        "selected_k": selected[
            "k"
        ],
        "selection_rule": "maximum_train_only_cosine_silhouette_subject_to_minimum_cluster_size_5"
    }

    with (
        out_root
        / "concept_bank_summary.json"
    ).open(
        "w"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2
        )

    with (
        out_root
        / "selected_concept_bank.json"
    ).open(
        "w"
    ) as f:
        json.dump(
            selected,
            f,
            indent=2
        )

    print()
    print(
        "FINAL SUMMARY"
    )

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print(
        "OUTPUT:",
        out_root
    )


if __name__ == "__main__":
    main()
