import argparse
import json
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


def normalize_phrase(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[^\w']+|[^\w']+$", "", text)
    return text


def valid_phrase(text):
    if not text:
        return False

    words = text.split()

    if len(words) < 1 or len(words) > 6:
        return False

    if len(text) < 2:
        return False

    if not any(
        c.isalpha()
        for c in text
    ):
        return False

    return True


def span_from_tokens(tokens):
    if not tokens:
        return None

    start = min(
        t.i
        for t in tokens
    )

    end = max(
        t.i
        for t in tokens
    ) + 1

    return tokens[0].doc[
        start:end
    ].text


def extract_candidates(doc):
    output = []

    for chunk in doc.noun_chunks:
        phrase = normalize_phrase(
            chunk.text
        )

        if valid_phrase(
            phrase
        ):
            output.append(
                (
                    phrase,
                    "noun"
                )
            )

    for token in doc:
        if token.pos_ == "ADJ":
            tokens = [
                token
            ]

            for child in token.children:
                if child.dep_ in {
                    "advmod",
                    "neg"
                }:
                    tokens.append(
                        child
                    )

            phrase = span_from_tokens(
                tokens
            )

            if phrase is not None:
                phrase = normalize_phrase(
                    phrase
                )

                if valid_phrase(
                    phrase
                ):
                    output.append(
                        (
                            phrase,
                            "adjective"
                        )
                    )

        if token.pos_ == "VERB":
            tokens = [
                token
            ]

            for child in token.children:
                if child.dep_ in {
                    "advmod",
                    "neg",
                    "prt",
                    "dobj",
                    "obj",
                    "attr",
                    "oprd"
                }:
                    tokens.extend(
                        list(
                            child.subtree
                        )
                    )

            phrase = span_from_tokens(
                tokens
            )

            if phrase is not None:
                phrase = normalize_phrase(
                    phrase
                )

                if valid_phrase(
                    phrase
                ):
                    output.append(
                        (
                            phrase,
                            "verb"
                        )
                    )

    seen = set()
    unique = []

    for phrase, kind in output:
        key = (
            phrase,
            kind
        )

        if key in seen:
            continue

        seen.add(
            key
        )

        unique.append(
            (
                phrase,
                kind
            )
        )

    return unique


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


def build_phrase_inventory(
    texts,
    min_freq
):
    nlp = spacy.load(
        "en_core_web_sm",
        disable=[
            "ner"
        ]
    )

    phrase_counts = Counter()
    type_counts = defaultdict(
        Counter
    )

    docs = nlp.pipe(
        texts,
        batch_size=128
    )

    for doc in docs:
        candidates = extract_candidates(
            doc
        )

        utterance_seen = set()

        for phrase, kind in candidates:
            if phrase in utterance_seen:
                continue

            utterance_seen.add(
                phrase
            )

            phrase_counts[
                phrase
            ] += 1

            type_counts[
                phrase
            ][
                kind
            ] += 1

    phrases = [
        phrase
        for phrase, count
        in phrase_counts.items()
        if count >= min_freq
    ]

    phrases = sorted(
        phrases,
        key=lambda x: (
            -phrase_counts[x],
            x
        )
    )

    phrase_types = {}

    for phrase in phrases:
        phrase_types[
            phrase
        ] = type_counts[
            phrase
        ].most_common(
            1
        )[0][0]

    return (
        phrases,
        phrase_counts,
        phrase_types
    )


def load_b0(
    data,
    checkpoint_path,
    device
):
    model = BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=data[
            "audio"
        ].shape[-1],
        vision_dim=data[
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


def embed_phrases(
    phrases,
    model,
    tokenizer,
    device,
    batch_size
):
    all_embeddings = []

    with torch.no_grad():
        for start in range(
            0,
            len(phrases),
            batch_size
        ):
            batch_phrases = phrases[
                start:start + batch_size
            ]

            encoded = tokenizer(
                batch_phrases,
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

            cls = output.last_hidden_state[
                :,
                0,
                :
            ]

            projected = model.text_proj(
                cls
            )

            projected = F.normalize(
                projected,
                p=2,
                dim=-1
            )

            all_embeddings.append(
                projected.cpu().numpy()
            )

    return np.concatenate(
        all_embeddings,
        axis=0
    )


def cluster_bank(
    phrases,
    embeddings,
    counts,
    phrase_types,
    k,
    seed
):
    clusterer = KMeans(
        n_clusters=k,
        random_state=seed,
        n_init=50,
        max_iter=500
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

    clusters = []

    for cluster_id in range(
        k
    ):
        indices = np.where(
            labels
            == cluster_id
        )[0]

        ranked = sorted(
            indices.tolist(),
            key=lambda i: (
                -similarity[
                    i,
                    cluster_id
                ],
                -counts[
                    phrases[i]
                ]
            )
        )

        representative = ranked[
            0
        ]

        top_phrases = []

        for i in ranked[
            :10
        ]:
            top_phrases.append(
                {
                    "phrase": phrases[i],
                    "frequency": int(
                        counts[
                            phrases[i]
                        ]
                    ),
                    "type": phrase_types[
                        phrases[i]
                    ],
                    "centroid_similarity": float(
                        similarity[
                            i,
                            cluster_id
                        ]
                    )
                }
            )

        clusters.append(
            {
                "concept_id": int(
                    cluster_id
                ),
                "label": phrases[
                    representative
                ],
                "size": int(
                    len(indices)
                ),
                "top_phrases": top_phrases
            }
        )

    score = silhouette_score(
        embeddings,
        labels,
        metric="cosine"
    )

    assignments = []

    for i, phrase in enumerate(
        phrases
    ):
        cluster_id = int(
            labels[i]
        )

        assignments.append(
            {
                "phrase": phrase,
                "frequency": int(
                    counts[
                        phrase
                    ]
                ),
                "type": phrase_types[
                    phrase
                ],
                "concept_id": cluster_id,
                "concept_label": clusters[
                    cluster_id
                ][
                    "label"
                ],
                "centroid_similarity": float(
                    similarity[
                        i,
                        cluster_id
                    ]
                )
            }
        )

    return {
        "k": int(
            k
        ),
        "silhouette_cosine": float(
            score
        ),
        "clusters": clusters,
        "assignments": assignments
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
        default=128
    )

    parser.add_argument(
        "--min-freq",
        type=int,
        default=3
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
            x
        )
        for x in train[
            "raw_text"
        ]
    ]

    phrases, counts, phrase_types = build_phrase_inventory(
        texts,
        args.min_freq
    )

    print(
        "TRAIN UTTERANCES:",
        len(
            texts
        )
    )

    print(
        "UNIQUE PHRASES AFTER FILTER:",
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
        local_files_only=True
    )

    embeddings = embed_phrases(
        phrases,
        model,
        tokenizer,
        device,
        args.batch_size
    )

    out_root = Path(
        f"data/concepts/{args.dataset}"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        out_root
        / "phrase_embeddings.npy",
        embeddings
    )

    results = []

    for k in [
        8,
        12,
        16
    ]:
        result = cluster_bank(
            phrases,
            embeddings,
            counts,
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

        print(
            f"K={k} "
            f"silhouette={result['silhouette_cosine']:.6f}"
        )

        for cluster in result[
            "clusters"
        ]:
            top = [
                x[
                    "phrase"
                ]
                for x in cluster[
                    "top_phrases"
                ][
                    :5
                ]
            ]

            print(
                cluster[
                    "concept_id"
                ],
                cluster[
                    "label"
                ],
                "|",
                " ; ".join(
                    top
                )
            )

    selected = max(
        results,
        key=lambda x: x[
            "silhouette_cosine"
        ]
    )

    summary = {
        "dataset": args.dataset,
        "source_split": "train_only",
        "representation": "frozen_b0_task_finetuned_bert_cls_projection",
        "min_frequency": args.min_freq,
        "n_train_utterances": len(
            texts
        ),
        "n_phrases": len(
            phrases
        ),
        "tested_k": [
            {
                "k": x[
                    "k"
                ],
                "silhouette_cosine": x[
                    "silhouette_cosine"
                ]
            }
            for x in results
        ],
        "selected_k": selected[
            "k"
        ],
        "selection_rule": "maximum_train_only_cosine_silhouette"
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
