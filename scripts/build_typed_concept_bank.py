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
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"
OUT_ROOT = Path("data/concepts/mosi_typed")

BANNED = {
    "it", "he", "she", "him", "her", "they", "them", "you", "me",
    "we", "us", "i", "this", "that", "these", "those", "something",
    "anything", "nothing", "everything", "someone", "anyone", "everyone",
    "thing", "things", "one", "ones", "way", "fact", "lot", "people",
    "person", "guy", "guys", "other", "same", "first", "whole",
    "little", "few", "more", "most", "much", "some", "any",
    "actually", "really", "pretty", "quite", "very", "so", "um",
    "uh", "well", "there", "here", "then", "now", "just",
    "dont", "doesnt", "didnt", "isnt", "wasnt", "wouldnt",
    "couldnt", "shouldnt", "cant", "wont", "youre", "theyre",
    "thats", "theres", "ive", "im", "gonna", "coz"
}

EVALUATIVE_VERBS = {
    "like", "love", "hate", "dislike", "enjoy", "prefer",
    "recommend", "appreciate", "disappoint", "bore", "annoy",
    "impress", "surprise", "amaze", "entertain", "suck"
}


def clean_text(x):
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    return str(x)


def normalize(x):
    x = x.lower().strip()
    x = re.sub(r"[^a-z0-9'\-\s]", " ", x)
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def valid_token(token):
    lemma = normalize(token.lemma_)

    if not lemma:
        return False

    if lemma in BANNED:
        return False

    if token.is_stop:
        return False

    if not any(c.isalpha() for c in lemma):
        return False

    return True


def extract_content(doc):
    output = []

    for chunk in doc.noun_chunks:
        head = chunk.root

        if head.pos_ not in {"NOUN", "PROPN"}:
            continue

        if not valid_token(head):
            continue

        keep = []

        for token in chunk:
            if token.pos_ in {"NOUN", "PROPN"} and valid_token(token):
                keep.append(token)

            elif (
                token.pos_ == "ADJ"
                and token.dep_ == "amod"
                and valid_token(token)
            ):
                keep.append(token)

            elif (
                token.dep_ == "compound"
                and valid_token(token)
            ):
                keep.append(token)

        if not keep:
            continue

        keep = sorted(
            keep,
            key=lambda t: t.i
        )

        phrase = normalize(
            " ".join(
                t.lemma_
                for t in keep
            )
        )

        if not phrase:
            continue

        words = phrase.split()

        if len(words) > 4:
            continue

        output.append(phrase)

    return sorted(
        set(output)
    )


def extract_appraisal(doc):
    output = []

    for token in doc:
        if token.pos_ == "ADJ":
            if not valid_token(token):
                continue

            lemma = normalize(
                token.lemma_
            )

            if lemma in {
                "new", "old", "first", "last", "whole",
                "different", "same", "little", "big",
                "small", "few", "many"
            }:
                continue

            output.append(
                lemma
            )

        if (
            token.pos_ == "VERB"
            and normalize(token.lemma_)
            in EVALUATIVE_VERBS
        ):
            output.append(
                normalize(
                    token.lemma_
                )
            )

    return sorted(
        set(output)
    )


def build_inventory(
    texts,
    labels,
    nlp,
    min_freq
):
    content_df = Counter()
    appraisal_df = Counter()

    content_labels = defaultdict(list)
    appraisal_labels = defaultdict(list)

    for doc, y in zip(
        nlp.pipe(
            texts,
            batch_size=128
        ),
        labels
    ):
        content = extract_content(
            doc
        )

        appraisal = extract_appraisal(
            doc
        )

        for phrase in set(content):
            content_df[
                phrase
            ] += 1

            content_labels[
                phrase
            ].append(
                float(y)
            )

        for phrase in set(appraisal):
            appraisal_df[
                phrase
            ] += 1

            appraisal_labels[
                phrase
            ].append(
                float(y)
            )

    content = [
        phrase
        for phrase, freq
        in content_df.items()
        if freq >= min_freq
    ]

    appraisal = [
        phrase
        for phrase, freq
        in appraisal_df.items()
        if freq >= min_freq
    ]

    content = sorted(
        content,
        key=lambda x: (
            -content_df[x],
            x
        )
    )

    appraisal = sorted(
        appraisal,
        key=lambda x: (
            -appraisal_df[x],
            x
        )
    )

    return (
        content,
        appraisal,
        content_df,
        appraisal_df,
        content_labels,
        appraisal_labels
    )


def embed_phrases(
    phrases,
    model,
    tokenizer,
    device,
    batch_size
):
    outputs = []

    model.eval()

    with torch.no_grad():
        for start in range(
            0,
            len(phrases),
            batch_size
        ):
            batch = phrases[
                start:start + batch_size
            ]

            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=24,
                return_tensors="pt"
            )

            encoded = {
                k: v.to(device)
                for k, v
                in encoded.items()
            }

            result = model(
                **encoded
            ).last_hidden_state

            mask = encoded[
                "attention_mask"
            ].unsqueeze(
                -1
            ).float()

            special = torch.ones_like(
                encoded[
                    "attention_mask"
                ],
                dtype=torch.float32
            )

            special[
                :,
                0
            ] = 0.0

            lengths = encoded[
                "attention_mask"
            ].sum(
                dim=1
            )

            for i, length in enumerate(
                lengths.tolist()
            ):
                if length > 1:
                    special[
                        i,
                        length - 1
                    ] = 0.0

            mask = (
                mask
                * special.unsqueeze(
                    -1
                )
            )

            pooled = (
                result
                * mask
            ).sum(
                dim=1
            ) / mask.sum(
                dim=1
            ).clamp(
                min=1.0
            )

            outputs.append(
                pooled.cpu().numpy()
            )

    return np.concatenate(
        outputs,
        axis=0
    ).astype(
        np.float32
    )


def isotropy_correct(
    x,
    remove_pc=3
):
    x = x - x.mean(
        axis=0,
        keepdims=True
    )

    n_components = min(
        64,
        x.shape[0] - 1,
        x.shape[1]
    )

    pca = PCA(
        n_components=n_components,
        random_state=42
    )

    reduced = pca.fit_transform(
        x
    )

    remove = min(
        remove_pc,
        reduced.shape[1] - 1
    )

    if remove > 0:
        reduced[
            :,
            :remove
        ] = 0.0

    reduced = reduced / (
        np.linalg.norm(
            reduced,
            axis=1,
            keepdims=True
        )
        + 1e-12
    )

    return reduced.astype(
        np.float32
    )


def choose_k(
    embeddings,
    candidates,
    min_cluster
):
    valid = []

    for k in candidates:
        if len(embeddings) <= k:
            continue

        model = KMeans(
            n_clusters=k,
            n_init=100,
            max_iter=1000,
            random_state=42
        )

        labels = model.fit_predict(
            embeddings
        )

        counts = np.bincount(
            labels,
            minlength=k
        )

        score = silhouette_score(
            embeddings,
            labels,
            metric="cosine"
        )

        valid.append(
            {
                "k": k,
                "score": float(score),
                "min_cluster": int(
                    counts.min()
                ),
                "model": model,
                "labels": labels
            }
        )

    eligible = [
        x
        for x in valid
        if x[
            "min_cluster"
        ] >= min_cluster
    ]

    if not eligible:
        eligible = valid

    selected = max(
        eligible,
        key=lambda x: x[
            "score"
        ]
    )

    return selected, valid


def build_clusters(
    phrases,
    embeddings,
    frequencies,
    label_values,
    selection,
    concept_type
):
    model = selection[
        "model"
    ]

    labels = selection[
        "labels"
    ]

    centers = model.cluster_centers_

    centers = centers / (
        np.linalg.norm(
            centers,
            axis=1,
            keepdims=True
        )
        + 1e-12
    )

    sims = embeddings @ centers.T

    clusters = []

    for cluster_id in range(
        selection[
            "k"
        ]
    ):
        indices = np.where(
            labels
            == cluster_id
        )[0]

        ranked = sorted(
            indices.tolist(),
            key=lambda i: (
                -sims[
                    i,
                    cluster_id
                ],
                -frequencies[
                    phrases[i]
                ]
            )
        )

        top = []

        all_sentiment = []

        for idx in indices:
            all_sentiment.extend(
                label_values[
                    phrases[idx]
                ]
            )

        mean_sentiment = (
            float(
                np.mean(
                    all_sentiment
                )
            )
            if all_sentiment
            else 0.0
        )

        for idx in ranked[
            :10
        ]:
            phrase = phrases[
                idx
            ]

            values = label_values[
                phrase
            ]

            top.append(
                {
                    "phrase": phrase,
                    "frequency": int(
                        frequencies[
                            phrase
                        ]
                    ),
                    "centroid_similarity": float(
                        sims[
                            idx,
                            cluster_id
                        ]
                    ),
                    "mean_train_sentiment": (
                        float(
                            np.mean(
                                values
                            )
                        )
                        if values
                        else 0.0
                    )
                }
            )

        representative = phrases[
            ranked[0]
        ]

        clusters.append(
            {
                "concept_type": concept_type,
                "local_id": int(
                    cluster_id
                ),
                "label": representative,
                "size": int(
                    len(indices)
                ),
                "support": int(
                    len(
                        all_sentiment
                    )
                ),
                "mean_train_sentiment": mean_sentiment,
                "top_phrases": top
            }
        )

    return clusters


def main():
    parser = argparse.ArgumentParser()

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
        default=2
    )

    args = parser.parse_args()

    with open(
        DATA_PATH,
        "rb"
    ) as f:
        train = pickle.load(
            f
        )[
            "train"
        ]

    texts = [
        clean_text(x)
        for x in train[
            "raw_text"
        ]
    ]

    labels = np.asarray(
        train[
            "regression_labels"
        ]
        if "regression_labels"
        in train
        else train[
            "labels"
        ]
    ).reshape(
        -1
    )

    nlp = spacy.load(
        "en_core_web_sm",
        disable=[
            "ner"
        ]
    )

    (
        content,
        appraisal,
        content_df,
        appraisal_df,
        content_labels,
        appraisal_labels
    ) = build_inventory(
        texts,
        labels,
        nlp,
        args.min_freq
    )

    print(
        "TRAIN UTTERANCES:",
        len(
            texts
        )
    )

    print(
        "CONTENT PHRASES:",
        len(
            content
        )
    )

    print(
        "APPRAISAL PHRASES:",
        len(
            appraisal
        )
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BERT_PATH,
        local_files_only=True
    )

    encoder = AutoModel.from_pretrained(
        BERT_PATH,
        local_files_only=True
    ).to(
        device
    )

    content_raw = embed_phrases(
        content,
        encoder,
        tokenizer,
        device,
        args.batch_size
    )

    appraisal_raw = embed_phrases(
        appraisal,
        encoder,
        tokenizer,
        device,
        args.batch_size
    )

    content_embeddings = isotropy_correct(
        content_raw
    )

    appraisal_embeddings = isotropy_correct(
        appraisal_raw
    )

    content_selected, content_tests = choose_k(
        content_embeddings,
        [
            6,
            8,
            10
        ],
        5
    )

    appraisal_selected, appraisal_tests = choose_k(
        appraisal_embeddings,
        [
            3,
            4,
            5
        ],
        4
    )

    content_clusters = build_clusters(
        content,
        content_embeddings,
        content_df,
        content_labels,
        content_selected,
        "content"
    )

    appraisal_clusters = build_clusters(
        appraisal,
        appraisal_embeddings,
        appraisal_df,
        appraisal_labels,
        appraisal_selected,
        "appraisal"
    )

    concepts = []

    concept_id = 0

    for cluster in (
        content_clusters
        + appraisal_clusters
    ):
        cluster[
            "concept_id"
        ] = concept_id

        concepts.append(
            cluster
        )

        concept_id += 1

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        OUT_ROOT
        / "content_embeddings.npy",
        content_embeddings
    )

    np.save(
        OUT_ROOT
        / "appraisal_embeddings.npy",
        appraisal_embeddings
    )

    result = {
        "dataset": "mosi",
        "source_split": "train_only",
        "representation": "pretrained_bert_mean_pool_plus_top_pc_removal",
        "architecture": "typed_content_and_appraisal_concept_bank",
        "content_k_tests": [
            {
                "k": x[
                    "k"
                ],
                "silhouette": x[
                    "score"
                ],
                "minimum_cluster_size": x[
                    "min_cluster"
                ]
            }
            for x in content_tests
        ],
        "appraisal_k_tests": [
            {
                "k": x[
                    "k"
                ],
                "silhouette": x[
                    "score"
                ],
                "minimum_cluster_size": x[
                    "min_cluster"
                ]
            }
            for x in appraisal_tests
        ],
        "selected_content_k": int(
            content_selected[
                "k"
            ]
        ),
        "selected_appraisal_k": int(
            appraisal_selected[
                "k"
            ]
        ),
        "total_concepts": len(
            concepts
        ),
        "concepts": concepts
    }

    with (
        OUT_ROOT
        / "typed_concept_bank.json"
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
        "CONTENT K:"
    )

    for x in content_tests:
        print(
            f"K={x['k']} "
            f"silhouette={x['score']:.6f} "
            f"min_cluster={x['min_cluster']}"
        )

    print()

    print(
        "APPRAISAL K:"
    )

    for x in appraisal_tests:
        print(
            f"K={x['k']} "
            f"silhouette={x['score']:.6f} "
            f"min_cluster={x['min_cluster']}"
        )

    print()

    print(
        "SELECTED CONTENT K:",
        content_selected[
            "k"
        ]
    )

    print(
        "SELECTED APPRAISAL K:",
        appraisal_selected[
            "k"
        ]
    )

    print(
        "TOTAL CONCEPTS:",
        len(
            concepts
        )
    )

    print()

    for concept in concepts:
        phrases = [
            x[
                "phrase"
            ]
            for x in concept[
                "top_phrases"
            ][
                :7
            ]
        ]

        print(
            concept[
                "concept_id"
            ],
            concept[
                "concept_type"
            ],
            f"[n={concept['size']}]",
            f"sent={concept['mean_train_sentiment']:.3f}",
            concept[
                "label"
            ],
            "|",
            " ; ".join(
                phrases
            )
        )

    print()

    print(
        "OUTPUT:",
        OUT_ROOT
        / "typed_concept_bank.json"
    )


if __name__ == "__main__":
    main()
