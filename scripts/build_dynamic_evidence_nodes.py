import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import spacy


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
OUT_PATH = Path("data/evidence/mosi_dynamic_evidence.json")

GENERIC_NOUNS = {
    "thing", "things", "something", "anything", "everything",
    "nothing", "one", "ones", "way", "fact", "lot",
    "person", "people", "guy", "guys", "time"
}

STRUCTURAL_ADJECTIVES = {
    "new", "old", "first", "last", "same", "different",
    "whole", "little", "few", "many", "much", "big",
    "small", "other", "next", "previous"
}

EVALUATIVE_VERBS = {
    "like", "love", "hate", "dislike", "enjoy", "prefer",
    "recommend", "appreciate", "disappoint", "bore",
    "annoy", "impress", "surprise", "amaze",
    "entertain", "suck"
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


def valid_word(token):
    lemma = normalize(
        token.lemma_
    )

    if not lemma:
        return False

    if token.is_stop:
        return False

    if not any(
        char.isalpha()
        for char in lemma
    ):
        return False

    return True


def content_nodes(doc):
    output = []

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
            not valid_word(head)
            or head_lemma in GENERIC_NOUNS
        ):
            continue

        selected = []

        for token in chunk:
            if token.i > head.i:
                continue

            if (
                token == head
                and valid_word(token)
            ):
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
                and valid_word(token)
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

        canonical = normalize(
            " ".join(
                token.lemma_
                for token in selected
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
            + len(token.text)
            for token in selected
        )

        output.append(
            {
                "type": "content",
                "canonical": canonical,
                "surface": doc.text[
                    start:end
                ],
                "start": int(start),
                "end": int(end),
                "head": head_lemma,
                "dependency": head.dep_
            }
        )

    return output


def appraisal_nodes(doc):
    output = []

    for token in doc:
        is_adjective = (
            token.pos_ == "ADJ"
            and valid_word(token)
            and normalize(
                token.lemma_
            )
            not in STRUCTURAL_ADJECTIVES
        )

        is_evaluative_verb = (
            token.pos_ == "VERB"
            and normalize(
                token.lemma_
            )
            in EVALUATIVE_VERBS
        )

        if not (
            is_adjective
            or is_evaluative_verb
        ):
            continue

        modifiers = []

        for child in token.children:
            if child.dep_ == "neg":
                modifiers.append(
                    child
                )

            elif (
                child.dep_ == "advmod"
                and normalize(
                    child.lemma_
                )
                in {
                    "very", "really", "extremely",
                    "totally", "absolutely",
                    "quite", "pretty", "so"
                }
            ):
                modifiers.append(
                    child
                )

        selected = sorted(
            modifiers
            + [
                token
            ],
            key=lambda x: x.i
        )

        negated = any(
            child.dep_ == "neg"
            for child in modifiers
        )

        base = normalize(
            token.lemma_
        )

        canonical = (
            f"not {base}"
            if negated
            else base
        )

        start = min(
            child.idx
            for child in selected
        )

        end = max(
            child.idx
            + len(child.text)
            for child in selected
        )

        output.append(
            {
                "type": "appraisal",
                "canonical": canonical,
                "surface": doc.text[
                    start:end
                ],
                "start": int(start),
                "end": int(end),
                "head": base,
                "dependency": token.dep_,
                "negated": bool(
                    negated
                )
            }
        )

    return output


def deduplicate(nodes):
    unique = {}

    for node in nodes:
        key = (
            node["type"],
            node["canonical"],
            node["start"],
            node["end"]
        )

        unique[
            key
        ] = node

    return sorted(
        unique.values(),
        key=lambda x: (
            x["start"],
            x["end"],
            x["type"]
        )
    )


def extract_split(
    texts,
    nlp
):
    output = []

    for text, doc in zip(
        texts,
        nlp.pipe(
            texts,
            batch_size=128
        )
    ):
        nodes = (
            content_nodes(
                doc
            )
            + appraisal_nodes(
                doc
            )
        )

        output.append(
            {
                "text": text,
                "nodes": deduplicate(
                    nodes
                )
            }
        )

    return output


def main():
    with open(
        DATA_PATH,
        "rb"
    ) as f:
        data = pickle.load(
            f
        )

    nlp = spacy.load(
        "en_core_web_sm",
        disable=[
            "ner"
        ]
    )

    result = {
        "dataset": "mosi",
        "protocol": "dynamic_open_vocabulary_semantic_evidence",
        "splits": {}
    }

    train_frequency = Counter()
    train_sentiments = defaultdict(
        list
    )

    for split in [
        "train",
        "valid",
        "test"
    ]:
        texts = [
            clean_text(
                value
            )
            for value in data[
                split
            ][
                "raw_text"
            ]
        ]

        extracted = extract_split(
            texts,
            nlp
        )

        ids = [
            str(value)
            for value in data[
                split
            ][
                "id"
            ]
        ]

        split_output = []

        for index, item in enumerate(
            extracted
        ):
            sample = {
                "id": ids[
                    index
                ],
                "text": item[
                    "text"
                ],
                "nodes": item[
                    "nodes"
                ]
            }

            split_output.append(
                sample
            )

            if split == "train":
                y = float(
                    np.asarray(
                        data[
                            "train"
                        ][
                            "regression_labels"
                        ][
                            index
                        ]
                    ).reshape(
                        -1
                    )[0]
                )

                seen = set()

                for node in item[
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

                    train_sentiments[
                        key
                    ].append(
                        y
                    )

                    if key not in seen:
                        train_frequency[
                            key
                        ] += 1

                        seen.add(
                            key
                        )

        result[
            "splits"
        ][split] = split_output

    priors = {}

    for key, values in train_sentiments.items():
        node_type, canonical = key

        prior_key = (
            node_type
            + "::"
            + canonical
        )

        values = np.asarray(
            values,
            dtype=float
        )

        priors[
            prior_key
        ] = {
            "type": node_type,
            "canonical": canonical,
            "train_document_frequency": int(
                train_frequency[
                    key
                ]
            ),
            "train_occurrences": int(
                len(
                    values
                )
            ),
            "mean_train_sentiment": float(
                values.mean()
            ),
            "std_train_sentiment": float(
                values.std()
            ),
            "reliability_prior": float(
                min(
                    1.0,
                    np.log1p(
                        len(
                            values
                        )
                    )
                    / np.log(
                        10.0
                    )
                )
            )
        }

    result[
        "train_concept_priors"
    ] = priors

    stats = {}

    for split in [
        "train",
        "valid",
        "test"
    ]:
        samples = result[
            "splits"
        ][split]

        counts = np.asarray(
            [
                len(
                    sample[
                        "nodes"
                    ]
                )
                for sample in samples
            ],
            dtype=float
        )

        content_count = sum(
            1
            for sample in samples
            for node in sample[
                "nodes"
            ]
            if node[
                "type"
            ] == "content"
        )

        appraisal_count = sum(
            1
            for sample in samples
            for node in sample[
                "nodes"
            ]
            if node[
                "type"
            ] == "appraisal"
        )

        stats[
            split
        ] = {
            "samples": len(
                samples
            ),
            "samples_with_evidence": int(
                np.sum(
                    counts > 0
                )
            ),
            "mean_nodes_per_sample": float(
                counts.mean()
            ),
            "maximum_nodes_per_sample": int(
                counts.max()
            ),
            "content_nodes": int(
                content_count
            ),
            "appraisal_nodes": int(
                appraisal_count
            )
        }

    result[
        "stats"
    ] = stats

    OUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUT_PATH.open(
        "w"
    ) as f:
        json.dump(
            result,
            f,
            indent=2
        )

    print(
        json.dumps(
            stats,
            indent=2
        )
    )

    print(
        "TRAIN CONCEPT PRIORS:",
        len(
            priors
        )
    )

    print()

    shown = 0

    for sample in result[
        "splits"
    ][
        "train"
    ]:
        if len(
            sample[
                "nodes"
            ]
        ) >= 3:
            print(
                sample[
                    "id"
                ],
                "|",
                sample[
                    "text"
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
                    ]
                )

            print()

            shown += 1

            if shown >= 8:
                break

    print(
        "OUTPUT:",
        OUT_PATH
    )


if __name__ == "__main__":
    main()
