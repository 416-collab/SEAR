import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


DATASETS = {
    "mosi": "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl",
    "mosei": "/home/insuper/CSER_DATA/processed/MOSEI/unaligned_50.pkl",
    "ch_sims": "/home/insuper/CSER_DATA/processed/CHSIMS/unaligned_39.pkl",
}


def parse_id(sample_id):
    s = str(sample_id)

    if "$_$" not in s:
        raise ValueError(f"Cannot parse ID: {s}")

    video_id, utterance = s.rsplit("$_$", 1)

    try:
        utterance_index = int(utterance)
    except ValueError:
        raise ValueError(f"Non-numeric utterance index: {s}")

    return video_id, utterance_index


def sentence_embeddings(d):
    text = np.asarray(d["text"], dtype=np.float32)
    text_bert = np.asarray(d["text_bert"])

    mask = text_bert[:, 1, :].astype(np.float32)

    mask = mask[:, :, None]

    summed = (text * mask).sum(axis=1)

    lengths = mask.sum(axis=1)
    lengths = np.clip(lengths, 1.0, None)

    emb = summed / lengths

    norm = np.linalg.norm(
        emb,
        axis=1,
        keepdims=True
    )

    emb = emb / np.clip(
        norm,
        1e-12,
        None
    )

    return emb


def build_split(d):
    ids = [str(x) for x in d["id"]]
    emb = sentence_embeddings(d)

    groups = defaultdict(list)

    parsed = []

    for i, sid in enumerate(ids):
        video_id, utterance_index = parse_id(sid)

        parsed.append(
            (video_id, utterance_index)
        )

        groups[video_id].append(
            (utterance_index, i)
        )

    for video_id in groups:
        groups[video_id].sort(
            key=lambda x: x[0]
        )

    ranking = {}
    prior_counts = []

    for i, sid in enumerate(ids):
        video_id, utterance_index = parsed[i]

        candidates = [
            j
            for idx, j in groups[video_id]
            if idx < utterance_index
        ]

        prior_counts.append(
            len(candidates)
        )

        if not candidates:
            ranking[sid] = []
            continue

        sims = emb[candidates] @ emb[i]

        order = np.argsort(
            -sims
        )

        ranked = []

        for pos in order:
            j = candidates[
                int(pos)
            ]

            ranked.append(
                {
                    "id": ids[j],
                    "index": int(j),
                    "similarity": float(
                        sims[int(pos)]
                    )
                }
            )

        ranking[sid] = ranked

    stats = {
        "samples": len(ids),
        "samples_with_context": int(
            np.sum(
                np.asarray(prior_counts) > 0
            )
        ),
        "samples_without_context": int(
            np.sum(
                np.asarray(prior_counts) == 0
            )
        ),
        "mean_prior_candidates": float(
            np.mean(prior_counts)
        ),
        "max_prior_candidates": int(
            np.max(prior_counts)
        )
    }

    return ranking, stats


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=DATASETS.keys(),
        required=True
    )

    args = parser.parse_args()

    with open(
        DATASETS[args.dataset],
        "rb"
    ) as f:
        obj = pickle.load(f)

    result = {
        "dataset": args.dataset,
        "retrieval": "same_video_preceding_only",
        "similarity": "cosine",
        "representation": "masked_mean_processed_text",
        "splits": {},
        "stats": {}
    }

    for split in [
        "train",
        "valid",
        "test"
    ]:
        ranking, stats = build_split(
            obj[split]
        )

        result["splits"][
            split
        ] = ranking

        result["stats"][
            split
        ] = stats

        print(
            split,
            json.dumps(
                stats,
                indent=2
            )
        )

    out = Path(
        f"data/context/{args.dataset}_context_rankings.json"
    )

    with out.open(
        "w"
    ) as f:
        json.dump(
            result,
            f,
            indent=2
        )

    print()
    print(
        "OUTPUT:",
        out
    )


if __name__ == "__main__":
    main()
