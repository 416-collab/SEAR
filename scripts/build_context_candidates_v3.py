import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.bert_tav_regression import BertTAVRegression


DATASETS = {
    "mosi": {
        "path": "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl",
        "checkpoint": "outputs/baseline_bert/mosi/seed_42/checkpoint.pt"
    }
}


def parse_id(sample_id):
    sid = str(sample_id)
    video_id, utterance = sid.rsplit("$_$", 1)
    return video_id, int(utterance)


class TextBertDataset(Dataset):
    def __init__(self, split_data):
        self.text_bert = np.asarray(
            split_data["text_bert"],
            dtype=np.int64
        )

    def __len__(self):
        return len(self.text_bert)

    def __getitem__(self, idx):
        return torch.from_numpy(
            self.text_bert[idx]
        )


def encode_split(
    model,
    split_data,
    device,
    batch_size
):
    dataset = TextBertDataset(
        split_data
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    outputs = []

    model.eval()

    with torch.no_grad():
        for text_bert in loader:
            text_bert = text_bert.to(
                device,
                non_blocking=True
            )

            input_ids = text_bert[:, 0, :].long()
            attention_mask = text_bert[:, 1, :].long()
            token_type_ids = text_bert[:, 2, :].long()

            bert_out = model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            h = model.text_proj(
                bert_out.last_hidden_state[
                    :, 0, :
                ]
            )

            h = torch.nn.functional.normalize(
                h,
                p=2,
                dim=-1
            )

            outputs.append(
                h.cpu()
            )

    return torch.cat(
        outputs,
        dim=0
    ).numpy()


def build_candidates(
    split_data,
    embeddings,
    semantic_n=3,
    recent_n=2,
    total_n=5
):
    ids = [
        str(x)
        for x in split_data["id"]
    ]

    parsed = [
        parse_id(x)
        for x in ids
    ]

    groups = defaultdict(
        list
    )

    for row_idx, (
        video_id,
        utterance_index
    ) in enumerate(parsed):
        groups[
            video_id
        ].append(
            (
                utterance_index,
                row_idx
            )
        )

    for video_id in groups:
        groups[
            video_id
        ].sort(
            key=lambda x: x[0]
        )

    result = {}

    counts = []

    for target_row, sid in enumerate(ids):
        video_id, target_index = parsed[
            target_row
        ]

        prior = [
            (
                utt_index,
                row_idx
            )
            for utt_index, row_idx
            in groups[video_id]
            if utt_index < target_index
        ]

        if not prior:
            result[sid] = []
            counts.append(0)
            continue

        prior_rows = [
            row_idx
            for _, row_idx in prior
        ]

        similarities = (
            embeddings[
                prior_rows
            ]
            @ embeddings[
                target_row
            ]
        )

        semantic_order = np.argsort(
            -similarities
        )

        semantic_rank_map = {}

        for rank, pos in enumerate(
            semantic_order,
            start=1
        ):
            semantic_rank_map[
                prior_rows[
                    int(pos)
                ]
            ] = rank

        selected = []
        selected_rows = set()

        for pos in semantic_order[
            :semantic_n
        ]:
            pos = int(pos)
            row_idx = prior_rows[
                pos
            ]

            selected.append(
                (
                    row_idx,
                    "semantic"
                )
            )

            selected_rows.add(
                row_idx
            )

        recent_order = sorted(
            prior,
            key=lambda x: x[0],
            reverse=True
        )

        recent_rank_map = {}

        for rank, (
            utt_index,
            row_idx
        ) in enumerate(
            recent_order,
            start=1
        ):
            recent_rank_map[
                row_idx
            ] = rank

        recent_added = 0

        for utt_index, row_idx in recent_order:
            if row_idx in selected_rows:
                continue

            selected.append(
                (
                    row_idx,
                    "recent"
                )
            )

            selected_rows.add(
                row_idx
            )

            recent_added += 1

            if recent_added >= recent_n:
                break

        if len(selected) < total_n:
            for pos in semantic_order:
                row_idx = prior_rows[
                    int(pos)
                ]

                if row_idx in selected_rows:
                    continue

                selected.append(
                    (
                        row_idx,
                        "semantic_fill"
                    )
                )

                selected_rows.add(
                    row_idx
                )

                if len(selected) >= total_n:
                    break

        selected = selected[
            :total_n
        ]

        candidates = []

        similarity_lookup = {
            row_idx: float(
                similarities[i]
            )
            for i, row_idx
            in enumerate(prior_rows)
        }

        for candidate_order, (
            row_idx,
            source
        ) in enumerate(
            selected,
            start=1
        ):
            _, context_index = parsed[
                row_idx
            ]

            distance = (
                target_index
                - context_index
            )

            candidates.append(
                {
                    "id": ids[row_idx],
                    "index": int(row_idx),
                    "candidate_order": int(
                        candidate_order
                    ),
                    "source": source,
                    "similarity": similarity_lookup[
                        row_idx
                    ],
                    "distance": int(
                        distance
                    ),
                    "semantic_rank": int(
                        semantic_rank_map[
                            row_idx
                        ]
                    ),
                    "recent_rank": int(
                        recent_rank_map[
                            row_idx
                        ]
                    )
                }
            )

        result[
            sid
        ] = candidates

        counts.append(
            len(candidates)
        )

    stats = {
        "samples": len(ids),
        "samples_with_candidates": int(
            np.sum(
                np.asarray(counts) > 0
            )
        ),
        "samples_without_candidates": int(
            np.sum(
                np.asarray(counts) == 0
            )
        ),
        "mean_candidate_count": float(
            np.mean(counts)
        ),
        "max_candidate_count": int(
            np.max(counts)
        )
    }

    return result, stats


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=DATASETS.keys(),
        required=True
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    args = parser.parse_args()

    cfg = DATASETS[
        args.dataset
    ]

    with open(
        cfg["path"],
        "rb"
    ) as f:
        obj = pickle.load(
            f
        )

    train = obj[
        "train"
    ]

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    model = BertTAVRegression(
        bert_path="/home/insuper/CSER_DATA/pretrained/bert-base-uncased",
        audio_dim=train["audio"].shape[-1],
        vision_dim=train["vision"].shape[-1],
        dropout=0.3
    ).to(device)

    checkpoint = torch.load(
        cfg["checkpoint"],
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    output = {
        "dataset": args.dataset,
        "representation": "frozen_b0_finetuned_bert_text_projection",
        "protocol": "same_video_preceding_only",
        "candidate_pool": {
            "semantic_top": 3,
            "recent_top": 2,
            "maximum_candidates": 5
        },
        "splits": {},
        "stats": {}
    }

    for split in [
        "train",
        "valid",
        "test"
    ]:
        print(
            f"encoding {split}"
        )

        embeddings = encode_split(
            model,
            obj[split],
            device,
            args.batch_size
        )

        candidates, stats = build_candidates(
            obj[split],
            embeddings,
            semantic_n=3,
            recent_n=2,
            total_n=5
        )

        output[
            "splits"
        ][split] = candidates

        output[
            "stats"
        ][split] = stats

        print(
            split,
            json.dumps(
                stats,
                indent=2
            )
        )

    out = Path(
        f"data/context/{args.dataset}_candidates_v3.json"
    )

    with out.open(
        "w"
    ) as f:
        json.dump(
            output,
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
