import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
OUT_PATH = Path("data/context/mosi_oof_folds.json")
N_FOLDS = 5
SEED = 42


def parse_video_id(sample_id):
    return str(sample_id).rsplit("$_$", 1)[0]


with open(DATA_PATH, "rb") as f:
    obj = pickle.load(f)

train = obj["train"]

ids = [
    str(x)
    for x in train["id"]
]

video_to_rows = defaultdict(list)

for row_idx, sid in enumerate(ids):
    video_id = parse_video_id(sid)
    video_to_rows[video_id].append(row_idx)

videos = list(
    video_to_rows.keys()
)

rng = np.random.default_rng(
    SEED
)

rng.shuffle(
    videos
)

videos = sorted(
    videos,
    key=lambda v: len(video_to_rows[v]),
    reverse=True
)

fold_videos = [
    []
    for _ in range(N_FOLDS)
]

fold_sizes = np.zeros(
    N_FOLDS,
    dtype=int
)

for video_id in videos:
    target_fold = int(
        np.argmin(
            fold_sizes
        )
    )

    fold_videos[
        target_fold
    ].append(
        video_id
    )

    fold_sizes[
        target_fold
    ] += len(
        video_to_rows[
            video_id
        ]
    )

folds = []

all_videos = set(
    videos
)

for fold_idx in range(
    N_FOLDS
):
    heldout_videos = set(
        fold_videos[
            fold_idx
        ]
    )

    train_videos = (
        all_videos
        - heldout_videos
    )

    train_rows = []
    heldout_rows = []

    for video_id in train_videos:
        train_rows.extend(
            video_to_rows[
                video_id
            ]
        )

    for video_id in heldout_videos:
        heldout_rows.extend(
            video_to_rows[
                video_id
            ]
        )

    train_rows = sorted(
        train_rows
    )

    heldout_rows = sorted(
        heldout_rows
    )

    folds.append(
        {
            "fold": fold_idx,
            "train_videos": sorted(
                train_videos
            ),
            "heldout_videos": sorted(
                heldout_videos
            ),
            "train_rows": train_rows,
            "heldout_rows": heldout_rows
        }
    )

output = {
    "dataset": "mosi",
    "split": "train",
    "strategy": "video_group_5fold",
    "seed": SEED,
    "n_samples": len(ids),
    "n_videos": len(videos),
    "folds": folds
}

OUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with OUT_PATH.open(
    "w"
) as f:
    json.dump(
        output,
        f,
        indent=2
    )

print(
    "TOTAL SAMPLES:",
    len(ids)
)

print(
    "TOTAL VIDEOS:",
    len(videos)
)

seen_rows = set()
seen_videos = set()

for fold in folds:
    held_rows = set(
        fold["heldout_rows"]
    )

    held_videos = set(
        fold["heldout_videos"]
    )

    train_videos = set(
        fold["train_videos"]
    )

    assert not (
        held_videos
        & train_videos
    )

    assert not (
        seen_rows
        & held_rows
    )

    seen_rows.update(
        held_rows
    )

    seen_videos.update(
        held_videos
    )

    print(
        f"FOLD {fold['fold']}: "
        f"train_samples={len(fold['train_rows'])} "
        f"heldout_samples={len(fold['heldout_rows'])} "
        f"train_videos={len(fold['train_videos'])} "
        f"heldout_videos={len(fold['heldout_videos'])}"
    )

assert len(
    seen_rows
) == len(ids)

assert len(
    seen_videos
) == len(videos)

print(
    "VIDEO OVERLAP: 0"
)

print(
    "HELDOUT COVERAGE:",
    len(seen_rows),
    "/",
    len(ids)
)

print(
    "OOF FOLD AUDIT: PASSED"
)

print(
    "OUTPUT:",
    OUT_PATH
)
