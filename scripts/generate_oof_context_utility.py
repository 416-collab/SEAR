import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from data.loaders.mmsa_single_context_dataset import SingleContextDataset
from models.bert_tav_regression import BertTAVRegression
from models.bert_tav_single_context import BertTAVSingleContextRegression


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
CANDIDATE_PATH = "data/context/mosi_candidates_v3.json"
FOLD_PATH = "data/context/mosi_oof_folds.json"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"


def seed_everything(
    seed
):
    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    torch.cuda.manual_seed_all(
        seed
    )


def make_optimizer(
    model,
    bert_lr,
    head_lr,
    weight_decay
):
    bert_params = list(
        model.bert.parameters()
    )

    bert_ids = {
        id(p)
        for p in bert_params
    }

    head_params = [
        p
        for p in model.parameters()
        if id(p) not in bert_ids
    ]

    return torch.optim.AdamW(
        [
            {
                "params": bert_params,
                "lr": bert_lr
            },
            {
                "params": head_params,
                "lr": head_lr
            }
        ],
        weight_decay=weight_decay
    )


def train_b0(
    model,
    loader,
    device,
    epochs,
    bert_lr,
    head_lr,
    weight_decay
):
    optimizer = make_optimizer(
        model,
        bert_lr,
        head_lr,
        weight_decay
    )

    criterion = nn.SmoothL1Loss()

    for epoch in range(
        1,
        epochs + 1
    ):
        model.train()

        total = 0.0
        count = 0

        for batch in loader:
            text_bert = batch[
                "text_bert"
            ].to(
                device,
                non_blocking=True
            )

            audio = batch[
                "audio"
            ].to(
                device,
                non_blocking=True
            )

            vision = batch[
                "vision"
            ].to(
                device,
                non_blocking=True
            )

            audio_lengths = batch[
                "audio_length"
            ].to(
                device,
                non_blocking=True
            )

            vision_lengths = batch[
                "vision_length"
            ].to(
                device,
                non_blocking=True
            )

            y = batch[
                "label"
            ].to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            pred = model(
                text_bert,
                audio,
                vision,
                audio_lengths,
                vision_lengths
            )

            loss = criterion(
                pred,
                y
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total += (
                loss.item()
                * y.size(0)
            )

            count += y.size(
                0
            )

        print(
            f"B0 epoch={epoch:02d} "
            f"loss={total / count:.6f}"
        )


def train_context(
    model,
    loader,
    device,
    epochs,
    bert_lr,
    head_lr,
    weight_decay
):
    optimizer = make_optimizer(
        model,
        bert_lr,
        head_lr,
        weight_decay
    )

    criterion = nn.SmoothL1Loss()

    for epoch in range(
        1,
        epochs + 1
    ):
        model.train()

        total = 0.0
        count = 0

        for batch in loader:
            y = batch[
                "label"
            ].to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            pred = model(
                batch[
                    "text_bert"
                ].to(
                    device,
                    non_blocking=True
                ),
                batch[
                    "audio"
                ].to(
                    device,
                    non_blocking=True
                ),
                batch[
                    "vision"
                ].to(
                    device,
                    non_blocking=True
                ),
                batch[
                    "audio_length"
                ].to(
                    device,
                    non_blocking=True
                ),
                batch[
                    "vision_length"
                ].to(
                    device,
                    non_blocking=True
                ),
                batch[
                    "context_text_bert"
                ].to(
                    device,
                    non_blocking=True
                ),
                batch[
                    "context_mask"
                ].to(
                    device,
                    non_blocking=True
                ),
                batch[
                    "context_similarity"
                ].to(
                    device,
                    non_blocking=True
                ),
                batch[
                    "context_distance"
                ].to(
                    device,
                    non_blocking=True
                )
            )

            loss = criterion(
                pred,
                y
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total += (
                loss.item()
                * y.size(0)
            )

            count += y.size(
                0
            )

        print(
            f"CTX epoch={epoch:02d} "
            f"loss={total / count:.6f}"
        )


def predict_b0(
    model,
    dataset,
    rows,
    device,
    batch_size
):
    loader = DataLoader(
        Subset(
            dataset,
            rows
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model.eval()

    output = {}

    with torch.no_grad():
        for batch in loader:
            pred = model(
                batch[
                    "text_bert"
                ].to(
                    device
                ),
                batch[
                    "audio"
                ].to(
                    device
                ),
                batch[
                    "vision"
                ].to(
                    device
                ),
                batch[
                    "audio_length"
                ].to(
                    device
                ),
                batch[
                    "vision_length"
                ].to(
                    device
                )
            )

            pred = pred.clamp(
                -3.0,
                3.0
            )

            for sid, y, p in zip(
                batch["id"],
                batch["label"],
                pred.cpu()
            ):
                output[
                    sid
                ] = {
                    "label": float(
                        y
                    ),
                    "prediction": float(
                        p
                    )
                }

    return output


def predict_context(
    model,
    dataset,
    device,
    batch_size
):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model.eval()

    output = []

    with torch.no_grad():
        for batch in loader:
            pred = model(
                batch[
                    "text_bert"
                ].to(
                    device
                ),
                batch[
                    "audio"
                ].to(
                    device
                ),
                batch[
                    "vision"
                ].to(
                    device
                ),
                batch[
                    "audio_length"
                ].to(
                    device
                ),
                batch[
                    "vision_length"
                ].to(
                    device
                ),
                batch[
                    "context_text_bert"
                ].to(
                    device
                ),
                batch[
                    "context_mask"
                ].to(
                    device
                ),
                batch[
                    "context_similarity"
                ].to(
                    device
                ),
                batch[
                    "context_distance"
                ].to(
                    device
                )
            )

            pred = pred.clamp(
                -3.0,
                3.0
            )

            for i in range(
                len(
                    batch["id"]
                )
            ):
                output.append(
                    {
                        "id": batch[
                            "id"
                        ][i],
                        "label": float(
                            batch[
                                "label"
                            ][i]
                        ),
                        "prediction": float(
                            pred[
                                i
                            ].cpu()
                        ),
                        "target_row": int(
                            batch[
                                "target_row"
                            ][i]
                        ),
                        "context_row": int(
                            batch[
                                "context_row"
                            ][i]
                        ),
                        "candidate_order": int(
                            batch[
                                "candidate_order"
                            ][i]
                        ),
                        "similarity": float(
                            batch[
                                "context_similarity"
                            ][i]
                        ),
                        "distance": float(
                            batch[
                                "context_distance"
                            ][i]
                        ),
                        "context_mask": float(
                            batch[
                                "context_mask"
                            ][i]
                        )
                    }
                )

    return output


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
        default=16
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15
    )

    parser.add_argument(
        "--bert-lr",
        type=float,
        default=2e-5
    )

    parser.add_argument(
        "--head-lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--only-fold",
        type=int,
        default=None
    )

    args = parser.parse_args()

    seed_everything(
        args.seed
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    with open(
        FOLD_PATH,
        "r"
    ) as f:
        fold_data = json.load(
            f
        )

    base_dataset = MMSAPickleDataset(
        DATA_PATH,
        "train"
    )

    utility_rows = []

    out_root = Path(
        "outputs/oof_utility/mosi"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True
    )

    for fold in fold_data[
        "folds"
    ]:
        if args.only_fold is not None and int(fold["fold"]) != args.only_fold:
            continue
        fold_id = int(
            fold["fold"]
        )

        print()
        print(
            "=" * 70
        )

        print(
            "FOLD",
            fold_id
        )

        print(
            "=" * 70
        )

        train_rows = fold[
            "train_rows"
        ]

        heldout_rows = fold[
            "heldout_rows"
        ]

        train_loader_b0 = DataLoader(
            Subset(
                base_dataset,
                train_rows
            ),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        b0 = BertTAVRegression(
            bert_path=BERT_PATH,
            audio_dim=base_dataset.audio.shape[
                -1
            ],
            vision_dim=base_dataset.vision.shape[
                -1
            ],
            dropout=args.dropout
        ).to(
            device
        )

        train_b0(
            b0,
            train_loader_b0,
            device,
            args.epochs,
            args.bert_lr,
            args.head_lr,
            args.weight_decay
        )

        base_predictions = predict_b0(
            b0,
            base_dataset,
            heldout_rows,
            device,
            args.batch_size
        )

        train_context_dataset = SingleContextDataset(
            DATA_PATH,
            "train",
            CANDIDATE_PATH,
            rows=train_rows,
            expand_candidates=True
        )

        train_context_loader = DataLoader(
            train_context_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        context_model = BertTAVSingleContextRegression(
            bert_path=BERT_PATH,
            audio_dim=base_dataset.audio.shape[
                -1
            ],
            vision_dim=base_dataset.vision.shape[
                -1
            ],
            dropout=args.dropout
        ).to(
            device
        )

        context_model.load_state_dict(
            b0.state_dict(),
            strict=False
        )

        train_context(
            context_model,
            train_context_loader,
            device,
            args.epochs,
            args.bert_lr,
            args.head_lr,
            args.weight_decay
        )

        heldout_context_dataset = SingleContextDataset(
            DATA_PATH,
            "train",
            CANDIDATE_PATH,
            rows=heldout_rows,
            expand_candidates=True
        )

        context_predictions = predict_context(
            context_model,
            heldout_context_dataset,
            device,
            args.batch_size
        )

        for row in context_predictions:
            if row[
                "context_mask"
            ] <= 0:
                continue

            sid = row[
                "id"
            ]

            base = base_predictions[
                sid
            ]

            y = row[
                "label"
            ]

            base_error = abs(
                base[
                    "prediction"
                ]
                - y
            )

            context_error = abs(
                row[
                    "prediction"
                ]
                - y
            )

            utility = (
                base_error
                - context_error
            )

            utility_rows.append(
                {
                    "fold": fold_id,
                    "id": sid,
                    "target_row": row[
                        "target_row"
                    ],
                    "context_row": row[
                        "context_row"
                    ],
                    "candidate_order": row[
                        "candidate_order"
                    ],
                    "similarity": row[
                        "similarity"
                    ],
                    "distance": row[
                        "distance"
                    ],
                    "label": y,
                    "base_prediction": base[
                        "prediction"
                    ],
                    "context_prediction": row[
                        "prediction"
                    ],
                    "base_error": base_error,
                    "context_error": context_error,
                    "utility": utility
                }
            )

        fold_path = out_root / (
            f"fold_{fold_id}.json"
        )

        fold_rows = [
            x
            for x in utility_rows
            if x[
                "fold"
            ] == fold_id
        ]

        with fold_path.open(
            "w"
        ) as f:
            json.dump(
                fold_rows,
                f,
                indent=2
            )

        del b0
        del context_model

        torch.cuda.empty_cache()

    utility = np.asarray(
        [
            x["utility"]
            for x in utility_rows
        ],
        dtype=float
    )

    final = {
        "dataset": "mosi",
        "protocol": "5fold_video_group_oof",
        "candidate_source": CANDIDATE_PATH,
        "n_pairs": len(
            utility_rows
        ),
        "statistics": {
            "mean": float(
                utility.mean()
            ),
            "std": float(
                utility.std()
            ),
            "median": float(
                np.median(
                    utility
                )
            ),
            "helpful_fraction": float(
                np.mean(
                    utility > 0
                )
            ),
            "harmful_fraction": float(
                np.mean(
                    utility < 0
                )
            )
        },
        "pairs": utility_rows
    }

    out = Path(
        "data/context/mosi_oof_context_utility.json"
    )

    with out.open(
        "w"
    ) as f:
        json.dump(
            final,
            f,
            indent=2
        )

    print()
    print(
        "OOF PAIRS:",
        len(
            utility_rows
        )
    )

    print(
        json.dumps(
            final[
                "statistics"
            ],
            indent=2
        )
    )

    print(
        "OUTPUT:",
        out
    )


if __name__ == "__main__":
    main()
