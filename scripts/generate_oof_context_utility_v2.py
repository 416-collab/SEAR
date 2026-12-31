import argparse
import json
import pickle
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
from scripts.build_context_candidates_v3 import encode_split, build_candidates


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
FOLD_PATH = "data/context/mosi_oof_folds.json"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_b0_optimizer(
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
    optimizer = make_b0_optimizer(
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

            count += y.size(0)

        print(
            f"B0 epoch={epoch:02d} "
            f"loss={total / count:.6f}"
        )


def freeze_base(
    model
):
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.context_head.parameters():
        parameter.requires_grad = True

    model.context_scale.requires_grad = True


def train_context_head(
    model,
    loader,
    device,
    epochs,
    lr,
    weight_decay
):
    freeze_base(
        model
    )

    trainable = [
        p
        for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable,
        lr=lr,
        weight_decay=weight_decay
    )

    criterion = nn.SmoothL1Loss()

    for epoch in range(
        1,
        epochs + 1
    ):
        model.eval()
        model.context_head.train()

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
                trainable,
                1.0
            )

            optimizer.step()

            total += (
                loss.item()
                * y.size(0)
            )

            count += y.size(0)

        print(
            f"CTX epoch={epoch:02d} "
            f"loss={total / count:.6f} "
            f"context_scale={float(model.context_scale.detach().cpu()):.6f}"
        )


def predict_counterfactual(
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

    rows = []

    with torch.no_grad():
        for batch in loader:
            text_bert = batch[
                "text_bert"
            ].to(
                device
            )

            audio = batch[
                "audio"
            ].to(
                device
            )

            vision = batch[
                "vision"
            ].to(
                device
            )

            audio_length = batch[
                "audio_length"
            ].to(
                device
            )

            vision_length = batch[
                "vision_length"
            ].to(
                device
            )

            context_text = batch[
                "context_text_bert"
            ].to(
                device
            )

            context_mask = batch[
                "context_mask"
            ].to(
                device
            )

            similarity = batch[
                "context_similarity"
            ].to(
                device
            )

            distance = batch[
                "context_distance"
            ].to(
                device
            )

            pred_on = model(
                text_bert,
                audio,
                vision,
                audio_length,
                vision_length,
                context_text,
                context_mask,
                similarity,
                distance
            ).clamp(
                -3.0,
                3.0
            )

            pred_off = model(
                text_bert,
                audio,
                vision,
                audio_length,
                vision_length,
                context_text,
                torch.zeros_like(
                    context_mask
                ),
                similarity,
                distance
            ).clamp(
                -3.0,
                3.0
            )

            for i in range(
                len(
                    batch["id"]
                )
            ):
                if float(
                    batch[
                        "context_mask"
                    ][i]
                ) <= 0:
                    continue

                y = float(
                    batch[
                        "label"
                    ][i]
                )

                p0 = float(
                    pred_off[
                        i
                    ].cpu()
                )

                p1 = float(
                    pred_on[
                        i
                    ].cpu()
                )

                base_error = abs(
                    p0 - y
                )

                context_error = abs(
                    p1 - y
                )

                rows.append(
                    {
                        "id": batch[
                            "id"
                        ][i],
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
                        "semantic_rank": int(
                            batch[
                                "semantic_rank"
                            ][i]
                        ),
                        "recent_rank": int(
                            batch[
                                "recent_rank"
                            ][i]
                        ),
                        "source_code": int(
                            batch[
                                "source_code"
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
                        "label": y,
                        "prediction_without_context": p0,
                        "prediction_with_context": p1,
                        "base_error": base_error,
                        "context_error": context_error,
                        "utility": (
                            base_error
                            - context_error
                        )
                    }
                )

    return rows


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
        "--b0-epochs",
        type=int,
        default=15
    )

    parser.add_argument(
        "--context-epochs",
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
        "--context-lr",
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
        DATA_PATH,
        "rb"
    ) as f:
        raw = pickle.load(
            f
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

    all_rows = []

    out_root = Path(
        "outputs/oof_utility_v2/mosi"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True
    )

    for fold in fold_data[
        "folds"
    ]:
        fold_id = int(
            fold["fold"]
        )

        if (
            args.only_fold is not None
            and fold_id != args.only_fold
        ):
            continue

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

        train_loader = DataLoader(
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
            train_loader,
            device,
            args.b0_epochs,
            args.bert_lr,
            args.head_lr,
            args.weight_decay
        )

        embeddings = encode_split(
            b0,
            raw["train"],
            device,
            64
        )

        candidates, candidate_stats = build_candidates(
            raw["train"],
            embeddings,
            semantic_n=3,
            recent_n=2,
            total_n=5
        )

        candidate_file = (
            out_root
            / f"fold_{fold_id}_candidates.json"
        )

        with candidate_file.open(
            "w"
        ) as f:
            json.dump(
                {
                    "splits": {
                        "train": candidates
                    },
                    "stats": candidate_stats
                },
                f,
                indent=2
            )

        context_train_dataset = SingleContextDataset(
            DATA_PATH,
            "train",
            candidate_file,
            rows=train_rows,
            expand_candidates=True
        )

        context_train_loader = DataLoader(
            context_train_dataset,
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

        train_context_head(
            context_model,
            context_train_loader,
            device,
            args.context_epochs,
            args.context_lr,
            args.weight_decay
        )

        heldout_dataset = SingleContextDataset(
            DATA_PATH,
            "train",
            candidate_file,
            rows=heldout_rows,
            expand_candidates=True
        )

        fold_rows = predict_counterfactual(
            context_model,
            heldout_dataset,
            device,
            args.batch_size
        )

        for row in fold_rows:
            row[
                "fold"
            ] = fold_id

        utility = np.asarray(
            [
                row[
                    "utility"
                ]
                for row in fold_rows
            ],
            dtype=float
        )

        stats = {
            "n_pairs": len(
                fold_rows
            ),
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
            "mean_abs_utility": float(
                np.mean(
                    np.abs(
                        utility
                    )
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
            ),
            "strong_helpful_005": float(
                np.mean(
                    utility > 0.05
                )
            ),
            "strong_harmful_005": float(
                np.mean(
                    utility < -0.05
                )
            ),
            "context_scale": float(
                context_model
                .context_scale
                .detach()
                .cpu()
            )
        }

        print()
        print(
            "FOLD STATS:"
        )

        print(
            json.dumps(
                stats,
                indent=2
            )
        )

        with (
            out_root
            / f"fold_{fold_id}_utility.json"
        ).open(
            "w"
        ) as f:
            json.dump(
                {
                    "fold": fold_id,
                    "candidate_stats": candidate_stats,
                    "utility_stats": stats,
                    "pairs": fold_rows
                },
                f,
                indent=2
            )

        all_rows.extend(
            fold_rows
        )

        del b0
        del context_model

        torch.cuda.empty_cache()

    utility = np.asarray(
        [
            row["utility"]
            for row in all_rows
        ],
        dtype=float
    )

    final_stats = {
        "n_pairs": len(
            all_rows
        ),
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
        "mean_abs_utility": float(
            np.mean(
                np.abs(
                    utility
                )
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
        ),
        "strong_helpful_005": float(
            np.mean(
                utility > 0.05
            )
        ),
        "strong_harmful_005": float(
            np.mean(
                utility < -0.05
            )
        )
    }

    if args.only_fold is None:
        out = Path(
            "data/context/mosi_oof_context_utility_v2.json"
        )
    else:
        out = Path(
            f"data/context/mosi_oof_context_utility_v2_fold_{args.only_fold}.json"
        )

    with out.open(
        "w"
    ) as f:
        json.dump(
            {
                "protocol": "strict_video_group_oof_counterfactual",
                "statistics": final_stats,
                "pairs": all_rows
            },
            f,
            indent=2
        )

    print()
    print(
        "FINAL STATS:"
    )

    print(
        json.dumps(
            final_stats,
            indent=2
        )
    )

    print(
        "OUTPUT:",
        out
    )


if __name__ == "__main__":
    main()
