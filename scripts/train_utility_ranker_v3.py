import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
UTILITY_PATH = "data/context/mosi_oof_context_utility_v2.json"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"
OUT_ROOT = Path("outputs/utility_ranker_v3/mosi")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_pool(x):
    mask = np.any(
        np.abs(x) > 1e-8,
        axis=1
    )

    if not mask.any():
        return np.zeros(
            x.shape[-1],
            dtype=np.float32
        )

    return x[mask].mean(
        axis=0
    ).astype(
        np.float32
    )


def cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na < 1e-12 or nb < 1e-12:
        return 0.0

    return float(
        np.dot(a, b)
        / (na * nb)
    )


def macro_f1(y_true, y_pred):
    scores = []

    for c in range(3):
        tp = np.sum(
            (y_true == c)
            & (y_pred == c)
        )

        fp = np.sum(
            (y_true != c)
            & (y_pred == c)
        )

        fn = np.sum(
            (y_true == c)
            & (y_pred != c)
        )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        scores.append(
            f1
        )

    return float(
        np.mean(scores)
    )


def class_f1(y_true, y_pred, c):
    tp = np.sum(
        (y_true == c)
        & (y_pred == c)
    )

    fp = np.sum(
        (y_true != c)
        & (y_pred == c)
    )

    fn = np.sum(
        (y_true == c)
        & (y_pred != c)
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    return (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )


class UtilityDataset(Dataset):
    def __init__(
        self,
        pairs,
        raw_text,
        audio_pool,
        vision_pool
    ):
        self.rows = []

        for row in pairs:
            utility = float(
                row["utility"]
            )

            if utility > 0.05:
                label = 2
            elif utility < -0.05:
                label = 0
            else:
                label = 1

            target_row = int(
                row["target_row"]
            )

            context_row = int(
                row["context_row"]
            )

            semantic_rank = int(
                row.get(
                    "semantic_rank",
                    0
                )
            )

            recent_rank = int(
                row.get(
                    "recent_rank",
                    0
                )
            )

            source_code = int(
                row.get(
                    "source_code",
                    2
                )
            )

            source = [
                0.0,
                0.0,
                0.0
            ]

            if 0 <= source_code <= 2:
                source[
                    source_code
                ] = 1.0

            a_cos = cosine(
                audio_pool[
                    target_row
                ],
                audio_pool[
                    context_row
                ]
            )

            v_cos = cosine(
                vision_pool[
                    target_row
                ],
                vision_pool[
                    context_row
                ]
            )

            meta = [
                float(
                    row["similarity"]
                ),
                float(
                    np.log1p(
                        row["distance"]
                    )
                ),
                (
                    1.0
                    / semantic_rank
                    if semantic_rank > 0
                    else 0.0
                ),
                (
                    1.0
                    / recent_rank
                    if recent_rank > 0
                    else 0.0
                ),
                source[0],
                source[1],
                source[2],
                a_cos,
                v_cos
            ]

            self.rows.append(
                {
                    "target_text": str(
                        raw_text[
                            target_row
                        ]
                    ),
                    "context_text": str(
                        raw_text[
                            context_row
                        ]
                    ),
                    "meta": np.asarray(
                        meta,
                        dtype=np.float32
                    ),
                    "label": label,
                    "utility": utility,
                    "fold": int(
                        row["fold"]
                    )
                }
            )

    def __len__(self):
        return len(
            self.rows
        )

    def __getitem__(self, idx):
        return self.rows[
            idx
        ]


class PairCollator:
    def __init__(
        self,
        tokenizer,
        max_length
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        encoded = self.tokenizer(
            [
                x[
                    "target_text"
                ]
                for x in batch
            ],
            [
                x[
                    "context_text"
                ]
                for x in batch
            ],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        encoded[
            "meta"
        ] = torch.tensor(
            np.stack(
                [
                    x[
                        "meta"
                    ]
                    for x in batch
                ]
            ),
            dtype=torch.float32
        )

        encoded[
            "label"
        ] = torch.tensor(
            [
                x[
                    "label"
                ]
                for x in batch
            ],
            dtype=torch.long
        )

        encoded[
            "utility"
        ] = torch.tensor(
            [
                x[
                    "utility"
                ]
                for x in batch
            ],
            dtype=torch.float32
        )

        return encoded


class UtilityRanker(nn.Module):
    def __init__(
        self,
        bert_path,
        dropout=0.2
    ):
        super().__init__()

        self.bert = AutoModel.from_pretrained(
            bert_path,
            local_files_only=True
        )

        self.text_proj = nn.Sequential(
            nn.Linear(
                768,
                256
            ),
            nn.LayerNorm(
                256
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            )
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                265,
                192
            ),
            nn.LayerNorm(
                192
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                192,
                96
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            )
        )

        self.classifier = nn.Linear(
            96,
            3
        )

        self.regressor = nn.Linear(
            96,
            1
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids,
        meta
    ):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        h = self.text_proj(
            out.last_hidden_state[
                :, 0, :
            ]
        )

        h = self.fusion(
            torch.cat(
                [
                    h,
                    meta
                ],
                dim=-1
            )
        )

        logits = self.classifier(
            h
        )

        utility = self.regressor(
            h
        ).squeeze(
            -1
        )

        return logits, utility


def make_loader(
    dataset,
    indices,
    collator,
    batch_size,
    shuffle
):
    subset = torch.utils.data.Subset(
        dataset,
        indices
    )

    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator
    )


def evaluate(
    model,
    loader,
    device
):
    model.eval()

    ys = []
    preds = []
    utility_true = []
    utility_pred = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch[
                "input_ids"
            ].to(
                device
            )

            attention_mask = batch[
                "attention_mask"
            ].to(
                device
            )

            token_type_ids = batch.get(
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

            meta = batch[
                "meta"
            ].to(
                device
            )

            logits, u = model(
                input_ids,
                attention_mask,
                token_type_ids,
                meta
            )

            pred = logits.argmax(
                dim=-1
            )

            ys.extend(
                batch[
                    "label"
                ].numpy().tolist()
            )

            preds.extend(
                pred.cpu().numpy().tolist()
            )

            utility_true.extend(
                batch[
                    "utility"
                ].numpy().tolist()
            )

            utility_pred.extend(
                u.cpu().numpy().tolist()
            )

    y = np.asarray(
        ys
    )

    p = np.asarray(
        preds
    )

    ut = np.asarray(
        utility_true
    )

    up = np.asarray(
        utility_pred
    )

    corr = (
        float(
            np.corrcoef(
                ut,
                up
            )[0, 1]
        )
        if np.std(ut) > 0
        and np.std(up) > 0
        else 0.0
    )

    return {
        "accuracy": float(
            np.mean(
                y == p
            )
        ),
        "macro_f1": macro_f1(
            y,
            p
        ),
        "harmful_f1": class_f1(
            y,
            p,
            0
        ),
        "neutral_f1": class_f1(
            y,
            p,
            1
        ),
        "helpful_f1": class_f1(
            y,
            p,
            2
        ),
        "utility_corr": corr
    }


def train_fold(
    dataset,
    train_indices,
    val_indices,
    tokenizer,
    args,
    device,
    fold_id
):
    collator = PairCollator(
        tokenizer,
        args.max_length
    )

    train_loader = make_loader(
        dataset,
        train_indices,
        collator,
        args.batch_size,
        True
    )

    val_loader = make_loader(
        dataset,
        val_indices,
        collator,
        args.batch_size,
        False
    )

    model = UtilityRanker(
        BERT_PATH,
        dropout=args.dropout
    ).to(
        device
    )

    train_labels = np.asarray(
        [
            dataset.rows[
                i
            ][
                "label"
            ]
            for i in train_indices
        ]
    )

    counts = np.bincount(
        train_labels,
        minlength=3
    ).astype(
        np.float32
    )

    weights = (
        counts.sum()
        / (
            3.0
            * np.clip(
                counts,
                1.0,
                None
            )
        )
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    criterion_cls = nn.CrossEntropyLoss(
        weight=class_weights
    )

    criterion_reg = nn.SmoothL1Loss()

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

    optimizer = torch.optim.AdamW(
        [
            {
                "params": bert_params,
                "lr": args.bert_lr
            },
            {
                "params": head_params,
                "lr": args.head_lr
            }
        ],
        weight_decay=args.weight_decay
    )

    best = None
    best_state = None
    best_epoch = 0

    for epoch in range(
        1,
        args.epochs + 1
    ):
        model.train()

        total = 0.0
        count = 0

        for batch in train_loader:
            input_ids = batch[
                "input_ids"
            ].to(
                device,
                non_blocking=True
            )

            attention_mask = batch[
                "attention_mask"
            ].to(
                device,
                non_blocking=True
            )

            token_type_ids = batch.get(
                "token_type_ids"
            )

            if token_type_ids is None:
                token_type_ids = torch.zeros_like(
                    input_ids
                )
            else:
                token_type_ids = token_type_ids.to(
                    device,
                    non_blocking=True
                )

            meta = batch[
                "meta"
            ].to(
                device,
                non_blocking=True
            )

            label = batch[
                "label"
            ].to(
                device,
                non_blocking=True
            )

            utility = batch[
                "utility"
            ].to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits, utility_hat = model(
                input_ids,
                attention_mask,
                token_type_ids,
                meta
            )

            loss_cls = criterion_cls(
                logits,
                label
            )

            loss_reg = criterion_reg(
                utility_hat,
                utility
            )

            loss = (
                loss_cls
                + 0.25
                * loss_reg
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total += (
                loss.item()
                * label.size(0)
            )

            count += label.size(
                0
            )

        metrics = evaluate(
            model,
            val_loader,
            device
        )

        print(
            f"fold={fold_id} "
            f"epoch={epoch:02d} "
            f"loss={total / count:.6f} "
            f"macro_f1={metrics['macro_f1']:.4f} "
            f"help_f1={metrics['helpful_f1']:.4f} "
            f"harm_f1={metrics['harmful_f1']:.4f} "
            f"utility_corr={metrics['utility_corr']:.4f}"
        )

        if (
            best is None
            or metrics[
                "macro_f1"
            ] > best[
                "macro_f1"
            ]
        ):
            best = metrics
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu()
                for k, v
                in model.state_dict().items()
            }

    model.load_state_dict(
        best_state
    )

    return (
        best,
        best_epoch,
        best_state
    )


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
        default=64
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=6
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
        default=0.2
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=96
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    seed_everything(
        args.seed
    )

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        DATA_PATH,
        "rb"
    ) as f:
        raw = pickle.load(
            f
        )[
            "train"
        ]

    with open(
        UTILITY_PATH,
        "r"
    ) as f:
        utility_data = json.load(
            f
        )

    audio_pool = np.stack(
        [
            masked_pool(
                x
            )
            for x in raw[
                "audio"
            ]
        ]
    )

    vision_pool = np.stack(
        [
            masked_pool(
                x
            )
            for x in raw[
                "vision"
            ]
        ]
    )

    dataset = UtilityDataset(
        utility_data[
            "pairs"
        ],
        raw[
            "raw_text"
        ],
        audio_pool,
        vision_pool
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BERT_PATH,
        local_files_only=True
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    cv_results = []
    best_epochs = []

    for fold_id in range(
        5
    ):
        train_indices = [
            i
            for i, row
            in enumerate(
                dataset.rows
            )
            if row[
                "fold"
            ] != fold_id
        ]

        val_indices = [
            i
            for i, row
            in enumerate(
                dataset.rows
            )
            if row[
                "fold"
            ] == fold_id
        ]

        best, best_epoch, state = train_fold(
            dataset,
            train_indices,
            val_indices,
            tokenizer,
            args,
            device,
            fold_id
        )

        cv_results.append(
            {
                "fold": fold_id,
                "best_epoch": best_epoch,
                **best
            }
        )

        best_epochs.append(
            best_epoch
        )

        torch.save(
            state,
            OUT_ROOT
            / f"fold_{fold_id}.pt"
        )

        torch.cuda.empty_cache()

    keys = [
        "accuracy",
        "macro_f1",
        "harmful_f1",
        "neutral_f1",
        "helpful_f1",
        "utility_corr"
    ]

    summary = {}

    for key in keys:
        x = np.asarray(
            [
                row[
                    key
                ]
                for row in cv_results
            ],
            dtype=float
        )

        summary[
            key
        ] = {
            "mean": float(
                x.mean()
            ),
            "std": float(
                x.std(
                    ddof=1
                )
            )
        }

    result = {
        "thresholds": {
            "harmful": -0.05,
            "helpful": 0.05
        },
        "cv": cv_results,
        "summary": summary,
        "median_best_epoch": int(
            np.median(
                best_epochs
            )
        )
    }

    with (
        OUT_ROOT
        / "cv_summary.json"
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
        "UTILITY RANKER 5-FOLD SUMMARY"
    )

    print(
        json.dumps(
            result,
            indent=2
        )
    )

    print(
        "OUTPUT:",
        OUT_ROOT
        / "cv_summary.json"
    )


if __name__ == "__main__":
    main()
