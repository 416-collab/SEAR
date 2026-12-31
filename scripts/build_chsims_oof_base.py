import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (
    DataLoader,
    Subset
)


ROOT = Path(
    "/home/insuper/CSER-Net"
)

sys.path.insert(
    0,
    str(ROOT)
)


from data.loaders.mmsa_pickle import MMSAPickleDataset
from models.bert_tav_regression import BertTAVRegression


DATA_PATH = (
    "/home/insuper/CSER_DATA/"
    "processed/CHSIMS/unaligned_39.pkl"
)

BERT_PATH = (
    "/home/insuper/CSER_DATA/"
    "pretrained/bert-base-chinese"
)

OUT_DIR = (
    ROOT
    / "outputs/chsims_oof/base_seed_42"
)

BASE_SEED = 42
N_FOLDS = 5

CLIP_MIN = -1.0
CLIP_MAX = 1.0


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def video_group(sample_id):
    sample_id = str(sample_id)

    if "$_$" not in sample_id:
        raise ValueError(
            f"Unexpected CH-SIMS ID: {sample_id}"
        )

    return sample_id.split(
        "$_$",
        1
    )[0]


def make_outer_folds(ids):
    groups = {}

    for index, sample_id in enumerate(ids):
        group = video_group(
            sample_id
        )

        groups.setdefault(
            group,
            []
        ).append(
            index
        )

    group_names = sorted(
        groups.keys()
    )

    rng = random.Random(
        BASE_SEED
    )

    rng.shuffle(
        group_names
    )

    # Greedy balance by sample count.
    group_names = sorted(
        group_names,
        key=lambda g: len(
            groups[g]
        ),
        reverse=True
    )

    fold_groups = [
        []
        for _ in range(
            N_FOLDS
        )
    ]

    fold_counts = [
        0
        for _ in range(
            N_FOLDS
        )
    ]

    for group in group_names:
        minimum = min(
            fold_counts
        )

        candidates = [
            i
            for i, count
            in enumerate(
                fold_counts
            )
            if count == minimum
        ]

        chosen = rng.choice(
            candidates
        )

        fold_groups[
            chosen
        ].append(
            group
        )

        fold_counts[
            chosen
        ] += len(
            groups[
                group
            ]
        )

    fold_indices = []

    for fold in range(
        N_FOLDS
    ):
        held = []

        for group in fold_groups[
            fold
        ]:
            held.extend(
                groups[
                    group
                ]
            )

        fold_indices.append(
            np.asarray(
                sorted(
                    held
                ),
                dtype=np.int64
            )
        )

    all_held = np.concatenate(
        fold_indices
    )

    if sorted(
        all_held.tolist()
    ) != list(
        range(
            len(ids)
        )
    ):
        raise RuntimeError(
            "Outer folds do not cover train exactly once"
        )

    return (
        fold_indices,
        fold_groups
    )


def make_inner_split(
    ids,
    outer_train_indices,
    fold
):
    group_to_indices = {}

    for index in outer_train_indices:
        group = video_group(
            ids[
                int(index)
            ]
        )

        group_to_indices.setdefault(
            group,
            []
        ).append(
            int(
                index
            )
        )

    groups = list(
        group_to_indices.keys()
    )

    rng = random.Random(
        10000
        + BASE_SEED
        + fold
    )

    rng.shuffle(
        groups
    )

    target = max(
        1,
        int(
            round(
                0.15
                * len(
                    outer_train_indices
                )
            )
        )
    )

    inner_valid_groups = []
    count = 0

    for group in groups:
        inner_valid_groups.append(
            group
        )

        count += len(
            group_to_indices[
                group
            ]
        )

        if count >= target:
            break

    valid_group_set = set(
        inner_valid_groups
    )

    inner_train = []
    inner_valid = []

    for index in outer_train_indices:
        group = video_group(
            ids[
                int(index)
            ]
        )

        if group in valid_group_set:
            inner_valid.append(
                int(
                    index
                )
            )
        else:
            inner_train.append(
                int(
                    index
                )
            )

    train_groups = {
        video_group(
            ids[i]
        )
        for i in inner_train
    }

    valid_groups = {
        video_group(
            ids[i]
        )
        for i in inner_valid
    }

    if (
        train_groups
        & valid_groups
    ):
        raise RuntimeError(
            "Inner video-group leakage"
        )

    return (
        np.asarray(
            inner_train,
            dtype=np.int64
        ),
        np.asarray(
            inner_valid,
            dtype=np.int64
        )
    )


def make_loader(
    dataset,
    indices,
    batch_size,
    shuffle,
    seed
):
    subset = Subset(
        dataset,
        [
            int(i)
            for i in indices
        ]
    )

    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        generator=(
            generator
            if shuffle
            else None
        )
    )


def make_model(
    dataset,
    device
):
    return BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=dataset.audio.shape[
            -1
        ],
        vision_dim=dataset.vision.shape[
            -1
        ],
        dropout=0.3
    ).to(
        device
    )


def make_optimizer(
    model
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
        if id(p)
        not in bert_ids
    ]

    return torch.optim.AdamW(
        [
            {
                "params": bert_params,
                "lr": 2e-5
            },
            {
                "params": head_params,
                "lr": 1e-4
            }
        ],
        weight_decay=1e-4
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    device
):
    model.train()

    criterion = nn.SmoothL1Loss()

    total_loss = 0.0
    total_count = 0

    for batch in loader:
        text = batch[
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

        label = batch[
            "label"
        ].to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        prediction = model(
            text,
            audio,
            vision,
            audio_lengths,
            vision_lengths
        )

        loss = criterion(
            prediction,
            label
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        count = label.shape[
            0
        ]

        total_loss += (
            float(
                loss.detach()
            )
            * count
        )

        total_count += count

    return (
        total_loss
        / total_count
    )


def predict_loader(
    model,
    loader,
    device
):
    model.eval()

    ids = []
    labels = []
    predictions = []

    with torch.no_grad():
        for batch in loader:
            text = batch[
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

            label = batch[
                "label"
            ]

            prediction = model(
                text,
                audio,
                vision,
                audio_lengths,
                vision_lengths
            )

            prediction = prediction.clamp(
                CLIP_MIN,
                CLIP_MAX
            )

            ids.extend(
                batch[
                    "id"
                ]
            )

            labels.extend(
                label.numpy().tolist()
            )

            predictions.extend(
                prediction.cpu().numpy().tolist()
            )

    return (
        ids,
        np.asarray(
            labels,
            dtype=np.float64
        ),
        np.asarray(
            predictions,
            dtype=np.float64
        )
    )


def mae(
    labels,
    predictions
):
    return float(
        np.mean(
            np.abs(
                labels
                - predictions
            )
        )
    )


def corr(
    labels,
    predictions
):
    if (
        np.std(
            labels
        ) == 0
        or np.std(
            predictions
        ) == 0
    ):
        return 0.0

    return float(
        np.corrcoef(
            labels,
            predictions
        )[0, 1]
    )


def acc2_nonzero(
    labels,
    predictions
):
    mask = (
        labels != 0
    )

    if not np.any(
        mask
    ):
        return 0.0

    return float(
        np.mean(
            (
                predictions[
                    mask
                ]
                > 0
            )
            ==
            (
                labels[
                    mask
                ]
                > 0
            )
        )
    )


def metrics(
    labels,
    predictions
):
    return {
        "mae": mae(
            labels,
            predictions
        ),
        "corr": corr(
            labels,
            predictions
        ),
        "acc2_nonzero": (
            acc2_nonzero(
                labels,
                predictions
            )
        )
    }


def select_epoch(
    dataset,
    inner_train,
    inner_valid,
    device,
    batch_size,
    max_epochs,
    patience,
    fold
):
    seed_everything(
        BASE_SEED
    )

    train_loader = make_loader(
        dataset,
        inner_train,
        batch_size,
        True,
        BASE_SEED
    )

    valid_loader = make_loader(
        dataset,
        inner_valid,
        batch_size,
        False,
        BASE_SEED
    )

    model = make_model(
        dataset,
        device
    )

    optimizer = make_optimizer(
        model
    )

    best_mae = float(
        "inf"
    )

    best_epoch = -1
    wait = 0

    history = []

    for epoch in range(
        1,
        max_epochs + 1
    ):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        (
            _,
            labels,
            predictions
        ) = predict_loader(
            model,
            valid_loader,
            device
        )

        valid_mae = mae(
            labels,
            predictions
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": (
                    train_loss
                ),
                "inner_valid_mae": (
                    valid_mae
                )
            }
        )

        print(
            f"fold={fold} "
            f"selection_epoch={epoch:02d} "
            f"train_loss={train_loss:.6f} "
            f"inner_val_mae={valid_mae:.6f}",
            flush=True
        )

        if (
            valid_mae
            < best_mae
        ):
            best_mae = (
                valid_mae
            )

            best_epoch = epoch
            wait = 0

        else:
            wait += 1

        if (
            wait
            >= patience
        ):
            break

    if best_epoch == max_epochs:
        raise RuntimeError(
            f"Fold {fold} hit max epoch "
            f"{max_epochs}. Increase budget."
        )

    del model

    torch.cuda.empty_cache()

    return (
        best_epoch,
        best_mae,
        history
    )


def refit_and_predict(
    dataset,
    outer_train,
    outer_held,
    best_epoch,
    device,
    batch_size,
    fold
):
    seed_everything(
        BASE_SEED
    )

    train_loader = make_loader(
        dataset,
        outer_train,
        batch_size,
        True,
        BASE_SEED
    )

    held_loader = make_loader(
        dataset,
        outer_held,
        batch_size,
        False,
        BASE_SEED
    )

    model = make_model(
        dataset,
        device
    )

    optimizer = make_optimizer(
        model
    )

    for epoch in range(
        1,
        best_epoch + 1
    ):
        loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        print(
            f"fold={fold} "
            f"refit_epoch={epoch:02d}/"
            f"{best_epoch} "
            f"loss={loss:.6f}",
            flush=True
        )

    (
        held_ids,
        held_labels,
        held_predictions
    ) = predict_loader(
        model,
        held_loader,
        device
    )

    del model

    torch.cuda.empty_cache()

    return (
        held_ids,
        held_labels,
        held_predictions
    )


def run_fold(args):
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = MMSAPickleDataset(
        DATA_PATH,
        "train"
    )

    ids = list(
        dataset.ids
    )

    (
        folds,
        fold_groups
    ) = make_outer_folds(
        ids
    )

    held = folds[
        args.fold
    ]

    held_set = set(
        held.tolist()
    )

    outer_train = np.asarray(
        [
            i
            for i in range(
                len(
                    dataset
                )
            )
            if i not in held_set
        ],
        dtype=np.int64
    )

    (
        inner_train,
        inner_valid
    ) = make_inner_split(
        ids,
        outer_train,
        args.fold
    )

    outer_train_groups = {
        video_group(
            ids[
                int(i)
            ]
        )
        for i in outer_train
    }

    held_groups = {
        video_group(
            ids[
                int(i)
            ]
        )
        for i in held
    }

    if (
        outer_train_groups
        & held_groups
    ):
        raise RuntimeError(
            "Outer video-group leakage"
        )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    print(
        "========================================"
    )

    print(
        "CH-SIMS CLEAN OOF B0"
    )

    print(
        "FOLD:",
        args.fold
    )

    print(
        "outer_train:",
        len(
            outer_train
        )
    )

    print(
        "outer_held:",
        len(
            held
        )
    )

    print(
        "inner_train:",
        len(
            inner_train
        )
    )

    print(
        "inner_valid:",
        len(
            inner_valid
        )
    )

    print(
        "held_video_groups:",
        len(
            held_groups
        )
    )

    (
        best_epoch,
        best_inner_mae,
        history
    ) = select_epoch(
        dataset,
        inner_train,
        inner_valid,
        device,
        args.batch_size,
        args.max_epochs,
        args.patience,
        args.fold
    )

    (
        held_ids,
        held_labels,
        held_predictions
    ) = refit_and_predict(
        dataset,
        outer_train,
        held,
        best_epoch,
        device,
        args.batch_size,
        args.fold
    )

    result = {
        "fold": args.fold,
        "base_seed": BASE_SEED,
        "best_epoch": (
            best_epoch
        ),
        "best_inner_valid_mae": (
            best_inner_mae
        ),
        "outer_train_samples": int(
            len(
                outer_train
            )
        ),
        "outer_held_samples": int(
            len(
                held
            )
        ),
        "held_groups": sorted(
            held_groups
        ),
        "held_metrics": metrics(
            held_labels,
            held_predictions
        ),
        "history": history
    }

    np.savez(
        OUT_DIR
        / f"fold_{args.fold}.npz",
        indices=held,
        ids=np.asarray(
            held_ids,
            dtype=str
        ),
        labels=held_labels,
        predictions=held_predictions
    )

    (
        OUT_DIR
        / f"fold_{args.fold}_summary.json"
    ).write_text(
        json.dumps(
            result,
            indent=2
        )
    )

    print()
    print(
        "FOLD RESULT:"
    )

    print(
        json.dumps(
            result,
            indent=2
        )
    )


def train_full_model(
    dataset,
    epochs,
    device,
    batch_size
):
    seed_everything(
        BASE_SEED
    )

    indices = np.arange(
        len(
            dataset
        ),
        dtype=np.int64
    )

    loader = make_loader(
        dataset,
        indices,
        batch_size,
        True,
        BASE_SEED
    )

    model = make_model(
        dataset,
        device
    )

    optimizer = make_optimizer(
        model
    )

    for epoch in range(
        1,
        epochs + 1
    ):
        loss = train_one_epoch(
            model,
            loader,
            optimizer,
            device
        )

        print(
            f"full_train_epoch="
            f"{epoch:02d}/{epochs} "
            f"loss={loss:.6f}",
            flush=True
        )

    return model


def finalize(args):
    train_dataset = (
        MMSAPickleDataset(
            DATA_PATH,
            "train"
        )
    )

    valid_dataset = (
        MMSAPickleDataset(
            DATA_PATH,
            "valid"
        )
    )

    n = len(
        train_dataset
    )

    oof_predictions = np.full(
        n,
        np.nan,
        dtype=np.float64
    )

    oof_labels = np.full(
        n,
        np.nan,
        dtype=np.float64
    )

    assigned = np.zeros(
        n,
        dtype=np.int64
    )

    best_epochs = []

    fold_metrics = []

    for fold in range(
        N_FOLDS
    ):
        npz_path = (
            OUT_DIR
            / f"fold_{fold}.npz"
        )

        summary_path = (
            OUT_DIR
            / f"fold_{fold}_summary.json"
        )

        if (
            not npz_path.exists()
            or not summary_path.exists()
        ):
            raise FileNotFoundError(
                f"Missing fold {fold}"
            )

        data = np.load(
            npz_path,
            allow_pickle=False
        )

        summary = json.loads(
            summary_path.read_text()
        )

        indices = data[
            "indices"
        ].astype(
            np.int64
        )

        oof_predictions[
            indices
        ] = data[
            "predictions"
        ]

        oof_labels[
            indices
        ] = data[
            "labels"
        ]

        assigned[
            indices
        ] += 1

        best_epochs.append(
            int(
                summary[
                    "best_epoch"
                ]
            )
        )

        fold_metrics.append(
            summary[
                "held_metrics"
            ]
        )

    if not np.all(
        assigned == 1
    ):
        raise RuntimeError(
            "Every train sample must receive "
            "exactly one OOF prediction"
        )

    if (
        np.isnan(
            oof_predictions
        ).any()
    ):
        raise RuntimeError(
            "OOF prediction missing"
        )

    full_epochs = int(
        round(
            float(
                np.median(
                    best_epochs
                )
            )
        )
    )

    full_epochs = max(
        full_epochs,
        1
    )

    print()
    print(
        "OOF BEST EPOCHS:",
        best_epochs
    )

    print(
        "FULL TRAIN EPOCHS "
        "(median):",
        full_epochs
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    full_model = (
        train_full_model(
            train_dataset,
            full_epochs,
            device,
            args.batch_size
        )
    )

    valid_indices = np.arange(
        len(
            valid_dataset
        ),
        dtype=np.int64
    )

    valid_loader = make_loader(
        valid_dataset,
        valid_indices,
        args.batch_size,
        False,
        BASE_SEED
    )

    (
        valid_ids,
        valid_labels,
        valid_predictions
    ) = predict_loader(
        full_model,
        valid_loader,
        device
    )

    checkpoint_path = (
        OUT_DIR
        / "full_train_checkpoint.pt"
    )

    torch.save(
        {
            "model": (
                full_model.state_dict()
            ),
            "epochs": (
                full_epochs
            ),
            "base_seed": (
                BASE_SEED
            ),
            "protocol": (
                "train_only_grouped_nested_epoch_"
                "selection_then_full_refit"
            )
        },
        checkpoint_path
    )

    train_ids = np.asarray(
        train_dataset.ids,
        dtype=str
    )

    train_labels = np.asarray(
        train_dataset.labels,
        dtype=np.float64
    )

    if not np.allclose(
        train_labels,
        oof_labels
    ):
        raise RuntimeError(
            "OOF labels do not align with "
            "original train order"
        )

    np.savez(
        OUT_DIR
        / "clean_oof_base.npz",
        train_ids=train_ids,
        train_labels=train_labels,
        train_oof_predictions=(
            oof_predictions
        ),
        valid_ids=np.asarray(
            valid_ids,
            dtype=str
        ),
        valid_labels=(
            valid_labels
        ),
        valid_base_predictions=(
            valid_predictions
        )
    )

    summary = {
        "dataset": "chsims",
        "base_seed": (
            BASE_SEED
        ),
        "protocol": (
            "5_fold_video_grouped_outer_oof_"
            "with_inner_grouped_epoch_selection"
        ),
        "test_touched": False,
        "fold_best_epochs": (
            best_epochs
        ),
        "full_train_epochs": (
            full_epochs
        ),
        "oof_train_metrics": metrics(
            train_labels,
            oof_predictions
        ),
        "official_validation_base_metrics": (
            metrics(
                valid_labels,
                valid_predictions
            )
        ),
        "fold_held_metrics": (
            fold_metrics
        ),
        "checkpoint": str(
            checkpoint_path
        )
    }

    (
        OUT_DIR
        / "clean_oof_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2
        )
    )

    print()
    print(
        "CH-SIMS CLEAN OOF BASE SUMMARY"
    )

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print()
    print(
        "IMPORTANT: TEST SPLIT WAS NOT LOADED"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold",
        type=int,
        choices=list(
            range(
                N_FOLDS
            )
        )
    )

    parser.add_argument(
        "--finalize",
        action="store_true"
    )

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
        "--max-epochs",
        type=int,
        default=40
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.finalize:
        finalize(
            args
        )
        return

    if args.fold is None:
        raise SystemExit(
            "Use --fold 0..4 or --finalize"
        )

    run_fold(
        args
    )


if __name__ == "__main__":
    main()
