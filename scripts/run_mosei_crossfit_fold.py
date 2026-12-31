import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from metrics.sentiment import sentiment_metrics
from models.bert_tav_regression import BertTAVRegression
from models.cser_text_conditioned_nonverbal import (
    CSERTextConditionedNonverbal
)


DATA_PATH = (
    "/home/insuper/CSER_DATA/"
    "processed/MOSEI/unaligned_50.pkl"
)

BERT_PATH = (
    "/home/insuper/CSER_DATA/"
    "pretrained/bert-base-uncased"
)

OUT_ROOT = ROOT / "outputs/mosei_crossfit"

NUM_FOLDS = 5
NUM_SEGMENTS = 4
SEED = 42


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def video_id(sample_id):
    sample_id = str(sample_id)

    if "$_$" not in sample_id:
        raise RuntimeError(
            f"Unexpected MOSEI ID format: {sample_id}"
        )

    return sample_id.rsplit(
        "$_$",
        1
    )[0]


def build_video_folds(ids):
    groups = defaultdict(list)

    for index, sid in enumerate(ids):
        groups[
            video_id(sid)
        ].append(index)

    items = list(
        groups.items()
    )

    rng = np.random.default_rng(
        20261008
    )

    rng.shuffle(items)

    items.sort(
        key=lambda x: len(
            x[1]
        ),
        reverse=True
    )

    folds = [
        []
        for _ in range(
            NUM_FOLDS
        )
    ]

    sizes = [
        0
        for _ in range(
            NUM_FOLDS
        )
    ]

    videos = [
        set()
        for _ in range(
            NUM_FOLDS
        )
    ]

    for vid, indices in items:
        fold = int(
            np.argmin(
                sizes
            )
        )

        folds[
            fold
        ].extend(
            indices
        )

        videos[
            fold
        ].add(
            vid
        )

        sizes[
            fold
        ] += len(
            indices
        )

    for i in range(
        NUM_FOLDS
    ):
        for j in range(
            i + 1,
            NUM_FOLDS
        ):
            overlap = (
                videos[i]
                & videos[j]
            )

            if overlap:
                raise RuntimeError(
                    "Video leakage across folds"
                )

    return (
        [
            sorted(
                fold
            )
            for fold in folds
        ],
        sizes,
        [
            len(
                value
            )
            for value in videos
        ]
    )


def make_loader(
    dataset,
    batch_size,
    shuffle,
    seed
):
    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        generator=generator
        if shuffle
        else None
    )


def create_b0(
    full_train,
    device
):
    return BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=full_train.audio.shape[-1],
        vision_dim=full_train.vision.shape[-1],
        dropout=0.3
    ).to(
        device
    )


def b0_predict(
    model,
    loader,
    device
):
    model.eval()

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

            al = batch[
                "audio_length"
            ].to(
                device,
                non_blocking=True
            )

            vl = batch[
                "vision_length"
            ].to(
                device,
                non_blocking=True
            )

            y = batch[
                "label"
            ].cpu().numpy()

            p = model(
                text,
                audio,
                vision,
                al,
                vl
            )

            p = p.clamp(
                -3.0,
                3.0
            )

            labels.extend(
                y.tolist()
            )

            predictions.extend(
                p.cpu().tolist()
            )

    return sentiment_metrics(
        np.asarray(
            labels
        ),
        np.asarray(
            predictions
        )
    )


def train_b0(
    full_train,
    train_indices,
    valid_ds,
    device,
    fold,
    args
):
    train_subset = Subset(
        full_train,
        train_indices
    )

    train_loader = make_loader(
        train_subset,
        args.b0_batch_size,
        True,
        SEED
    )

    valid_loader = make_loader(
        valid_ds,
        args.b0_batch_size,
        False,
        SEED
    )

    model = create_b0(
        full_train,
        device
    )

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

    optimizer = torch.optim.AdamW(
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

    criterion = nn.SmoothL1Loss()

    best_mae = math.inf
    best_epoch = 0
    wait = 0

    out_dir = (
        OUT_ROOT
        / f"fold_{fold}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for epoch in range(
        1,
        args.b0_epochs + 1
    ):
        model.train()

        total = 0.0
        count = 0

        for batch in train_loader:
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

            al = batch[
                "audio_length"
            ].to(
                device,
                non_blocking=True
            )

            vl = batch[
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

            p = model(
                text,
                audio,
                vision,
                al,
                vl
            )

            loss = criterion(
                p,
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
                * y.shape[0]
            )

            count += y.shape[0]

        val = b0_predict(
            model,
            valid_loader,
            device
        )

        print(
            f"B0 fold={fold} "
            f"epoch={epoch:02d} "
            f"train={total/count:.6f} "
            f"val_mae={val['mae']:.6f} "
            f"corr={val['corr']:.6f}"
        )

        if (
            val["mae"]
            < best_mae
            - 1e-6
        ):
            best_mae = val[
                "mae"
            ]

            best_epoch = epoch
            wait = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "best_epoch": epoch,
                    "best_val_mae": best_mae
                },
                out_dir
                / "b0.pt"
            )
        else:
            wait += 1

        if (
            wait
            >= args.b0_patience
        ):
            break

    checkpoint = torch.load(
        out_dir
        / "b0.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    model.eval()

    return (
        model,
        checkpoint
    )


def segment_batch(
    model,
    vision_cpu,
    vision_lengths,
    device
):
    batch_size = vision_cpu.shape[
        0
    ]

    pieces = []
    lengths = []
    mapping = []

    positions = torch.zeros(
        batch_size,
        NUM_SEGMENTS,
        2,
        dtype=torch.float32
    )

    mask = torch.zeros(
        batch_size,
        NUM_SEGMENTS,
        dtype=torch.bool
    )

    for i in range(
        batch_size
    ):
        length = int(
            vision_lengths[i]
        )

        boundaries = np.linspace(
            0,
            length,
            NUM_SEGMENTS + 1
        ).astype(
            int
        )

        for segment in range(
            NUM_SEGMENTS
        ):
            start = int(
                boundaries[
                    segment
                ]
            )

            end = int(
                boundaries[
                    segment + 1
                ]
            )

            if end <= start:
                continue

            pieces.append(
                vision_cpu[
                    i,
                    start:end
                ]
            )

            lengths.append(
                end - start
            )

            mapping.append(
                (
                    i,
                    segment
                )
            )

            positions[
                i,
                segment,
                0
            ] = (
                start
                / length
            )

            positions[
                i,
                segment,
                1
            ] = (
                end
                / length
            )

            mask[
                i,
                segment
            ] = True

    padded = pad_sequence(
        pieces,
        batch_first=True
    )

    length_tensor = torch.tensor(
        lengths,
        dtype=torch.long
    )

    with torch.no_grad():
        encoded = model.vision_encoder(
            padded.to(
                device
            ),
            length_tensor.to(
                device
            )
        ).cpu()

    embeddings = torch.zeros(
        batch_size,
        NUM_SEGMENTS,
        encoded.shape[-1],
        dtype=torch.float32
    )

    for row, (
        sample_index,
        segment_index
    ) in enumerate(
        mapping
    ):
        embeddings[
            sample_index,
            segment_index
        ] = encoded[
            row
        ]

    return (
        embeddings,
        positions,
        mask
    )


def extract_features(
    model,
    dataset,
    device,
    batch_size
):
    loader = make_loader(
        dataset,
        batch_size,
        False,
        SEED
    )

    ids = []
    labels = []
    base_predictions = []
    target_embeddings = []
    vision_embeddings = []
    vision_positions = []
    vision_masks = []

    model.eval()

    with torch.no_grad():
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

            vision_cpu = batch[
                "vision"
            ].float()

            vision = vision_cpu.to(
                device,
                non_blocking=True
            )

            al = batch[
                "audio_length"
            ].to(
                device,
                non_blocking=True
            )

            vl_cpu = batch[
                "vision_length"
            ].long()

            vl = vl_cpu.to(
                device,
                non_blocking=True
            )

            input_ids = text_bert[
                :,
                0,
                :
            ].long()

            attention_mask = text_bert[
                :,
                1,
                :
            ].long()

            token_type_ids = text_bert[
                :,
                2,
                :
            ].long()

            bert_out = model.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            ht = model.text_proj(
                bert_out.last_hidden_state[
                    :,
                    0,
                    :
                ]
            )

            ha = model.audio_encoder(
                audio,
                al
            )

            hv = model.vision_encoder(
                vision,
                vl
            )

            text_score = model.text_head(
                ht
            ).squeeze(
                -1
            )

            delta = model.fusion(
                torch.cat(
                    [
                        ht,
                        ha,
                        hv
                    ],
                    dim=-1
                )
            ).squeeze(
                -1
            )

            base = (
                text_score
                + model.delta_scale
                * delta
            )

            (
                segment_embeddings,
                segment_positions,
                segment_mask
            ) = segment_batch(
                model,
                vision_cpu,
                vl_cpu,
                device
            )

            ids.extend(
                batch[
                    "id"
                ]
            )

            labels.append(
                batch[
                    "label"
                ].float().cpu()
            )

            base_predictions.append(
                base.float().cpu()
            )

            target_embeddings.append(
                ht.float().cpu()
            )

            vision_embeddings.append(
                segment_embeddings
            )

            vision_positions.append(
                segment_positions
            )

            vision_masks.append(
                segment_mask
            )

    return {
        "ids": [
            str(x)
            for x in ids
        ],
        "label": torch.cat(
            labels
        ),
        "base_prediction": torch.cat(
            base_predictions
        ),
        "target_embedding": torch.cat(
            target_embeddings
        ),
        "vision_embeddings": torch.cat(
            vision_embeddings
        ),
        "vision_positions": torch.cat(
            vision_positions
        ),
        "vision_mask": torch.cat(
            vision_masks
        )
    }


class FeatureDataset(Dataset):
    def __init__(
        self,
        cache
    ):
        self.cache = cache

    def __len__(self):
        return len(
            self.cache[
                "ids"
            ]
        )

    def __getitem__(
        self,
        index
    ):
        return {
            "id": self.cache[
                "ids"
            ][
                index
            ],
            "label": self.cache[
                "label"
            ][
                index
            ],
            "base_prediction": self.cache[
                "base_prediction"
            ][
                index
            ],
            "target_embedding": self.cache[
                "target_embedding"
            ][
                index
            ],
            "vision_embeddings": self.cache[
                "vision_embeddings"
            ][
                index
            ],
            "vision_positions": self.cache[
                "vision_positions"
            ][
                index
            ],
            "vision_mask": self.cache[
                "vision_mask"
            ][
                index
            ]
        }


def forward_vision(
    model,
    batch,
    device,
    force_null=False
):
    base = batch[
        "base_prediction"
    ].to(
        device
    )

    target = batch[
        "target_embedding"
    ].to(
        device
    )

    vision = batch[
        "vision_embeddings"
    ].to(
        device
    )

    positions = batch[
        "vision_positions"
    ].to(
        device
    )

    mask = batch[
        "vision_mask"
    ].to(
        device
    )

    if force_null:
        mask = torch.zeros_like(
            mask
        )

    batch_size = base.shape[
        0
    ]

    text_embeddings = torch.zeros(
        batch_size,
        1,
        256,
        device=device
    )

    text_qvr = torch.zeros(
        batch_size,
        1,
        3,
        device=device
    )

    text_types = torch.zeros(
        batch_size,
        1,
        dtype=torch.long,
        device=device
    )

    text_mask = torch.zeros(
        batch_size,
        1,
        dtype=torch.bool,
        device=device
    )

    audio_embeddings = torch.zeros(
        batch_size,
        1,
        128,
        device=device
    )

    audio_positions = torch.zeros(
        batch_size,
        1,
        2,
        device=device
    )

    audio_mask = torch.zeros(
        batch_size,
        1,
        dtype=torch.bool,
        device=device
    )

    return model(
        base_prediction=base,
        target_embedding=target,
        text_embeddings=text_embeddings,
        text_qvr=text_qvr,
        text_type_ids=text_types,
        text_mask=text_mask,
        audio_embeddings=audio_embeddings,
        audio_positions=audio_positions,
        audio_mask=audio_mask,
        vision_embeddings=vision,
        vision_positions=positions,
        vision_mask=mask,
        condition_text=False
    )


def evaluate_residual(
    model,
    loader,
    device
):
    model.eval()

    ids = []
    labels = []
    bases = []
    predictions = []

    with torch.no_grad():
        for batch in loader:
            output = forward_vision(
                model,
                batch,
                device
            )

            ids.extend(
                batch[
                    "id"
                ]
            )

            labels.extend(
                batch[
                    "label"
                ].numpy().tolist()
            )

            bases.extend(
                batch[
                    "base_prediction"
                ].numpy().tolist()
            )

            predictions.extend(
                output[
                    "prediction"
                ].cpu().tolist()
            )

    y = np.asarray(
        labels,
        dtype=float
    )

    base = np.asarray(
        bases,
        dtype=float
    )

    prediction = np.asarray(
        predictions,
        dtype=float
    )

    raw_mae = float(
        np.mean(
            np.abs(
                prediction
                - y
            )
        )
    )

    base_clip = np.clip(
        base,
        -3.0,
        3.0
    )

    pred_clip = np.clip(
        prediction,
        -3.0,
        3.0
    )

    return {
        "ids": [
            str(x)
            for x in ids
        ],
        "labels": y,
        "base": base_clip,
        "vision": pred_clip,
        "selection_mae_raw": raw_mae,
        "base_metrics": sentiment_metrics(
            y,
            base_clip
        ),
        "vision_metrics": sentiment_metrics(
            y,
            pred_clip
        )
    }


def train_residual(
    calibration_cache,
    valid_cache,
    test_cache,
    device,
    fold,
    args
):
    seed_all(
        SEED
    )

    calibration_ds = FeatureDataset(
        calibration_cache
    )

    valid_ds = FeatureDataset(
        valid_cache
    )

    test_ds = FeatureDataset(
        test_cache
    )

    train_loader = make_loader(
        calibration_ds,
        args.residual_batch_size,
        True,
        SEED
    )

    valid_loader = make_loader(
        valid_ds,
        args.residual_batch_size,
        False,
        SEED
    )

    test_loader = make_loader(
        test_ds,
        args.residual_batch_size,
        False,
        SEED
    )

    model = CSERTextConditionedNonverbal(
        text_dim=256,
        audio_dim=128,
        vision_dim=128,
        hidden_dim=128,
        dropout=0.2
    ).to(
        device
    )

    first_batch = next(
        iter(
            valid_loader
        )
    )

    model.eval()

    with torch.no_grad():
        null_output = forward_vision(
            model,
            first_batch,
            device,
            force_null=True
        )

        null_diff = float(
            (
                null_output[
                    "prediction"
                ]
                - first_batch[
                    "base_prediction"
                ].to(
                    device
                )
            )
            .abs()
            .max()
            .cpu()
        )

    print(
        "NULL INVARIANCE:",
        f"{null_diff:.12f}"
    )

    if null_diff > 1e-7:
        raise RuntimeError(
            "Null invariance failed"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    criterion = nn.SmoothL1Loss()

    best = math.inf
    best_epoch = 0
    wait = 0

    out_dir = (
        OUT_ROOT
        / f"fold_{fold}"
    )

    for epoch in range(
        1,
        args.residual_epochs + 1
    ):
        model.train()

        total = 0.0
        count = 0

        for batch in train_loader:
            optimizer.zero_grad(
                set_to_none=True
            )

            output = forward_vision(
                model,
                batch,
                device
            )

            y = batch[
                "label"
            ].to(
                device
            )

            loss = criterion(
                output[
                    "prediction"
                ],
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
                * y.shape[0]
            )

            count += y.shape[0]

        validation = evaluate_residual(
            model,
            valid_loader,
            device
        )

        print(
            f"VISION fold={fold} "
            f"epoch={epoch:02d} "
            f"train={total/count:.6f} "
            f"val_raw={validation['selection_mae_raw']:.6f} "
            f"base={validation['base_metrics']['mae']:.6f} "
            f"vision={validation['vision_metrics']['mae']:.6f} "
            f"gain={validation['base_metrics']['mae'] - validation['vision_metrics']['mae']:+.6f}"
        )

        if (
            validation[
                "selection_mae_raw"
            ]
            < best
            - 1e-6
        ):
            best = validation[
                "selection_mae_raw"
            ]

            best_epoch = epoch
            wait = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "best_epoch": epoch,
                    "selection_val_mae": best
                },
                out_dir
                / "vision.pt"
            )
        else:
            wait += 1

        if (
            wait
            >= args.residual_patience
        ):
            break

    checkpoint = torch.load(
        out_dir
        / "vision.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    validation = evaluate_residual(
        model,
        valid_loader,
        device
    )

    test = evaluate_residual(
        model,
        test_loader,
        device
    )

    return (
        model,
        validation,
        test,
        best_epoch
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold",
        type=int,
        choices=range(
            NUM_FOLDS
        ),
        required=True
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--b0-batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--b0-epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--b0-patience",
        type=int,
        default=5
    )

    parser.add_argument(
        "--residual-batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--residual-epochs",
        type=int,
        default=40
    )

    parser.add_argument(
        "--residual-patience",
        type=int,
        default=8
    )

    args = parser.parse_args()

    seed_all(
        SEED
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    train_ds = MMSAPickleDataset(
        DATA_PATH,
        "train"
    )

    valid_ds = MMSAPickleDataset(
        DATA_PATH,
        "valid"
    )

    test_ds = MMSAPickleDataset(
        DATA_PATH,
        "test"
    )

    (
        folds,
        fold_sizes,
        fold_video_counts
    ) = build_video_folds(
        train_ds.ids
    )

    calibration_indices = folds[
        args.fold
    ]

    calibration_set = set(
        calibration_indices
    )

    train_indices = [
        index
        for index in range(
            len(
                train_ds
            )
        )
        if index
        not in calibration_set
    ]

    train_videos = {
        video_id(
            train_ds.ids[
                index
            ]
        )
        for index in train_indices
    }

    calibration_videos = {
        video_id(
            train_ds.ids[
                index
            ]
        )
        for index in calibration_indices
    }

    overlap = (
        train_videos
        & calibration_videos
    )

    if overlap:
        raise RuntimeError(
            "Train/calibration video leakage"
        )

    print(
        "CROSSFIT FOLD AUDIT"
    )

    print(
        "fold=",
        args.fold
    )

    print(
        "all_fold_sizes=",
        fold_sizes
    )

    print(
        "all_fold_video_counts=",
        fold_video_counts
    )

    print(
        "b0_train_samples=",
        len(
            train_indices
        )
    )

    print(
        "calibration_samples=",
        len(
            calibration_indices
        )
    )

    print(
        "video_overlap=",
        len(
            overlap
        )
    )

    b0, b0_checkpoint = train_b0(
        train_ds,
        train_indices,
        valid_ds,
        device,
        args.fold,
        args
    )

    print(
        "B0 BEST EPOCH:",
        b0_checkpoint[
            "best_epoch"
        ]
    )

    print(
        "BUILDING CLEAN CALIBRATION FEATURES"
    )

    calibration_cache = extract_features(
        b0,
        Subset(
            train_ds,
            calibration_indices
        ),
        device,
        32
    )

    print(
        "BUILDING VALID FEATURES"
    )

    valid_cache = extract_features(
        b0,
        valid_ds,
        device,
        32
    )

    print(
        "BUILDING TEST FEATURES"
    )

    test_cache = extract_features(
        b0,
        test_ds,
        device,
        32
    )

    (
        vision_model,
        validation,
        test,
        best_epoch
    ) = train_residual(
        calibration_cache,
        valid_cache,
        test_cache,
        device,
        args.fold,
        args
    )

    out_dir = (
        OUT_ROOT
        / f"fold_{args.fold}"
    )

    np.savez_compressed(
        out_dir
        / "test_predictions.npz",
        ids=np.asarray(
            test[
                "ids"
            ]
        ),
        labels=test[
            "labels"
        ],
        base=test[
            "base"
        ],
        vision=test[
            "vision"
        ]
    )

    np.savez_compressed(
        out_dir
        / "valid_predictions.npz",
        ids=np.asarray(
            validation[
                "ids"
            ]
        ),
        labels=validation[
            "labels"
        ],
        base=validation[
            "base"
        ],
        vision=validation[
            "vision"
        ]
    )

    result = {
        "fold": args.fold,
        "protocol": (
            "video_grouped_crossfit_calibration"
        ),
        "b0_train_samples": len(
            train_indices
        ),
        "calibration_samples": len(
            calibration_indices
        ),
        "video_overlap": len(
            overlap
        ),
        "b0_best_epoch": b0_checkpoint[
            "best_epoch"
        ],
        "vision_best_epoch": best_epoch,
        "validation": {
            "base": validation[
                "base_metrics"
            ],
            "vision": validation[
                "vision_metrics"
            ],
            "mae_gain": (
                validation[
                    "base_metrics"
                ][
                    "mae"
                ]
                - validation[
                    "vision_metrics"
                ][
                    "mae"
                ]
            )
        },
        "test": {
            "base": test[
                "base_metrics"
            ],
            "vision": test[
                "vision_metrics"
            ],
            "mae_gain": (
                test[
                    "base_metrics"
                ][
                    "mae"
                ]
                - test[
                    "vision_metrics"
                ][
                    "mae"
                ]
            )
        }
    }

    (
        out_dir
        / "result.json"
    ).write_text(
        json.dumps(
            result,
            indent=2
        )
    )

    print()
    print(
        "CROSSFIT FOLD RESULT"
    )

    print(
        json.dumps(
            result,
            indent=2
        )
    )


if __name__ == "__main__":
    main()
