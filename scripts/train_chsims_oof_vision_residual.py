import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import (
    Dataset,
    DataLoader
)


ROOT = Path("/home/insuper/CSER-Net")
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset


DATA_PATH = (
    "/home/insuper/CSER_DATA/"
    "processed/CHSIMS/unaligned_39.pkl"
)

BASE_CACHE = (
    ROOT
    / "outputs/chsims_oof/base_seed_42/"
      "clean_oof_base.npz"
)

OUT_ROOT = (
    ROOT
    / "outputs/chsims_oof/selective_vision"
)

NUM_SEGMENTS = 4
CLIP_MIN = -1.0
CLIP_MAX = 1.0


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def vision_features(dataset):
    n = len(dataset)

    dim = dataset.vision.shape[-1]

    feature_dim = (
        dim * 2
        + 2
    )

    features = np.zeros(
        (
            n,
            NUM_SEGMENTS,
            feature_dim
        ),
        dtype=np.float32
    )

    mask = np.zeros(
        (
            n,
            NUM_SEGMENTS
        ),
        dtype=bool
    )

    for index in range(n):
        length = int(
            dataset.vision_lengths[
                index
            ]
        )

        length = max(
            1,
            min(
                length,
                dataset.vision.shape[1]
            )
        )

        values = dataset.vision[
            index,
            :length
        ].astype(
            np.float32
        )

        boundaries = np.linspace(
            0,
            length,
            NUM_SEGMENTS + 1
        ).astype(
            np.int64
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

            x = values[
                start:end
            ]

            mean = x.mean(
                axis=0
            )

            std = x.std(
                axis=0
            )

            position = np.asarray(
                [
                    start / length,
                    end / length
                ],
                dtype=np.float32
            )

            features[
                index,
                segment
            ] = np.concatenate(
                [
                    mean,
                    std,
                    position
                ]
            )

            mask[
                index,
                segment
            ] = True

    return (
        features,
        mask
    )


def fit_normalizer(
    train_features,
    train_mask
):
    flat = train_features.reshape(
        -1,
        train_features.shape[-1]
    )

    valid = train_mask.reshape(
        -1
    )

    values = flat[
        valid
    ]

    mean = values.mean(
        axis=0
    ).astype(
        np.float32
    )

    std = values.std(
        axis=0
    ).astype(
        np.float32
    )

    std = np.where(
        std < 1e-6,
        1.0,
        std
    ).astype(
        np.float32
    )

    return mean, std


def normalize_features(
    features,
    mask,
    mean,
    std
):
    output = (
        features
        - mean[
            None,
            None,
            :
        ]
    ) / std[
        None,
        None,
        :
    ]

    output = output.astype(
        np.float32
    )

    output[
        ~mask
    ] = 0.0

    return output


class ResidualDataset(Dataset):
    def __init__(
        self,
        base,
        labels,
        vision,
        vision_mask
    ):
        self.base = torch.tensor(
            base,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.float32
        )

        self.vision = torch.tensor(
            vision,
            dtype=torch.float32
        )

        self.vision_mask = torch.tensor(
            vision_mask,
            dtype=torch.bool
        )

    def __len__(self):
        return len(
            self.labels
        )

    def __getitem__(
        self,
        index
    ):
        return {
            "base": self.base[
                index
            ],
            "label": self.labels[
                index
            ],
            "vision": self.vision[
                index
            ],
            "vision_mask": (
                self.vision_mask[
                    index
                ]
            )
        }


class SelectiveVisionResidual(
    nn.Module
):
    def __init__(
        self,
        feature_dim,
        hidden_dim=128,
        dropout=0.2
    ):
        super().__init__()

        self.vision_encoder = (
            nn.Sequential(
                nn.Linear(
                    feature_dim,
                    hidden_dim
                ),
                nn.LayerNorm(
                    hidden_dim
                ),
                nn.GELU(),
                nn.Dropout(
                    dropout
                )
            )
        )

        self.base_encoder = (
            nn.Sequential(
                nn.Linear(
                    1,
                    64
                ),
                nn.GELU()
            )
        )

        self.attention = (
            nn.Sequential(
                nn.Linear(
                    hidden_dim + 64,
                    64
                ),
                nn.Tanh(),
                nn.Linear(
                    64,
                    1
                )
            )
        )

        self.delta_head = (
            nn.Sequential(
                nn.Linear(
                    hidden_dim,
                    64
                ),
                nn.GELU(),
                nn.Dropout(
                    dropout
                ),
                nn.Linear(
                    64,
                    1
                )
            )
        )

        self.selector = (
            nn.Sequential(
                nn.Linear(
                    hidden_dim + 64,
                    64
                ),
                nn.GELU(),
                nn.Linear(
                    64,
                    2
                )
            )
        )

        # sigmoid(-2.197...) = 0.10
        self.correction_logit = (
            nn.Parameter(
                torch.tensor(
                    -2.1972246
                )
            )
        )

    def forward(
        self,
        base,
        vision,
        vision_mask
    ):
        h = self.vision_encoder(
            vision
        )

        base_h = self.base_encoder(
            base.unsqueeze(
                -1
            )
        )

        expanded_base = (
            base_h.unsqueeze(
                1
            ).expand(
                -1,
                h.shape[1],
                -1
            )
        )

        scores = self.attention(
            torch.cat(
                [
                    h,
                    expanded_base
                ],
                dim=-1
            )
        ).squeeze(
            -1
        )

        scores = scores.masked_fill(
            ~vision_mask,
            -1e9
        )

        attention = torch.softmax(
            scores,
            dim=1
        )

        attention = (
            attention
            * vision_mask.float()
        )

        denominator = (
            attention.sum(
                dim=1,
                keepdim=True
            ).clamp_min(
                1e-8
            )
        )

        attention = (
            attention
            / denominator
        )

        pooled = torch.sum(
            attention.unsqueeze(
                -1
            )
            * h,
            dim=1
        )

        raw_delta = torch.tanh(
            self.delta_head(
                pooled
            ).squeeze(
                -1
            )
        )

        selector_logits = (
            self.selector(
                torch.cat(
                    [
                        pooled,
                        base_h
                    ],
                    dim=-1
                )
            )
        )

        selector_weights = (
            torch.softmax(
                selector_logits,
                dim=-1
            )
        )

        vision_weight = (
            selector_weights[
                :,
                1
            ]
        )

        available = (
            vision_mask.any(
                dim=1
            )
        )

        scale = torch.sigmoid(
            self.correction_logit
        )

        correction = (
            available.float()
            * vision_weight
            * scale
            * raw_delta
        )

        prediction = (
            base
            + correction
        )

        return {
            "prediction": prediction,
            "correction": correction,
            "vision_weight": (
                vision_weight
            ),
            "null_weight": (
                selector_weights[
                    :,
                    0
                ]
            ),
            "attention": attention,
            "scale": scale
        }


def metrics(
    labels,
    predictions
):
    labels = np.asarray(
        labels,
        dtype=float
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    mae = float(
        np.mean(
            np.abs(
                labels
                - predictions
            )
        )
    )

    if (
        np.std(
            labels
        ) > 0
        and np.std(
            predictions
        ) > 0
    ):
        corr = float(
            np.corrcoef(
                labels,
                predictions
            )[0, 1]
        )
    else:
        corr = 0.0

    nonzero = (
        labels != 0
    )

    acc2 = float(
        np.mean(
            (
                predictions[
                    nonzero
                ]
                > 0
            )
            ==
            (
                labels[
                    nonzero
                ]
                > 0
            )
        )
    )

    return {
        "mae": mae,
        "corr": corr,
        "acc2_nonzero": acc2
    }


def evaluate(
    model,
    loader,
    device
):
    model.eval()

    predictions = []
    labels = []
    bases = []
    corrections = []
    vision_weights = []
    null_weights = []

    with torch.no_grad():
        for batch in loader:
            base = batch[
                "base"
            ].to(
                device
            )

            label = batch[
                "label"
            ].to(
                device
            )

            vision = batch[
                "vision"
            ].to(
                device
            )

            vision_mask = batch[
                "vision_mask"
            ].to(
                device
            )

            output = model(
                base,
                vision,
                vision_mask
            )

            prediction = (
                output[
                    "prediction"
                ].clamp(
                    CLIP_MIN,
                    CLIP_MAX
                )
            )

            predictions.extend(
                prediction.cpu().tolist()
            )

            labels.extend(
                label.cpu().tolist()
            )

            bases.extend(
                base.cpu().tolist()
            )

            corrections.extend(
                output[
                    "correction"
                ].abs().cpu().tolist()
            )

            vision_weights.extend(
                output[
                    "vision_weight"
                ].cpu().tolist()
            )

            null_weights.extend(
                output[
                    "null_weight"
                ].cpu().tolist()
            )

    result = metrics(
        labels,
        predictions
    )

    base_result = metrics(
        labels,
        bases
    )

    result[
        "base_mae"
    ] = base_result[
        "mae"
    ]

    result[
        "base_corr"
    ] = base_result[
        "corr"
    ]

    result[
        "base_acc2_nonzero"
    ] = base_result[
        "acc2_nonzero"
    ]

    result[
        "mae_gain"
    ] = (
        base_result[
            "mae"
        ]
        - result[
            "mae"
        ]
    )

    result[
        "mean_abs_correction"
    ] = float(
        np.mean(
            corrections
        )
    )

    result[
        "mean_vision_weight"
    ] = float(
        np.mean(
            vision_weights
        )
    )

    result[
        "mean_null_weight"
    ] = float(
        np.mean(
            null_weights
        )
    )

    return result


def null_invariance(
    model,
    dataset,
    device
):
    count = min(
        32,
        len(
            dataset
        )
    )

    base = dataset.base[
        :count
    ].to(
        device
    )

    vision = dataset.vision[
        :count
    ].to(
        device
    )

    no_vision = torch.zeros_like(
        dataset.vision_mask[
            :count
        ],
        dtype=torch.bool
    ).to(
        device
    )

    model.eval()

    with torch.no_grad():
        prediction = model(
            base,
            vision,
            no_vision
        )[
            "prediction"
        ]

    difference = (
        prediction
        - base
    ).abs().max().item()

    return float(
        difference
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True
    )

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=12
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4
    )

    args = parser.parse_args()

    seed_everything(
        args.seed
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    cache = np.load(
        BASE_CACHE,
        allow_pickle=False
    )

    train_ds_raw = (
        MMSAPickleDataset(
            DATA_PATH,
            "train"
        )
    )

    valid_ds_raw = (
        MMSAPickleDataset(
            DATA_PATH,
            "valid"
        )
    )

    train_ids = np.asarray(
        train_ds_raw.ids,
        dtype=str
    )

    valid_ids = np.asarray(
        valid_ds_raw.ids,
        dtype=str
    )

    if not np.array_equal(
        train_ids,
        cache[
            "train_ids"
        ].astype(
            str
        )
    ):
        raise RuntimeError(
            "TRAIN ID ALIGNMENT FAILURE"
        )

    if not np.array_equal(
        valid_ids,
        cache[
            "valid_ids"
        ].astype(
            str
        )
    ):
        raise RuntimeError(
            "VALID ID ALIGNMENT FAILURE"
        )

    (
        train_vision,
        train_mask
    ) = vision_features(
        train_ds_raw
    )

    (
        valid_vision,
        valid_mask
    ) = vision_features(
        valid_ds_raw
    )

    mean, std = fit_normalizer(
        train_vision,
        train_mask
    )

    train_vision = (
        normalize_features(
            train_vision,
            train_mask,
            mean,
            std
        )
    )

    valid_vision = (
        normalize_features(
            valid_vision,
            valid_mask,
            mean,
            std
        )
    )

    train_dataset = ResidualDataset(
        cache[
            "train_oof_predictions"
        ],
        cache[
            "train_labels"
        ],
        train_vision,
        train_mask
    )

    valid_dataset = ResidualDataset(
        cache[
            "valid_base_predictions"
        ],
        cache[
            "valid_labels"
        ],
        valid_vision,
        valid_mask
    )

    generator = torch.Generator()

    generator.manual_seed(
        args.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    feature_dim = (
        train_vision.shape[
            -1
        ]
    )

    model = SelectiveVisionResidual(
        feature_dim=feature_dim,
        hidden_dim=128,
        dropout=0.2
    ).to(
        device
    )

    initial_null_diff = (
        null_invariance(
            model,
            train_dataset,
            device
        )
    )

    if initial_null_diff != 0.0:
        raise RuntimeError(
            "NULL INVARIANCE FAILED "
            f"BEFORE TRAINING: "
            f"{initial_null_diff}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=(
            args.weight_decay
        )
    )

    criterion = nn.SmoothL1Loss()

    out_dir = (
        OUT_ROOT
        / f"seed_{args.seed}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_mae = float(
        "inf"
    )

    best_epoch = -1
    wait = 0

    for epoch in range(
        1,
        args.epochs + 1
    ):
        model.train()

        total_loss = 0.0
        total_count = 0

        for batch in train_loader:
            base = batch[
                "base"
            ].to(
                device
            )

            label = batch[
                "label"
            ].to(
                device
            )

            vision = batch[
                "vision"
            ].to(
                device
            )

            vision_mask = batch[
                "vision_mask"
            ].to(
                device
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            output = model(
                base,
                vision,
                vision_mask
            )

            loss = criterion(
                output[
                    "prediction"
                ],
                label
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            count = label.shape[0]

            total_loss += (
                float(
                    loss.detach()
                )
                * count
            )

            total_count += count

        validation = evaluate(
            model,
            valid_loader,
            device
        )

        print(
            f"seed={args.seed} "
            f"epoch={epoch:03d} "
            f"train_loss="
            f"{total_loss/total_count:.6f} "
            f"val_base="
            f"{validation['base_mae']:.6f} "
            f"val_vision="
            f"{validation['mae']:.6f} "
            f"gain="
            f"{validation['mae_gain']:+.6f}",
            flush=True
        )

        if (
            validation[
                "mae"
            ]
            < best_mae
        ):
            best_mae = (
                validation[
                    "mae"
                ]
            )

            best_epoch = epoch
            wait = 0

            torch.save(
                {
                    "model": (
                        model.state_dict()
                    ),
                    "seed": (
                        args.seed
                    ),
                    "best_epoch": (
                        best_epoch
                    ),
                    "feature_mean": (
                        mean
                    ),
                    "feature_std": (
                        std
                    ),
                    "feature_dim": (
                        feature_dim
                    ),
                    "num_segments": (
                        NUM_SEGMENTS
                    ),
                    "protocol": (
                        "clean_oof_scalar_plus_"
                        "raw_vision_temporal_stats"
                    )
                },
                out_dir
                / "checkpoint.pt"
            )

        else:
            wait += 1

        if (
            wait
            >= args.patience
        ):
            break

    checkpoint = torch.load(
        out_dir
        / "checkpoint.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    final_null_diff = (
        null_invariance(
            model,
            valid_dataset,
            device
        )
    )

    if final_null_diff != 0.0:
        raise RuntimeError(
            "NULL INVARIANCE FAILED "
            f"AFTER TRAINING: "
            f"{final_null_diff}"
        )

    train_result = evaluate(
        model,
        train_loader,
        device
    )

    validation = evaluate(
        model,
        valid_loader,
        device
    )

    result = {
        "dataset": "chsims",
        "seed": args.seed,
        "protocol": (
            "clean_oof_selective_vision_"
            "validation_only"
        ),
        "test_touched": False,
        "best_epoch": (
            checkpoint[
                "best_epoch"
            ]
        ),
        "null_invariance": {
            "before_training_max_abs_diff": (
                initial_null_diff
            ),
            "after_training_max_abs_diff": (
                final_null_diff
            )
        },
        "train_oof": (
            train_result
        ),
        "validation": (
            validation
        ),
        "correction_scale": float(
            torch.sigmoid(
                model.correction_logit
            ).detach().cpu()
        ),
        "training": vars(
            args
        )
    }

    (
        out_dir
        / "metrics.json"
    ).write_text(
        json.dumps(
            result,
            indent=2
        )
    )

    print()
    print(
        "CH-SIMS OOF SELECTIVE VISION RESULT"
    )

    print(
        json.dumps(
            result,
            indent=2
        )
    )

    print()
    print(
        "IMPORTANT: TEST SPLIT WAS NOT LOADED"
    )


if __name__ == "__main__":
    main()
