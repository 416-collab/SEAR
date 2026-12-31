import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(
    "/home/insuper/CSER-Net"
)

sys.path.insert(
    0,
    str(ROOT)
)


from data.loaders.mmsa_pickle import MMSAPickleDataset
from metrics.sentiment import sentiment_metrics
from models.bert_tav_regression import BertTAVRegression

from scripts.train_chsims_oof_vision_residual import (
    SelectiveVisionResidual,
    ResidualDataset,
    vision_features,
    normalize_features,
)


DATA_PATH = (
    "/home/insuper/CSER_DATA/"
    "processed/CHSIMS/unaligned_39.pkl"
)

BERT_PATH = (
    "/home/insuper/CSER_DATA/"
    "pretrained/bert-base-chinese"
)

BASE_CHECKPOINT = (
    ROOT
    / "outputs/chsims_oof/base_seed_42/"
      "full_train_checkpoint.pt"
)

RESIDUAL_ROOT = (
    ROOT
    / "outputs/chsims_oof/selective_vision"
)

OUT_DIR = (
    ROOT
    / "outputs/chsims_oof/"
      "frozen_vision_test"
)

SEEDS = [
    1,
    42,
    2026
]

CLIP_MIN = -1.0
CLIP_MAX = 1.0


def base_predict(
    model,
    dataset,
    device
):
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    ids = []
    labels = []
    predictions = []

    model.eval()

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

            pred = model(
                text,
                audio,
                vision,
                audio_lengths,
                vision_lengths
            )

            pred = pred.clamp(
                CLIP_MIN,
                CLIP_MAX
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

            predictions.extend(
                pred.cpu().numpy().tolist()
            )

    return (
        np.asarray(
            ids,
            dtype=str
        ),
        np.asarray(
            labels,
            dtype=np.float64
        ),
        np.asarray(
            predictions,
            dtype=np.float64
        )
    )


def evaluate_residual(
    seed,
    base_predictions,
    labels,
    raw_test_dataset,
    device
):
    checkpoint_path = (
        RESIDUAL_ROOT
        / f"seed_{seed}"
        / "checkpoint.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    mean = np.asarray(
        checkpoint[
            "feature_mean"
        ],
        dtype=np.float32
    )

    std = np.asarray(
        checkpoint[
            "feature_std"
        ],
        dtype=np.float32
    )

    (
        vision,
        vision_mask
    ) = vision_features(
        raw_test_dataset
    )

    vision = normalize_features(
        vision,
        vision_mask,
        mean,
        std
    )

    dataset = ResidualDataset(
        base_predictions,
        labels,
        vision,
        vision_mask
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    model = SelectiveVisionResidual(
        feature_dim=int(
            checkpoint[
                "feature_dim"
            ]
        ),
        hidden_dim=128,
        dropout=0.2
    ).to(
        device
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    model.eval()

    predictions = []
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

            vision_batch = batch[
                "vision"
            ].to(
                device
            )

            mask_batch = batch[
                "vision_mask"
            ].to(
                device
            )

            output = model(
                base,
                vision_batch,
                mask_batch
            )

            prediction = output[
                "prediction"
            ].clamp(
                CLIP_MIN,
                CLIP_MAX
            )

            predictions.extend(
                prediction.cpu().numpy().tolist()
            )

            corrections.extend(
                output[
                    "correction"
                ].abs().cpu().numpy().tolist()
            )

            vision_weights.extend(
                output[
                    "vision_weight"
                ].cpu().numpy().tolist()
            )

            null_weights.extend(
                output[
                    "null_weight"
                ].cpu().numpy().tolist()
            )

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    # Explicit null-invariance test after loading
    count = min(
        32,
        len(
            dataset
        )
    )

    base_null = dataset.base[
        :count
    ].to(
        device
    )

    vision_null = dataset.vision[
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

    with torch.no_grad():
        null_prediction = model(
            base_null,
            vision_null,
            no_vision
        )[
            "prediction"
        ]

    null_diff = float(
        (
            null_prediction
            - base_null
        ).abs().max().cpu()
    )

    if null_diff != 0.0:
        raise RuntimeError(
            f"Seed {seed}: null invariance failed: "
            f"{null_diff}"
        )

    metrics = sentiment_metrics(
        labels,
        predictions
    )

    return {
        "predictions": predictions,
        "metrics": metrics,
        "mean_abs_correction": float(
            np.mean(
                corrections
            )
        ),
        "mean_vision_weight": float(
            np.mean(
                vision_weights
            )
        ),
        "mean_null_weight": float(
            np.mean(
                null_weights
            )
        ),
        "correction_scale": float(
            torch.sigmoid(
                model.correction_logit
            ).detach().cpu()
        ),
        "null_invariance_max_abs_diff": (
            null_diff
        )
    }


def mean_std(
    values
):
    x = np.asarray(
        values,
        dtype=np.float64
    )

    return {
        "mean": float(
            x.mean()
        ),
        "std": float(
            x.std(
                ddof=1
            )
        )
    }


def main():
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    test_dataset = MMSAPickleDataset(
        DATA_PATH,
        "test"
    )

    base_model = BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=test_dataset.audio.shape[
            -1
        ],
        vision_dim=test_dataset.vision.shape[
            -1
        ],
        dropout=0.3
    ).to(
        device
    )

    base_checkpoint = torch.load(
        BASE_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    base_model.load_state_dict(
        base_checkpoint[
            "model"
        ]
    )

    (
        ids,
        labels,
        base_predictions
    ) = base_predict(
        base_model,
        test_dataset,
        device
    )

    base_metrics = sentiment_metrics(
        labels,
        base_predictions
    )

    per_seed = {}

    residual_predictions = {}

    for seed in SEEDS:
        result = evaluate_residual(
            seed,
            base_predictions,
            labels,
            test_dataset,
            device
        )

        metrics = result[
            "metrics"
        ]

        gain = float(
            base_metrics[
                "mae"
            ]
            - metrics[
                "mae"
            ]
        )

        per_seed[
            str(
                seed
            )
        ] = {
            "base_mae": float(
                base_metrics[
                    "mae"
                ]
            ),
            "vision_mae": float(
                metrics[
                    "mae"
                ]
            ),
            "mae_gain": gain,
            "metrics": metrics,
            "mean_abs_correction": (
                result[
                    "mean_abs_correction"
                ]
            ),
            "mean_vision_weight": (
                result[
                    "mean_vision_weight"
                ]
            ),
            "mean_null_weight": (
                result[
                    "mean_null_weight"
                ]
            ),
            "correction_scale": (
                result[
                    "correction_scale"
                ]
            ),
            "null_invariance_max_abs_diff": (
                result[
                    "null_invariance_max_abs_diff"
                ]
            )
        }

        residual_predictions[
            seed
        ] = result[
            "predictions"
        ]

    gains = [
        per_seed[
            str(
                seed
            )
        ][
            "mae_gain"
        ]
        for seed in SEEDS
    ]

    vision_maes = [
        per_seed[
            str(
                seed
            )
        ][
            "vision_mae"
        ]
        for seed in SEEDS
    ]

    metric_names = [
        "mae",
        "corr",
        "acc2_nonzero",
        "f1_nonzero",
        "acc2_all",
        "f1_all"
    ]

    aggregate_metrics = {}

    for metric in metric_names:
        values = [
            per_seed[
                str(
                    seed
                )
            ][
                "metrics"
            ][
                metric
            ]
            for seed in SEEDS
            if metric
            in per_seed[
                str(
                    seed
                )
            ][
                "metrics"
            ]
        ]

        if values:
            aggregate_metrics[
                metric
            ] = mean_std(
                values
            )

    summary = {
        "dataset": "chsims",
        "evaluation": (
            "single_frozen_test_evaluation_"
            "after_validation_only_retention"
        ),
        "architecture_frozen_before_test": True,
        "test_used_for_selection": False,
        "base_protocol": (
            base_checkpoint.get(
                "protocol"
            )
        ),
        "base_train_epochs": (
            base_checkpoint.get(
                "epochs"
            )
        ),
        "residual_seeds": SEEDS,
        "base_test_metrics": (
            base_metrics
        ),
        "per_seed": (
            per_seed
        ),
        "aggregate": {
            "vision_metrics": (
                aggregate_metrics
            ),
            "mae_gain": mean_std(
                gains
            ),
            "winning_seeds": int(
                np.sum(
                    np.asarray(
                        gains
                    )
                    > 0
                )
            ),
            "vision_mae": mean_std(
                vision_maes
            )
        },
        "post_test_rule": (
            "report_result_as_observed; "
            "no architecture or hyperparameter "
            "changes based on test outcome"
        )
    }

    output_json = (
        OUT_DIR
        / "frozen_test_summary.json"
    )

    output_json.write_text(
        json.dumps(
            summary,
            indent=2
        )
    )

    csv_path = (
        OUT_DIR
        / "predictions.csv"
    )

    with csv_path.open(
        "w",
        newline=""
    ) as f:
        writer = csv.writer(
            f
        )

        writer.writerow(
            [
                "id",
                "label",
                "base_prediction",
                "vision_seed_1",
                "vision_seed_42",
                "vision_seed_2026"
            ]
        )

        for i in range(
            len(
                ids
            )
        ):
            writer.writerow(
                [
                    ids[
                        i
                    ],
                    float(
                        labels[
                            i
                        ]
                    ),
                    float(
                        base_predictions[
                            i
                        ]
                    ),
                    float(
                        residual_predictions[
                            1
                        ][
                            i
                        ]
                    ),
                    float(
                        residual_predictions[
                            42
                        ][
                            i
                        ]
                    ),
                    float(
                        residual_predictions[
                            2026
                        ][
                            i
                        ]
                    )
                ]
            )

    print(
        "CH-SIMS FROZEN SELECTIVE-VISION "
        "TEST RESULT"
    )

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print()
    print(
        "OUTPUT:",
        output_json
    )

    print(
        "PREDICTIONS:",
        csv_path
    )

    print()
    print(
        "ARCHITECTURE IS NOW LOCKED."
    )

    print(
        "DO NOT TUNE USING THIS TEST RESULT."
    )


if __name__ == "__main__":
    main()
