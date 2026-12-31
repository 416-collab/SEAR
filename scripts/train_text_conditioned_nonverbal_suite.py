import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cser_text_conditioned_nonverbal import (
    CSERTextConditionedNonverbal
)

from scripts.train_cser_core import (
    CSEREvidenceDataset,
    make_collate,
    move_batch,
    metrics
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def apply_mode(
    batch,
    mode
):
    text_mask = batch[
        "text_mask"
    ].clone()

    audio_mask = batch[
        "audio_mask"
    ].clone()

    vision_mask = batch[
        "vision_mask"
    ].clone()

    condition_text = True

    if mode == "vision_reference":
        text_mask[:] = False
        audio_mask[:] = False
        condition_text = False

    elif mode == "text_conditioned_vision":
        audio_mask[:] = False
        condition_text = True

    elif mode == "text_conditioned_av":
        condition_text = True

    elif mode == "text_conditioner_only":
        audio_mask[:] = False
        vision_mask[:] = False
        condition_text = True

    elif mode == "no_evidence":
        text_mask[:] = False
        audio_mask[:] = False
        vision_mask[:] = False
        condition_text = False

    else:
        raise ValueError(
            mode
        )

    return (
        text_mask,
        audio_mask,
        vision_mask,
        condition_text
    )


def forward_mode(
    model,
    batch,
    mode
):
    (
        text_mask,
        audio_mask,
        vision_mask,
        condition_text
    ) = apply_mode(
        batch,
        mode
    )

    return model(
        base_prediction=batch[
            "base_prediction"
        ],
        target_embedding=batch[
            "target_embedding"
        ],
        text_embeddings=batch[
            "text_embeddings"
        ],
        text_qvr=batch[
            "text_qvr"
        ],
        text_type_ids=batch[
            "text_type_ids"
        ],
        text_mask=text_mask,
        audio_embeddings=batch[
            "audio_embeddings"
        ],
        audio_positions=batch[
            "audio_positions"
        ],
        audio_mask=audio_mask,
        vision_embeddings=batch[
            "vision_embeddings"
        ],
        vision_positions=batch[
            "vision_positions"
        ],
        vision_mask=vision_mask,
        condition_text=condition_text
    )


def evaluate(
    model,
    loader,
    device,
    mode
):
    model.eval()

    predictions = []
    labels = []
    bases = []
    corrections = []

    modality_weights = []
    condition_gates = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(
                batch,
                device
            )

            output = forward_mode(
                model,
                batch,
                mode
            )

            predictions.extend(
                output[
                    "prediction"
                ].cpu().tolist()
            )

            labels.extend(
                batch[
                    "label"
                ].cpu().tolist()
            )

            bases.extend(
                batch[
                    "base_prediction"
                ].cpu().tolist()
            )

            corrections.extend(
                output[
                    "correction"
                ].abs().cpu().tolist()
            )

            modality_weights.append(
                output[
                    "modality_weights"
                ].cpu()
            )

            condition_gates.extend(
                output[
                    "text"
                ][
                    "gate"
                ].cpu().tolist()
            )

    result = metrics(
        predictions,
        labels
    )

    base_result = metrics(
        bases,
        labels
    )

    weights = torch.cat(
        modality_weights,
        dim=0
    ).numpy()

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
        "mean_abs_correction"
    ] = float(
        np.mean(
            corrections
        )
    )

    result[
        "mean_null_weight"
    ] = float(
        weights[
            :,
            0
        ].mean()
    )

    result[
        "mean_audio_weight"
    ] = float(
        weights[
            :,
            1
        ].mean()
    )

    result[
        "mean_vision_weight"
    ] = float(
        weights[
            :,
            2
        ].mean()
    )

    result[
        "mean_text_condition_gate"
    ] = float(
        np.mean(
            condition_gates
        )
    )

    return result


def train_epoch(
    model,
    loader,
    device,
    optimizer,
    mode
):
    model.train()

    criterion = nn.SmoothL1Loss()

    total_loss = 0.0
    total_count = 0

    for batch in loader:
        batch = move_batch(
            batch,
            device
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = forward_mode(
            model,
            batch,
            mode
        )

        loss = criterion(
            output[
                "prediction"
            ],
            batch[
                "label"
            ]
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        count = batch[
            "label"
        ].shape[
            0
        ]

        total_loss += (
            loss.detach().item()
            * count
        )

        total_count += count

    return (
        total_loss
        / total_count
    )


def make_model(
    dataset,
    device
):
    return CSERTextConditionedNonverbal(
        text_dim=dataset.text_dim,
        audio_dim=dataset.audio_dim,
        vision_dim=dataset.vision_dim,
        hidden_dim=128,
        dropout=0.2
    ).to(
        device
    )


def make_train_loader(
    dataset,
    collate,
    batch_size,
    seed
):
    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        generator=generator
    )


def hard_tests(
    model,
    loader,
    device
):
    model.eval()

    batch = next(
        iter(
            loader
        )
    )

    batch = move_batch(
        batch,
        device
    )

    with torch.no_grad():
        null_output = forward_mode(
            model,
            batch,
            "no_evidence"
        )

        conditioner_output = forward_mode(
            model,
            batch,
            "text_conditioner_only"
        )

        null_difference = float(
            (
                null_output[
                    "prediction"
                ]
                - batch[
                    "base_prediction"
                ]
            )
            .abs()
            .max()
            .cpu()
        )

        conditioner_difference = float(
            (
                conditioner_output[
                    "prediction"
                ]
                - batch[
                    "base_prediction"
                ]
            )
            .abs()
            .max()
            .cpu()
        )

        changed = dict(
            batch
        )

        changed[
            "target_embedding"
        ] = torch.randn_like(
            batch[
                "target_embedding"
            ]
        )

        changed_output = forward_mode(
            model,
            changed,
            "no_evidence"
        )

        shortcut_difference = float(
            (
                changed_output[
                    "prediction"
                ]
                - batch[
                    "base_prediction"
                ]
            )
            .abs()
            .max()
            .cpu()
        )

    passed = (
        null_difference <= 1e-7
        and conditioner_difference <= 1e-7
        and shortcut_difference <= 1e-7
    )

    print(
        "HARD INVARIANCE TESTS"
    )

    print(
        "no_evidence_diff=",
        f"{null_difference:.12f}"
    )

    print(
        "text_conditioner_only_diff=",
        f"{conditioner_difference:.12f}"
    )

    print(
        "target_shortcut_diff=",
        f"{shortcut_difference:.12f}"
    )

    print(
        "PASSED=",
        passed
    )

    if not passed:
        raise RuntimeError(
            "Invariance test failed"
        )


def train_mode(
    mode,
    train_dataset,
    valid_loader,
    collate,
    device,
    args
):
    seed_everything(
        args.seed
    )

    train_loader = make_train_loader(
        train_dataset,
        collate,
        args.batch_size,
        args.seed
    )

    model = make_model(
        train_dataset,
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    output_dir = Path(
        f"outputs/cser_text_conditioned/mosi/{mode}/seed_{args.seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_mae = math.inf
    best_epoch = 0
    patience_count = 0

    print()
    print(
        "=" * 72
    )

    print(
        "MODE:",
        mode
    )

    print(
        "=" * 72
    )

    for epoch in range(
        1,
        args.epochs + 1
    ):
        train_loss = train_epoch(
            model,
            train_loader,
            device,
            optimizer,
            mode
        )

        validation = evaluate(
            model,
            valid_loader,
            device,
            mode
        )

        print(
            f"{mode} "
            f"epoch={epoch:02d} "
            f"train={train_loss:.6f} "
            f"val={validation['mae']:.6f} "
            f"base={validation['base_mae']:.6f} "
            f"corr={validation['corr']:.6f} "
            f"acc2={validation['acc2_nonzero']:.6f} "
            f"null={validation['mean_null_weight']:.3f} "
            f"a={validation['mean_audio_weight']:.3f} "
            f"v={validation['mean_vision_weight']:.3f} "
            f"tc={validation['mean_text_condition_gate']:.3f} "
            f"delta={validation['mean_abs_correction']:.4f}"
        )

        if (
            validation[
                "mae"
            ]
            < best_mae
            - 1e-6
        ):
            best_mae = validation[
                "mae"
            ]

            best_epoch = epoch

            patience_count = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "mode": mode,
                    "epoch": epoch,
                    "validation": validation
                },
                output_dir
                / "checkpoint.pt"
            )
        else:
            patience_count += 1

        if (
            patience_count
            >= args.patience
        ):
            break

    checkpoint = torch.load(
        output_dir
        / "checkpoint.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    validation = evaluate(
        model,
        valid_loader,
        device,
        mode
    )

    return {
        "mode": mode,
        "best_epoch": best_epoch,
        "validation": validation,
        "checkpoint": str(
            output_dir
            / "checkpoint.pt"
        )
    }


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
        default=32
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=40
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=8
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4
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

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    train_dataset = CSEREvidenceDataset(
        "train"
    )

    valid_dataset = CSEREvidenceDataset(
        "valid"
    )

    collate = make_collate(
        train_dataset.text_dim,
        train_dataset.audio_dim,
        train_dataset.vision_dim
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    test_model = make_model(
        train_dataset,
        device
    )

    hard_tests(
        test_model,
        valid_loader,
        device
    )

    modes = [
        "vision_reference",
        "text_conditioned_vision",
        "text_conditioned_av"
    ]

    summaries = {}

    for mode in modes:
        summaries[
            mode
        ] = train_mode(
            mode,
            train_dataset,
            valid_loader,
            collate,
            device,
            args
        )

    base_mae = summaries[
        "vision_reference"
    ][
        "validation"
    ][
        "base_mae"
    ]

    vision_mae = summaries[
        "vision_reference"
    ][
        "validation"
    ][
        "mae"
    ]

    conditioned_vision_mae = summaries[
        "text_conditioned_vision"
    ][
        "validation"
    ][
        "mae"
    ]

    conditioned_av_mae = summaries[
        "text_conditioned_av"
    ][
        "validation"
    ][
        "mae"
    ]

    semantic_conditioning_gain = (
        vision_mae
        - conditioned_vision_mae
    )

    audio_after_semantic_gain = (
        conditioned_vision_mae
        - conditioned_av_mae
    )

    best_mode = min(
        modes,
        key=lambda mode: summaries[
            mode
        ][
            "validation"
        ][
            "mae"
        ]
    )

    best_mae = summaries[
        best_mode
    ][
        "validation"
    ][
        "mae"
    ]

    result = {
        "seed": args.seed,
        "test_evaluated": False,
        "base_validation_mae": base_mae,
        "vision_reference_mae": vision_mae,
        "text_conditioned_vision_mae": conditioned_vision_mae,
        "text_conditioned_av_mae": conditioned_av_mae,
        "semantic_conditioning_gain_over_vision": semantic_conditioning_gain,
        "audio_gain_after_semantic_conditioning": audio_after_semantic_gain,
        "best_mode": best_mode,
        "best_validation_mae": best_mae,
        "best_gain_over_b0": base_mae - best_mae,
        "modes": summaries
    }

    output_path = Path(
        f"outputs/cser_text_conditioned/mosi/suite_seed_{args.seed}.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w"
    ) as f:
        json.dump(
            result,
            f,
            indent=2
        )

    print()
    print(
        "=" * 72
    )

    print(
        "TEXT-CONDITIONED NONVERBAL DECISION"
    )

    print(
        "=" * 72
    )

    print(
        "B0 VAL:",
        f"{base_mae:.6f}"
    )

    print(
        "VISION REFERENCE:",
        f"{vision_mae:.6f}",
        "GAIN VS B0=",
        f"{base_mae - vision_mae:+.6f}"
    )

    print(
        "TEXT -> VISION:",
        f"{conditioned_vision_mae:.6f}",
        "GAIN VS VISION=",
        f"{semantic_conditioning_gain:+.6f}",
        "GAIN VS B0=",
        f"{base_mae - conditioned_vision_mae:+.6f}"
    )

    print(
        "TEXT -> AUDIO+VISION:",
        f"{conditioned_av_mae:.6f}",
        "AUDIO ADDITIONAL GAIN=",
        f"{audio_after_semantic_gain:+.6f}",
        "GAIN VS B0=",
        f"{base_mae - conditioned_av_mae:+.6f}"
    )

    print(
        "BEST MODE:",
        best_mode
    )

    print(
        "BEST VAL:",
        f"{best_mae:.6f}"
    )

    print(
        "BEST GAIN VS B0:",
        f"{base_mae - best_mae:+.6f}"
    )

    print(
        "TEST EVALUATED:",
        False
    )

    print()
    print(
        "OUTPUT:",
        output_path
    )


if __name__ == "__main__":
    main()
