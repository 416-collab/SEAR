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

from models.cser_null_invariant import (
    CSERNullInvariant
)

from scripts.train_cser_core import (
    CSEREvidenceDataset,
    make_collate,
    move_batch,
    metrics
)


def seed_everything(seed):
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


def parameter_count(model):
    return sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )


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

    if mode == "text_only":
        audio_mask[:] = False
        vision_mask[:] = False

    elif mode == "av_only":
        text_mask[:] = False

    elif mode == "audio_only":
        text_mask[:] = False
        vision_mask[:] = False

    elif mode == "vision_only":
        text_mask[:] = False
        audio_mask[:] = False

    elif mode == "no_evidence":
        text_mask[:] = False
        audio_mask[:] = False
        vision_mask[:] = False

    elif mode != "full":
        raise ValueError(
            f"Unknown mode: {mode}"
        )

    return (
        text_mask,
        audio_mask,
        vision_mask
    )


def forward_mode(
    model,
    batch,
    mode
):
    (
        text_mask,
        audio_mask,
        vision_mask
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
        vision_mask=vision_mask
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
    text_deltas = []
    audio_deltas = []
    vision_deltas = []

    audio_reliability = []
    vision_reliability = []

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

            text_deltas.extend(
                output[
                    "text"
                ][
                    "delta"
                ].abs().cpu().tolist()
            )

            audio_deltas.extend(
                output[
                    "audio"
                ][
                    "delta"
                ].abs().cpu().tolist()
            )

            vision_deltas.extend(
                output[
                    "vision"
                ][
                    "delta"
                ].abs().cpu().tolist()
            )

            audio_reliability.extend(
                output[
                    "audio"
                ][
                    "mean_reliability"
                ].cpu().tolist()
            )

            vision_reliability.extend(
                output[
                    "vision"
                ][
                    "mean_reliability"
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
        "mean_abs_text_delta"
    ] = float(
        np.mean(
            text_deltas
        )
    )

    result[
        "mean_abs_audio_delta"
    ] = float(
        np.mean(
            audio_deltas
        )
    )

    result[
        "mean_abs_vision_delta"
    ] = float(
        np.mean(
            vision_deltas
        )
    )

    result[
        "mean_audio_reliability"
    ] = float(
        np.mean(
            audio_reliability
        )
    )

    result[
        "mean_vision_reliability"
    ] = float(
        np.mean(
            vision_reliability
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

    criterion = nn.SmoothL1Loss(
        reduction="mean"
    )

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


def make_loaders(
    train_dataset,
    valid_dataset,
    test_dataset,
    collate,
    batch_size,
    seed
):
    generator = torch.Generator()

    generator.manual_seed(
        seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        generator=generator
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    return (
        train_loader,
        valid_loader,
        test_loader
    )


def build_model(
    dataset,
    device
):
    return CSERNullInvariant(
        text_dim=dataset.text_dim,
        audio_dim=dataset.audio_dim,
        vision_dim=dataset.vision_dim,
        hidden_dim=128,
        dropout=0.2
    ).to(
        device
    )


def hard_null_test(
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
        output = forward_mode(
            model,
            batch,
            "no_evidence"
        )

        max_prediction_diff = float(
            (
                output[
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

        max_correction = float(
            output[
                "correction"
            ]
            .abs()
            .max()
            .cpu()
        )

        modified_batch = dict(
            batch
        )

        modified_batch[
            "target_embedding"
        ] = torch.randn_like(
            batch[
                "target_embedding"
            ]
        )

        modified_output = forward_mode(
            model,
            modified_batch,
            "no_evidence"
        )

        max_target_shortcut_diff = float(
            (
                modified_output[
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
        max_prediction_diff
        <= 1e-7
        and max_correction
        <= 1e-7
        and max_target_shortcut_diff
        <= 1e-7
    )

    print(
        "NULL-INVARIANCE TEST"
    )

    print(
        "max_prediction_diff=",
        f"{max_prediction_diff:.12f}"
    )

    print(
        "max_correction=",
        f"{max_correction:.12f}"
    )

    print(
        "max_target_shortcut_diff=",
        f"{max_target_shortcut_diff:.12f}"
    )

    print(
        "NULL_TEST_PASSED=",
        passed
    )

    if not passed:
        raise RuntimeError(
            "Null-invariance test failed"
        )


def train_mode(
    mode,
    args,
    train_dataset,
    valid_dataset,
    test_dataset,
    collate,
    device
):
    seed_everything(
        args.seed
    )

    (
        train_loader,
        valid_loader,
        test_loader
    ) = make_loaders(
        train_dataset,
        valid_dataset,
        test_dataset,
        collate,
        args.batch_size,
        args.seed
    )

    model = build_model(
        train_dataset,
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    output_dir = Path(
        f"outputs/cser_null/mosi/{mode}/seed_{args.seed}"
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
        "TRAINING MODE:",
        mode
    )

    print(
        "TRAINABLE PARAMETERS:",
        parameter_count(
            model
        )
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
            f"train_loss={train_loss:.6f} "
            f"val_mae={validation['mae']:.6f} "
            f"base={validation['base_mae']:.6f} "
            f"corr={validation['corr']:.6f} "
            f"acc2={validation['acc2_nonzero']:.6f} "
            f"correction={validation['mean_abs_correction']:.5f} "
            f"scale={float(model.correction_scale.detach()):.5f}"
        )

        if (
            validation[
                "mae"
            ]
            < best_mae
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
                    "validation": validation,
                    "config": vars(
                        args
                    )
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

    if mode == "full":
        diagnostic_modes = [
            "full",
            "text_only",
            "av_only",
            "audio_only",
            "vision_only",
            "no_evidence"
        ]

    elif mode == "text_only":
        diagnostic_modes = [
            "text_only",
            "no_evidence"
        ]

    else:
        diagnostic_modes = [
            "av_only",
            "audio_only",
            "vision_only",
            "no_evidence"
        ]

    diagnostic = {}

    for diagnostic_mode in diagnostic_modes:
        diagnostic[
            diagnostic_mode
        ] = evaluate(
            model,
            valid_loader,
            device,
            diagnostic_mode
        )

    summary = {
        "mode": mode,
        "best_epoch": best_epoch,
        "validation": validation,
        "validation_same_checkpoint_diagnostic": (
            diagnostic
        ),
        "checkpoint": str(
            output_dir
            / "checkpoint.pt"
        )
    }

    with (
        output_dir
        / "summary.json"
    ).open(
        "w"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2
        )

    return (
        summary,
        model,
        test_loader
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

    test_dataset = CSEREvidenceDataset(
        "test"
    )

    collate = make_collate(
        train_dataset.text_dim,
        train_dataset.audio_dim,
        train_dataset.vision_dim
    )

    print(
        "DIMS:",
        "text=",
        train_dataset.text_dim,
        "audio=",
        train_dataset.audio_dim,
        "vision=",
        train_dataset.vision_dim
    )

    (
        null_train_loader,
        null_valid_loader,
        null_test_loader
    ) = make_loaders(
        train_dataset,
        valid_dataset,
        test_dataset,
        collate,
        args.batch_size,
        args.seed
    )

    null_model = build_model(
        train_dataset,
        device
    )

    hard_null_test(
        null_model,
        null_valid_loader,
        device
    )

    modes = [
        "text_only",
        "av_only",
        "full"
    ]

    summaries = {}

    for mode in modes:
        summary, _, _ = train_mode(
            mode,
            args,
            train_dataset,
            valid_dataset,
            test_dataset,
            collate,
            device
        )

        summaries[
            mode
        ] = summary

    base_validation_mae = summaries[
        "full"
    ][
        "validation"
    ][
        "base_mae"
    ]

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

    best_validation_mae = summaries[
        best_mode
    ][
        "validation"
    ][
        "mae"
    ]

    improvement = (
        base_validation_mae
        - best_validation_mae
    )

    full_improvement = (
        base_validation_mae
        - summaries[
            "full"
        ][
            "validation"
        ][
            "mae"
        ]
    )

    status = (
        "VALIDATION_IMPROVEMENT"
        if improvement > 0
        else "NO_VALIDATION_IMPROVEMENT"
    )

    selected_checkpoint = torch.load(
        summaries[
            best_mode
        ][
            "checkpoint"
        ],
        map_location=device,
        weights_only=False
    )

    selected_model = build_model(
        train_dataset,
        device
    )

    selected_model.load_state_dict(
        selected_checkpoint[
            "model"
        ]
    )

    (
        selected_train_loader,
        selected_valid_loader,
        selected_test_loader
    ) = make_loaders(
        train_dataset,
        valid_dataset,
        test_dataset,
        collate,
        args.batch_size,
        args.seed
    )

    selected_null_validation = evaluate(
        selected_model,
        selected_valid_loader,
        device,
        "no_evidence"
    )

    null_base_gap = abs(
        selected_null_validation[
            "mae"
        ]
        - selected_null_validation[
            "base_mae"
        ]
    )

    selected_test = None

    if improvement > 0:
        selected_test = evaluate(
            selected_model,
            selected_test_loader,
            device,
            best_mode
        )

    final_summary = {
        "status": status,
        "seed": args.seed,
        "b0_validation_mae": (
            base_validation_mae
        ),
        "best_mode": best_mode,
        "best_validation_mae": (
            best_validation_mae
        ),
        "validation_improvement_over_b0": (
            improvement
        ),
        "full_validation_mae": summaries[
            "full"
        ][
            "validation"
        ][
            "mae"
        ],
        "full_validation_improvement_over_b0": (
            full_improvement
        ),
        "null_invariance_validation_mae_gap": (
            null_base_gap
        ),
        "selected_test_only_if_validation_improved": (
            selected_test
        ),
        "modes": summaries
    }

    output_path = Path(
        f"outputs/cser_null/mosi/null_suite_seed_{args.seed}.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w"
    ) as f:
        json.dump(
            final_summary,
            f,
            indent=2
        )

    print()
    print(
        "=" * 72
    )

    print(
        "FINAL NULL-INVARIANT DECISION"
    )

    print(
        "=" * 72
    )

    print(
        "B0 VAL MAE:",
        f"{base_validation_mae:.6f}"
    )

    for mode in modes:
        print(
            mode,
            "VAL MAE=",
            f"{summaries[mode]['validation']['mae']:.6f}",
            "DIFF VS B0=",
            f"{base_validation_mae - summaries[mode]['validation']['mae']:+.6f}"
        )

    print(
        "BEST MODE:",
        best_mode
    )

    print(
        "BEST VAL MAE:",
        f"{best_validation_mae:.6f}"
    )

    print(
        "BEST IMPROVEMENT:",
        f"{improvement:+.6f}"
    )

    print(
        "FULL IMPROVEMENT:",
        f"{full_improvement:+.6f}"
    )

    print(
        "NULL MAE GAP:",
        f"{null_base_gap:.12f}"
    )

    print(
        "STATUS:",
        status
    )

    if selected_test is None:
        print(
            "TEST NOT EVALUATED BECAUSE VALIDATION DID NOT BEAT B0"
        )
    else:
        print(
            "SELECTED TEST MAE:",
            f"{selected_test['mae']:.6f}"
        )

        print(
            "SELECTED TEST BASE:",
            f"{selected_test['base_mae']:.6f}"
        )

        print(
            "SELECTED TEST CORR:",
            f"{selected_test['corr']:.6f}"
        )

        print(
            "SELECTED TEST ACC2:",
            f"{selected_test['acc2_nonzero']:.6f}"
        )

    print()
    print(
        "FULL CHECKPOINT VALIDATION ABLATION"
    )

    full_diagnostic = summaries[
        "full"
    ][
        "validation_same_checkpoint_diagnostic"
    ]

    for mode, result in (
        full_diagnostic.items()
    ):
        print(
            f"{mode:12s}",
            f"MAE={result['mae']:.6f}",
            f"Corr={result['corr']:.6f}",
            f"Acc2={result['acc2_nonzero']:.6f}",
            f"Correction={result['mean_abs_correction']:.6f}"
        )

    print()
    print(
        "OUTPUT:",
        output_path
    )


if __name__ == "__main__":
    main()
