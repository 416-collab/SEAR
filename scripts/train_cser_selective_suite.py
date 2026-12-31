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

from models.cser_selective_fusion import (
    CSERSelectiveFusion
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


def apply_mode(batch, mode):
    text_mask = batch[
        "text_mask"
    ].clone()

    audio_mask = batch[
        "audio_mask"
    ].clone()

    vision_mask = batch[
        "vision_mask"
    ].clone()

    if mode == "vision_only":
        text_mask[:] = False
        audio_mask[:] = False

    elif mode == "text_vision":
        audio_mask[:] = False

    elif mode == "text_only":
        audio_mask[:] = False
        vision_mask[:] = False

    elif mode == "audio_only":
        text_mask[:] = False
        vision_mask[:] = False

    elif mode == "no_evidence":
        text_mask[:] = False
        audio_mask[:] = False
        vision_mask[:] = False

    elif mode != "full":
        raise ValueError(
            mode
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
    modality_weights = []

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
        "mean_text_weight"
    ] = float(
        weights[
            :,
            1
        ].mean()
    )

    result[
        "mean_audio_weight"
    ] = float(
        weights[
            :,
            2
        ].mean()
    )

    result[
        "mean_vision_weight"
    ] = float(
        weights[
            :,
            3
        ].mean()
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

        n = batch[
            "label"
        ].shape[
            0
        ]

        total_loss += (
            loss.detach().item()
            * n
        )

        total_count += n

    return (
        total_loss
        / total_count
    )


def make_model(
    dataset,
    device
):
    return CSERSelectiveFusion(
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
    batch = next(
        iter(
            loader
        )
    )

    batch = move_batch(
        batch,
        device
    )

    model.eval()

    with torch.no_grad():
        output = forward_mode(
            model,
            batch,
            "no_evidence"
        )

        diff = float(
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

        correction = float(
            output[
                "correction"
            ]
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

        output_changed = forward_mode(
            model,
            changed,
            "no_evidence"
        )

        shortcut = float(
            (
                output_changed[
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
        diff <= 1e-7
        and correction <= 1e-7
        and shortcut <= 1e-7
    )

    print(
        "SELECTIVE NULL TEST"
    )

    print(
        "prediction_diff=",
        f"{diff:.12f}"
    )

    print(
        "correction=",
        f"{correction:.12f}"
    )

    print(
        "target_shortcut=",
        f"{shortcut:.12f}"
    )

    print(
        "PASSED=",
        passed
    )

    if not passed:
        raise RuntimeError(
            "Null test failed"
        )


def train_mode(
    mode,
    train_loader,
    valid_loader,
    dataset,
    device,
    args
):
    seed_everything(
        args.seed
    )

    model = make_model(
        dataset,
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    output_dir = Path(
        f"outputs/cser_selective/mosi/{mode}/seed_{args.seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_mae = math.inf
    best_epoch = 0
    patience = 0

    print()
    print(
        "=" * 70
    )

    print(
        "MODE:",
        mode
    )

    print(
        "=" * 70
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
            f"t={validation['mean_text_weight']:.3f} "
            f"a={validation['mean_audio_weight']:.3f} "
            f"v={validation['mean_vision_weight']:.3f} "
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
            patience = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "mode": mode,
                    "validation": validation
                },
                output_dir
                / "checkpoint.pt"
            )
        else:
            patience += 1

        if (
            patience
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

    test_dataset = CSEREvidenceDataset(
        "test"
    )

    collate = make_collate(
        train_dataset.text_dim,
        train_dataset.audio_dim,
        train_dataset.vision_dim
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
        collate_fn=collate,
        generator=generator
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    test_model = make_model(
        train_dataset,
        device
    )

    hard_null_test(
        test_model,
        valid_loader,
        device
    )

    modes = [
        "vision_only",
        "text_vision",
        "full"
    ]

    summaries = {}

    for mode in modes:
        summaries[
            mode
        ] = train_mode(
            mode,
            train_loader,
            valid_loader,
            train_dataset,
            device,
            args
        )

    base_mae = summaries[
        "vision_only"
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

    best_mae = summaries[
        best_mode
    ][
        "validation"
    ][
        "mae"
    ]

    gain = (
        base_mae
        - best_mae
    )

    promising = (
        gain
        >= 0.001
    )

    checkpoint = torch.load(
        summaries[
            best_mode
        ][
            "checkpoint"
        ],
        map_location=device,
        weights_only=False
    )

    selected_model = make_model(
        train_dataset,
        device
    )

    selected_model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    diagnostic_modes = [
        "full",
        "text_vision",
        "vision_only",
        "text_only",
        "audio_only",
        "no_evidence"
    ]

    diagnostic = {}

    for mode in diagnostic_modes:
        diagnostic[
            mode
        ] = evaluate(
            selected_model,
            valid_loader,
            device,
            mode
        )

    selected_test = None

    if promising:
        selected_test = evaluate(
            selected_model,
            test_loader,
            device,
            best_mode
        )

    result = {
        "seed": args.seed,
        "base_validation_mae": base_mae,
        "best_mode": best_mode,
        "best_validation_mae": best_mae,
        "validation_gain": gain,
        "promising_gain_ge_0_001": promising,
        "modes": summaries,
        "selected_checkpoint_validation_ablation": diagnostic,
        "selected_test_only_if_promising": selected_test
    }

    output_path = Path(
        f"outputs/cser_selective/mosi/selective_suite_seed_{args.seed}.json"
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
        "=" * 70
    )

    print(
        "SELECTIVE FUSION DECISION"
    )

    print(
        "=" * 70
    )

    print(
        "B0 VAL:",
        f"{base_mae:.6f}"
    )

    for mode in modes:
        value = summaries[
            mode
        ][
            "validation"
        ][
            "mae"
        ]

        print(
            mode,
            "VAL=",
            f"{value:.6f}",
            "GAIN=",
            f"{base_mae - value:+.6f}"
        )

    print(
        "BEST MODE:",
        best_mode
    )

    print(
        "BEST GAIN:",
        f"{gain:+.6f}"
    )

    print(
        "PROMISING >= 0.001:",
        promising
    )

    print()
    print(
        "SELECTED CHECKPOINT ABLATION"
    )

    for mode, value in diagnostic.items():
        print(
            f"{mode:12s}",
            f"MAE={value['mae']:.6f}",
            f"Corr={value['corr']:.6f}",
            f"Acc2={value['acc2_nonzero']:.6f}",
            f"Null={value['mean_null_weight']:.3f}",
            f"T={value['mean_text_weight']:.3f}",
            f"A={value['mean_audio_weight']:.3f}",
            f"V={value['mean_vision_weight']:.3f}"
        )

    if selected_test is None:
        print()
        print(
            "TEST NOT EVALUATED"
        )
    else:
        print()
        print(
            "SELECTED TEST MAE:",
            f"{selected_test['mae']:.6f}"
        )

        print(
            "TEST BASE:",
            f"{selected_test['base_mae']:.6f}"
        )

        print(
            "TEST CORR:",
            f"{selected_test['corr']:.6f}"
        )

        print(
            "TEST ACC2:",
            f"{selected_test['acc2_nonzero']:.6f}"
        )

    print()
    print(
        "OUTPUT:",
        output_path
    )


if __name__ == "__main__":
    main()
