import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_context_set_dataset import MMSAContextSetDataset
from models.bert_tav_context_sequence import BertTAVContextSequenceRegression


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
CANDIDATE_PATH = "data/context/mosi_candidates_v3.json"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"
B0_CHECKPOINT = "outputs/baseline_bert/mosi/seed_42/checkpoint.pt"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(
    y,
    p
):
    y = np.asarray(
        y,
        dtype=float
    )

    p = np.asarray(
        p,
        dtype=float
    )

    mae = float(
        np.mean(
            np.abs(
                y - p
            )
        )
    )

    corr = float(
        np.corrcoef(
            y,
            p
        )[0, 1]
    )

    nonzero = y != 0

    yt = y[
        nonzero
    ] > 0

    pt = p[
        nonzero
    ] > 0

    acc2 = float(
        np.mean(
            yt == pt
        )
    )

    return {
        "mae": mae,
        "corr": corr,
        "acc2_nonzero": acc2
    }


def move(
    batch,
    key,
    device
):
    return batch[
        key
    ].to(
        device,
        non_blocking=True
    )


def predict(
    model,
    loader,
    device
):
    model.eval()

    y_all = []
    p_all = []
    base_all = []
    gate_all = []
    correction_all = []

    with torch.no_grad():
        for batch in loader:
            output = model(
                move(
                    batch,
                    "text_bert",
                    device
                ),
                move(
                    batch,
                    "audio",
                    device
                ),
                move(
                    batch,
                    "vision",
                    device
                ),
                move(
                    batch,
                    "audio_length",
                    device
                ),
                move(
                    batch,
                    "vision_length",
                    device
                ),
                move(
                    batch,
                    "context_text_bert",
                    device
                ),
                move(
                    batch,
                    "context_mask",
                    device
                ),
                move(
                    batch,
                    "context_similarity",
                    device
                ),
                move(
                    batch,
                    "context_distance",
                    device
                ),
                move(
                    batch,
                    "context_semantic_rank",
                    device
                ),
                move(
                    batch,
                    "context_recent_rank",
                    device
                ),
                move(
                    batch,
                    "context_source",
                    device
                ),
                return_details=True
            )

            y = batch[
                "label"
            ].numpy()

            p = output[
                "prediction"
            ].clamp(
                -3,
                3
            ).cpu().numpy()

            y_all.extend(
                y.tolist()
            )

            p_all.extend(
                p.tolist()
            )

            base_all.extend(
                output[
                    "base_prediction"
                ].cpu().numpy().tolist()
            )

            gate_all.extend(
                output[
                    "gate"
                ].cpu().numpy().tolist()
            )

            correction_all.extend(
                output[
                    "correction"
                ].cpu().numpy().tolist()
            )

    return (
        metrics(
            y_all,
            p_all
        ),
        metrics(
            y_all,
            base_all
        ),
        float(
            np.mean(
                gate_all
            )
        ),
        float(
            np.mean(
                np.abs(
                    correction_all
                )
            )
        )
    )


def freeze_base(
    model
):
    for p in model.parameters():
        p.requires_grad = False

    modules = [
        model.source_embedding,
        model.pair_projection,
        model.target_projection,
        model.context_encoder,
        model.context_gate,
        model.context_residual
    ]

    for module in modules:
        for p in module.parameters():
            p.requires_grad = True

    model.position_embedding.requires_grad = True
    model.context_scale.requires_grad = True


def set_frozen_eval(
    model
):
    model.bert.eval()
    model.text_proj.eval()
    model.audio_encoder.eval()
    model.vision_encoder.eval()
    model.text_head.eval()
    model.fusion.eval()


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
        default=30
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=6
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

    train_data = MMSAContextSetDataset(
        DATA_PATH,
        "train",
        CANDIDATE_PATH,
        k=5
    )

    valid_data = MMSAContextSetDataset(
        DATA_PATH,
        "valid",
        CANDIDATE_PATH,
        k=5
    )

    test_data = MMSAContextSetDataset(
        DATA_PATH,
        "test",
        CANDIDATE_PATH,
        k=5
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = BertTAVContextSequenceRegression(
        bert_path=BERT_PATH,
        audio_dim=train_data.base.audio.shape[
            -1
        ],
        vision_dim=train_data.base.vision.shape[
            -1
        ],
        dropout=0.3,
        k=5
    ).to(
        device
    )

    checkpoint = torch.load(
        B0_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    missing, unexpected = model.load_state_dict(
        checkpoint[
            "model"
        ],
        strict=False
    )

    print(
        "NEW CONTEXT PARAMETERS:",
        len(
            missing
        )
    )

    print(
        "UNEXPECTED:",
        unexpected
    )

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
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    criterion = nn.SmoothL1Loss()

    best_mae = float(
        "inf"
    )

    best_state = None
    best_epoch = 0

    out_dir = Path(
        "outputs/b2v3_context_sequence/mosi/k5/seed_42"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for epoch in range(
        1,
        args.epochs + 1
    ):
        model.train()
        set_frozen_eval(
            model
        )

        total_loss = 0.0
        n = 0

        for batch in train_loader:
            y = move(
                batch,
                "label",
                device
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            output = model(
                move(
                    batch,
                    "text_bert",
                    device
                ),
                move(
                    batch,
                    "audio",
                    device
                ),
                move(
                    batch,
                    "vision",
                    device
                ),
                move(
                    batch,
                    "audio_length",
                    device
                ),
                move(
                    batch,
                    "vision_length",
                    device
                ),
                move(
                    batch,
                    "context_text_bert",
                    device
                ),
                move(
                    batch,
                    "context_mask",
                    device
                ),
                move(
                    batch,
                    "context_similarity",
                    device
                ),
                move(
                    batch,
                    "context_distance",
                    device
                ),
                move(
                    batch,
                    "context_semantic_rank",
                    device
                ),
                move(
                    batch,
                    "context_recent_rank",
                    device
                ),
                move(
                    batch,
                    "context_source",
                    device
                ),
                return_details=True
            )

            prediction = output[
                "prediction"
            ]

            base_prediction = output[
                "base_prediction"
            ].detach()

            task_loss = criterion(
                prediction,
                y
            )

            pred_error = torch.abs(
                prediction - y
            )

            base_error = torch.abs(
                base_prediction - y
            )

            safe_loss = torch.relu(
                pred_error
                - base_error
            ).mean()

            correction_penalty = torch.mean(
                torch.abs(
                    output[
                        "correction"
                    ]
                )
            )

            loss = (
                task_loss
                + 0.30
                * safe_loss
                + 0.01
                * correction_penalty
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                trainable,
                1.0
            )

            optimizer.step()

            total_loss += (
                loss.item()
                * y.size(0)
            )

            n += y.size(
                0
            )

        val_metrics, val_base, mean_gate, mean_corr = predict(
            model,
            valid_loader,
            device
        )

        print(
            f"epoch={epoch:02d} "
            f"loss={total_loss/n:.6f} "
            f"val_mae={val_metrics['mae']:.6f} "
            f"base_mae={val_base['mae']:.6f} "
            f"val_corr={val_metrics['corr']:.6f} "
            f"acc2={val_metrics['acc2_nonzero']:.6f} "
            f"gate={mean_gate:.4f} "
            f"correction={mean_corr:.4f} "
            f"context_scale={float(model.context_scale.detach().cpu()):.5f}"
        )

        if (
            val_metrics[
                "mae"
            ]
            < best_mae
        ):
            best_mae = val_metrics[
                "mae"
            ]

            best_epoch = epoch

            best_state = {
                k: v.detach().cpu()
                for k, v
                in model.state_dict().items()
            }

            torch.save(
                {
                    "model": best_state,
                    "epoch": epoch,
                    "val": val_metrics
                },
                out_dir
                / "checkpoint.pt"
            )

        if (
            epoch
            - best_epoch
            >= args.patience
        ):
            break

    model.load_state_dict(
        best_state
    )

    validation, validation_base, vg, vc = predict(
        model,
        valid_loader,
        device
    )

    test, test_base, tg, tc = predict(
        model,
        test_loader,
        device
    )

    result = {
        "best_epoch": best_epoch,
        "validation": validation,
        "validation_base": validation_base,
        "test": test,
        "test_base": test_base,
        "validation_mean_gate": vg,
        "test_mean_gate": tg,
        "validation_mean_abs_correction": vc,
        "test_mean_abs_correction": tc,
        "context_scale": float(
            model.context_scale
            .detach()
            .cpu()
        )
    }

    with (
        out_dir
        / "metrics.json"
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
        json.dumps(
            result,
            indent=2
        )
    )


if __name__ == "__main__":
    main()
