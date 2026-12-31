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

from data.loaders.mmsa_pickle import MMSAPickleDataset
from metrics.sentiment import sentiment_metrics
from models.bert_tav_regression import BertTAVRegression


DATASETS = {
    "mosi": {
        "path": "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl",
        "range": (-3.0, 3.0)
    },
    "mosei": {
        "path": "/home/insuper/CSER_DATA/processed/MOSEI/unaligned_50.pkl",
        "range": (-3.0, 3.0)
    }
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict(model, loader, device, clip_range):
    model.eval()

    ids = []
    labels = []
    preds = []

    lo, hi = clip_range

    with torch.no_grad():
        for batch in loader:
            text_bert = batch["text_bert"].to(
                device,
                non_blocking=True
            )

            audio = batch["audio"].to(
                device,
                non_blocking=True
            )

            vision = batch["vision"].to(
                device,
                non_blocking=True
            )

            audio_lengths = batch["audio_length"].to(
                device,
                non_blocking=True
            )

            vision_lengths = batch["vision_length"].to(
                device,
                non_blocking=True
            )

            y = batch["label"].to(
                device,
                non_blocking=True
            )

            pred = model(
                text_bert,
                audio,
                vision,
                audio_lengths,
                vision_lengths
            )

            pred = pred.clamp(lo, hi)

            ids.extend(batch["id"])
            labels.extend(
                y.cpu().numpy().tolist()
            )
            preds.extend(
                pred.cpu().numpy().tolist()
            )

    return (
        ids,
        np.asarray(labels),
        np.asarray(preds)
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=DATASETS.keys(),
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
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
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5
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
        default=0.3
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4
    )

    args = parser.parse_args()

    seed_everything(args.seed)

    cfg = DATASETS[args.dataset]

    device = torch.device(
        f"cuda:{args.gpu}"
        if torch.cuda.is_available()
        else "cpu"
    )

    train_ds = MMSAPickleDataset(
        cfg["path"],
        "train"
    )

    valid_ds = MMSAPickleDataset(
        cfg["path"],
        "valid"
    )

    test_ds = MMSAPickleDataset(
        cfg["path"],
        "test"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    model = BertTAVRegression(
        bert_path="/home/insuper/CSER_DATA/pretrained/bert-base-uncased",
        audio_dim=train_ds.audio.shape[-1],
        vision_dim=train_ds.vision.shape[-1],
        dropout=args.dropout
    ).to(device)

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

    criterion = nn.SmoothL1Loss()

    out_dir = (
        ROOT
        / "outputs"
        / "baseline_bert"
        / args.dataset
        / f"seed_{args.seed}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_val_mae = float("inf")
    best_epoch = -1
    patience_counter = 0

    for epoch in range(
        1,
        args.epochs + 1
    ):
        model.train()

        total_loss = 0.0
        total_count = 0

        for batch in train_loader:
            text_bert = batch["text_bert"].to(
                device,
                non_blocking=True
            )

            audio = batch["audio"].to(
                device,
                non_blocking=True
            )

            vision = batch["vision"].to(
                device,
                non_blocking=True
            )

            audio_lengths = batch["audio_length"].to(
                device,
                non_blocking=True
            )

            vision_lengths = batch["vision_length"].to(
                device,
                non_blocking=True
            )

            y = batch["label"].to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            pred = model(
                text_bert,
                audio,
                vision,
                audio_lengths,
                vision_lengths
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

            total_loss += (
                loss.item()
                * y.size(0)
            )

            total_count += y.size(0)

        train_loss = (
            total_loss
            / total_count
        )

        _, val_y, val_pred = predict(
            model,
            valid_loader,
            device,
            cfg["range"]
        )

        val_metrics = sentiment_metrics(
            val_y,
            val_pred
        )

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.6f} "
            f"val_mae={val_metrics['mae']:.6f} "
            f"val_corr={val_metrics['corr']:.6f} "
            f"val_acc2={val_metrics['acc2_nonzero']:.6f}"
        )

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "best_epoch": best_epoch,
                    "best_val_mae": best_val_mae
                },
                out_dir / "checkpoint.pt"
            )
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            break

    checkpoint = torch.load(
        out_dir / "checkpoint.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    valid_ids, valid_y, valid_pred = predict(
        model,
        valid_loader,
        device,
        cfg["range"]
    )

    test_ids, test_y, test_pred = predict(
        model,
        test_loader,
        device,
        cfg["range"]
    )

    valid_metrics = sentiment_metrics(
        valid_y,
        valid_pred
    )

    test_metrics = sentiment_metrics(
        test_y,
        test_pred
    )

    result = {
        "dataset": args.dataset,
        "seed": args.seed,
        "best_epoch": checkpoint["best_epoch"],
        "best_val_mae": checkpoint["best_val_mae"],
        "validation": valid_metrics,
        "test": test_metrics,
        "training": vars(args)
    }

    with (
        out_dir / "metrics.json"
    ).open("w") as f:
        json.dump(
            result,
            f,
            indent=2
        )

    with (
        out_dir / "predictions.csv"
    ).open("w") as f:
        f.write(
            "id,label,prediction\n"
        )

        for sid, y, p in zip(
            test_ids,
            test_y,
            test_pred
        ):
            f.write(
                f"{sid},{y:.8f},{p:.8f}\n"
            )

    print()
    print(
        "BEST EPOCH:",
        checkpoint["best_epoch"]
    )

    print(
        "VALIDATION:",
        json.dumps(
            valid_metrics,
            indent=2
        )
    )

    print(
        "TEST:",
        json.dumps(
            test_metrics,
            indent=2
        )
    )

    print(
        "DELTA SCALE:",
        float(
            model.delta_scale.detach().cpu()
        )
    )

    print(
        "OUTPUT:",
        out_dir
    )


if __name__ == "__main__":
    main()
