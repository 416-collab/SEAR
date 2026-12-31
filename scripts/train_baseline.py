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
from models.tav_regression import TAVRegressionBaseline


DATASETS = {
    "mosi": {
        "path": "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl",
        "range": (-3.0, 3.0)
    },
    "mosei": {
        "path": "/home/insuper/CSER_DATA/processed/MOSEI/unaligned_50.pkl",
        "range": (-3.0, 3.0)
    },
    "chsims": {
        "path": "/home/insuper/CSER_DATA/processed/CHSIMS/unaligned_39.pkl",
        "range": (-1.0, 1.0)
    }
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict(model, loader, device, clip_range):
    model.eval()

    preds = []
    labels = []
    ids = []

    lo, hi = clip_range

    with torch.no_grad():
        for batch in loader:
            text = batch["text"].to(device)
            audio = batch["audio"].to(device)
            vision = batch["vision"].to(device)

            text_lengths = batch["text_length"].to(device)
            audio_lengths = batch["audio_length"].to(device)
            vision_lengths = batch["vision_length"].to(device)

            y = batch["label"].to(device)

            pred = model(
                text,
                audio,
                vision,
                text_lengths,
                audio_lengths,
                vision_lengths
            )

            pred = pred.clamp(lo, hi)

            preds.extend(pred.cpu().numpy().tolist())
            labels.extend(y.cpu().numpy().tolist())
            ids.extend(batch["id"])

    return ids, np.asarray(labels), np.asarray(preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS.keys(), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--fusion-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--mode", choices=["t","a","v","ta","tv","av","tav"], default="tav")
    args = parser.parse_args()

    seed_everything(args.seed)

    cfg = DATASETS[args.dataset]

    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    )

    train_ds = MMSAPickleDataset(cfg["path"], "train")
    valid_ds = MMSAPickleDataset(cfg["path"], "valid")
    test_ds = MMSAPickleDataset(cfg["path"], "test")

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

    model = TAVRegressionBaseline(
        text_dim=train_ds.text.shape[-1],
        audio_dim=train_ds.audio.shape[-1],
        vision_dim=train_ds.vision.shape[-1],
        hidden_dim=args.hidden_dim,
        fusion_dim=args.fusion_dim,
        dropout=args.dropout,
        mode=args.mode
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    criterion = nn.SmoothL1Loss()

    out_dir = (
        ROOT
        / "outputs"
        / "baseline"
        / args.dataset
        / args.mode
        / f"seed_{args.seed}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    best_val_mae = float("inf")
    best_epoch = -1
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        total_count = 0

        for batch in train_loader:
            text = batch["text"].to(device, non_blocking=True)
            audio = batch["audio"].to(device, non_blocking=True)
            vision = batch["vision"].to(device, non_blocking=True)

            text_lengths = batch["text_length"].to(device, non_blocking=True)
            audio_lengths = batch["audio_length"].to(device, non_blocking=True)
            vision_lengths = batch["vision_length"].to(device, non_blocking=True)

            y = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            pred = model(
                text,
                audio,
                vision,
                text_lengths,
                audio_lengths,
                vision_lengths
            )

            loss = criterion(pred, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            total_loss += loss.item() * y.size(0)
            total_count += y.size(0)

        train_loss = total_loss / total_count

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

    model.load_state_dict(checkpoint["model"])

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
        "model": {
            "text_dim": int(train_ds.text.shape[-1]),
            "audio_dim": int(train_ds.audio.shape[-1]),
            "vision_dim": int(train_ds.vision.shape[-1]),
            "hidden_dim": args.hidden_dim,
            "fusion_dim": args.fusion_dim,
            "dropout": args.dropout,
            "mode": args.mode
        },
        "training": {
            "batch_size": args.batch_size,
            "epochs_requested": args.epochs,
            "patience": args.patience,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay
        }
    }

    with (out_dir / "metrics.json").open("w") as f:
        json.dump(result, f, indent=2)

    with (out_dir / "predictions.csv").open("w") as f:
        f.write("id,label,prediction\n")
        for sid, y, p in zip(test_ids, test_y, test_pred):
            f.write(f"{sid},{y:.8f},{p:.8f}\n")

    print()
    print("BEST EPOCH:", checkpoint["best_epoch"])
    print("VALIDATION:", json.dumps(valid_metrics, indent=2))
    print("TEST:", json.dumps(test_metrics, indent=2))
    print("OUTPUT:", out_dir)


if __name__ == "__main__":
    main()
