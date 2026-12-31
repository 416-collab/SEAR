import argparse
import importlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics.sentiment import sentiment_metrics
import scripts.train_cser_core as core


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


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure(dataset, seed):
    d = ROOT / "data/evidence" / dataset / f"seed_{seed}"

    core.DATA_PATH = DATASETS[dataset]["path"]
    core.TEXT_CACHE = str(d / "robust.pt")
    core.AV_CACHE = str(d / "av.pt")


def full_eval(model, loader, suite, device, limits):
    pred = []
    base = []
    labels = []
    weights = []
    corrections = []

    model.eval()

    with torch.no_grad():
        for batch in loader:
            batch = suite.move_batch(batch, device)

            out = suite.forward_mode(
                model,
                batch,
                "vision_reference"
            )

            pred.extend(
                out["prediction"].cpu().tolist()
            )

            base.extend(
                batch["base_prediction"].cpu().tolist()
            )

            labels.extend(
                batch["label"].cpu().tolist()
            )

            weights.extend(
                out["modality_weights"][:, 2].cpu().tolist()
            )

            corrections.extend(
                out["correction"].abs().cpu().tolist()
            )

    pred = np.asarray(pred, dtype=float)
    base = np.asarray(base, dtype=float)
    labels = np.asarray(labels, dtype=float)

    lo, hi = limits

    return {
        "vision": sentiment_metrics(
            labels,
            np.clip(pred, lo, hi)
        ),
        "base": sentiment_metrics(
            labels,
            np.clip(base, lo, hi)
        ),
        "selection_mae": float(
            np.mean(
                np.abs(pred - labels)
            )
        ),
        "mean_vision_weight": float(
            np.mean(weights)
        ),
        "mean_abs_correction": float(
            np.mean(corrections)
        )
    }


def verify_base(dataset, seed, valid, test):
    p = (
        ROOT
        / "outputs/baseline_bert"
        / dataset
        / f"seed_{seed}"
        / "metrics.json"
    )

    expected = json.loads(
        p.read_text()
    )

    dv = abs(
        valid["base"]["mae"]
        - expected["validation"]["mae"]
    )

    dt = abs(
        test["base"]["mae"]
        - expected["test"]["mae"]
    )

    passed = (
        dv <= 1e-4
        and dt <= 1e-4
    )

    print("BASE CACHE INTEGRITY")
    print("validation_mae_diff=", f"{dv:.12f}")
    print("test_mae_diff=", f"{dt:.12f}")
    print("PASSED=", passed)

    if not passed:
        raise RuntimeError(
            "Cached B0 does not reproduce baseline"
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
        required=True
    )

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

    args = parser.parse_args()

    seed_all(args.seed)
    configure(args.dataset, args.seed)

    suite = importlib.import_module(
        "scripts.train_text_conditioned_nonverbal_suite"
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    train_ds = suite.CSEREvidenceDataset(
        "train"
    )

    valid_ds = suite.CSEREvidenceDataset(
        "valid"
    )

    test_ds = suite.CSEREvidenceDataset(
        "test"
    )

    collate = suite.make_collate(
        train_ds.text_dim,
        train_ds.audio_dim,
        train_ds.vision_dim
    )

    train_loader = suite.make_train_loader(
        train_ds,
        collate,
        args.batch_size,
        args.seed
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    model = suite.make_model(
        train_ds,
        device
    )

    suite.hard_tests(
        model,
        valid_loader,
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    out_dir = (
        ROOT
        / "outputs/cser_frozen_vision"
        / args.dataset
        / f"seed_{args.seed}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best = math.inf
    best_epoch = 0
    wait = 0

    for epoch in range(
        1,
        args.epochs + 1
    ):
        train_loss = suite.train_epoch(
            model,
            train_loader,
            device,
            optimizer,
            "vision_reference"
        )

        val = suite.evaluate(
            model,
            valid_loader,
            device,
            "vision_reference"
        )

        print(
            f"epoch={epoch:02d} "
            f"train={train_loss:.6f} "
            f"val={val['mae']:.6f} "
            f"base={val['base_mae']:.6f} "
            f"gain={val['base_mae'] - val['mae']:+.6f} "
            f"vw={val['mean_vision_weight']:.4f} "
            f"delta={val['mean_abs_correction']:.5f}"
        )

        if val["mae"] < best - 1e-6:
            best = val["mae"]
            best_epoch = epoch
            wait = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "dataset": args.dataset,
                    "seed": args.seed,
                    "epoch": epoch,
                    "selection_val_mae": best
                },
                out_dir / "checkpoint.pt"
            )
        else:
            wait += 1

        if wait >= args.patience:
            break

    checkpoint = torch.load(
        out_dir / "checkpoint.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    valid = full_eval(
        model,
        valid_loader,
        suite,
        device,
        DATASETS[args.dataset]["range"]
    )

    test = full_eval(
        model,
        test_loader,
        suite,
        device,
        DATASETS[args.dataset]["range"]
    )

    verify_base(
        args.dataset,
        args.seed,
        valid,
        test
    )

    result = {
        "protocol": (
            "frozen_mosi_null_gated_selective_vision_transfer"
        ),
        "architecture_selected_on_this_dataset": False,
        "dataset": args.dataset,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "validation": valid,
        "test": test,
        "validation_gain_mae": (
            valid["base"]["mae"]
            - valid["vision"]["mae"]
        ),
        "test_gain_mae": (
            test["base"]["mae"]
            - test["vision"]["mae"]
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
    print("FROZEN VISION TRANSFER RESULT")
    print(
        json.dumps(
            result,
            indent=2
        )
    )

    print(
        "OUTPUT:",
        out_dir
    )


if __name__ == "__main__":
    main()
