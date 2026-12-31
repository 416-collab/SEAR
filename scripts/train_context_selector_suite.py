import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cser_context_selector import CSERContextSelector
from scripts.train_cser_core import CSEREvidenceDataset, make_collate, move_batch, metrics
from scripts.train_text_conditioned_nonverbal_suite import make_model

CONTEXT_CACHE = Path("data/context/mosi_context_embedding_cache.pt")
VISION_CHECKPOINT = Path(
    "outputs/cser_text_conditioned/mosi/vision_reference/seed_42/checkpoint.pt"
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ContextDataset(Dataset):
    def __init__(self, split):
        self.base = CSEREvidenceDataset(split)
        self.context = torch.load(
            CONTEXT_CACHE,
            map_location="cpu",
            weights_only=False
        )["splits"][split]

        if len(self.base) != len(self.context):
            raise RuntimeError("Base/context length mismatch")

        for i in range(len(self.base)):
            a = str(self.base[i]["id"])
            b = str(self.context[i]["id"])
            if a != b:
                raise RuntimeError(f"ID mismatch {split} {i}: {a} != {b}")

        self.text_dim = self.base.text_dim
        self.audio_dim = self.base.audio_dim
        self.vision_dim = self.base.vision_dim

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return {"base": self.base[index], "context": self.context[index]}


def make_context_collate(base_collate):
    def collate(batch):
        output = base_collate([item["base"] for item in batch])
        contexts = [item["context"] for item in batch]
        max_nodes = max([x["context_embeddings"].shape[0] for x in contexts] + [1])
        batch_size = len(contexts)

        embeddings = torch.zeros(batch_size, max_nodes, 256, dtype=torch.float32)
        features = torch.zeros(batch_size, max_nodes, 4, dtype=torch.float32)
        source_ids = torch.full((batch_size, max_nodes), -1, dtype=torch.long)
        mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)

        for i, item in enumerate(contexts):
            n = item["context_embeddings"].shape[0]
            if n == 0:
                continue
            embeddings[i, :n] = item["context_embeddings"]
            features[i, :n] = item["context_features"]
            source_ids[i, :n] = item["source_ids"]
            mask[i, :n] = True

        output["context_embeddings"] = embeddings
        output["context_features"] = features
        output["context_source_ids"] = source_ids
        output["context_mask"] = mask
        return output

    return collate


def context_mask_for(batch, mode):
    mask = batch["context_mask"].clone()
    source = batch["context_source_ids"]

    if mode == "all":
        return mask
    if mode == "semantic":
        return mask & (source == 0)
    if mode == "recent":
        return mask & (source == 1)
    if mode == "none":
        mask[:] = False
        return mask
    raise ValueError(mode)


def load_vision_core(dataset, device):
    core = make_model(dataset.base, device)
    checkpoint = torch.load(VISION_CHECKPOINT, map_location=device, weights_only=False)
    core.load_state_dict(checkpoint["model"])
    core.eval()
    for p in core.parameters():
        p.requires_grad = False
    return core


def make_context_model(dataset, device):
    return CSERContextSelector(
        vision_core=load_vision_core(dataset, device),
        hidden_dim=128,
        dropout=0.2
    ).to(device)


def forward_model(model, batch, mode):
    return model(
        base_prediction=batch["base_prediction"],
        target_embedding=batch["target_embedding"],
        vision_embeddings=batch["vision_embeddings"],
        vision_positions=batch["vision_positions"],
        vision_mask=batch["vision_mask"],
        context_embeddings=batch["context_embeddings"],
        context_features=batch["context_features"],
        context_mask=context_mask_for(batch, mode)
    )


def evaluate(model, loader, device, mode):
    model.eval()
    preds, refs, bases, labels = [], [], [], []
    cw, rw, adj = [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            output = forward_model(model, batch, mode)
            preds.extend(output["prediction"].cpu().tolist())
            refs.extend(output["reference_prediction"].cpu().tolist())
            bases.extend(batch["base_prediction"].cpu().tolist())
            labels.extend(batch["label"].cpu().tolist())
            cw.extend(output["conditioned_vision_weight"].cpu().tolist())
            rw.extend(output["reference_vision_weight"].cpu().tolist())
            adj.extend(output["context_adjustment"].cpu().tolist())

    result = metrics(preds, labels)
    ref = metrics(refs, labels)
    base = metrics(bases, labels)
    result["reference_mae"] = ref["mae"]
    result["reference_corr"] = ref["corr"]
    result["base_mae"] = base["mae"]
    result["mean_conditioned_vision_weight"] = float(np.mean(cw))
    result["mean_reference_vision_weight"] = float(np.mean(rw))
    result["mean_abs_weight_change"] = float(
        np.mean(np.abs(np.asarray(cw) - np.asarray(rw)))
    )
    result["mean_abs_context_adjustment"] = float(np.mean(np.abs(adj)))
    return result


def train_epoch(model, loader, device, optimizer):
    model.train()
    criterion = nn.SmoothL1Loss()
    total = 0.0
    count = 0

    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = forward_model(model, batch, "all")
        loss = criterion(output["prediction"], batch["label"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            1.0
        )
        optimizer.step()
        n = batch["label"].shape[0]
        total += loss.detach().item() * n
        count += n

    return total / count


def null_test(model, loader, device):
    batch = next(iter(loader))
    batch = move_batch(batch, device)
    model.eval()

    with torch.no_grad():
        output = forward_model(model, batch, "none")

    diff = float(
        (output["prediction"] - output["reference_prediction"])
        .abs()
        .max()
        .cpu()
    )

    passed = diff <= 1e-7
    print("CONTEXT NULL-INVARIANCE")
    print("max_no_context_vs_reference_diff=", f"{diff:.12f}")
    print("PASSED=", passed)

    if not passed:
        raise RuntimeError("Context invariance failed")


def train_seed(seed, train_dataset, valid_dataset, collate, device, args):
    seed_everything(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)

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

    model = make_context_model(train_dataset, device)

    if seed == args.seeds[0]:
        null_test(model, valid_loader, device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    out_dir = Path(f"outputs/cser_context_selector/mosi/seed_{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    best_mae = math.inf
    best_epoch = 0
    patience_count = 0

    print()
    print("=" * 72)
    print("CONTEXT SEED:", seed)
    print("=" * 72)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, device, optimizer)
        val = evaluate(model, valid_loader, device, "all")

        print(
            f"seed={seed} "
            f"epoch={epoch:02d} "
            f"train={train_loss:.6f} "
            f"val={val['mae']:.6f} "
            f"reference={val['reference_mae']:.6f} "
            f"gain={val['reference_mae'] - val['mae']:+.6f} "
            f"dw={val['mean_abs_weight_change']:.6f} "
            f"adj={val['mean_abs_context_adjustment']:.4f} "
            f"scale={float(model.context_scale.detach()):.5f}"
        )

        if val["mae"] < best_mae - 1e-6:
            best_mae = val["mae"]
            best_epoch = epoch
            patience_count = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "seed": seed,
                    "validation": val
                },
                out_dir / "checkpoint.pt"
            )
        else:
            patience_count += 1

        if patience_count >= args.patience:
            break

    checkpoint = torch.load(
        out_dir / "checkpoint.pt",
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model"])

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "all": evaluate(model, valid_loader, device, "all"),
        "semantic_only": evaluate(model, valid_loader, device, "semantic"),
        "recent_only": evaluate(model, valid_loader, device, "recent"),
        "no_context": evaluate(model, valid_loader, device, "none")
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 42, 2026])
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    train_dataset = ContextDataset("train")
    valid_dataset = ContextDataset("valid")

    base_collate = make_collate(
        train_dataset.text_dim,
        train_dataset.audio_dim,
        train_dataset.vision_dim
    )
    collate = make_context_collate(base_collate)

    results = []
    for seed in args.seeds:
        results.append(
            train_seed(
                seed,
                train_dataset,
                valid_dataset,
                collate,
                device,
                args
            )
        )

    gains = np.asarray(
        [x["all"]["reference_mae"] - x["all"]["mae"] for x in results],
        dtype=float
    )

    wins = int(np.sum(gains > 0))
    meaningful = int(np.sum(gains >= 0.001))
    mean_gain = float(gains.mean())
    std_gain = float(gains.std(ddof=1) if len(gains) > 1 else 0.0)
    keep_context = bool(mean_gain >= 0.001 and wins >= 2)
    best = min(results, key=lambda x: x["all"]["mae"])

    summary = {
        "protocol": "frozen_seed42_vision_core_context_selector_only",
        "test_evaluated": False,
        "seeds": args.seeds,
        "mean_gain": mean_gain,
        "std_gain": std_gain,
        "wins": wins,
        "meaningful_wins_ge_0_001": meaningful,
        "keep_context_in_predictive_path": keep_context,
        "best_seed": best["seed"],
        "results": results
    }

    out = Path(
        "outputs/cser_context_selector/mosi/context_selector_suite.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w") as f:
        json.dump(summary, f, indent=2)

    print()
    print("=" * 72)
    print("CONTEXT SELECTOR DECISION")
    print("=" * 72)

    for result in results:
        value = result["all"]
        print(
            f"seed={result['seed']} "
            f"reference={value['reference_mae']:.6f} "
            f"context={value['mae']:.6f} "
            f"gain={value['reference_mae'] - value['mae']:+.6f} "
            f"epoch={result['best_epoch']}"
        )

    print("MEAN GAIN:", f"{mean_gain:+.6f}")
    print("STD GAIN:", f"{std_gain:.6f}")
    print("WINS:", f"{wins}/{len(results)}")
    print("GAINS >= 0.001:", f"{meaningful}/{len(results)}")
    print("KEEP CONTEXT:", keep_context)

    print()
    print("BEST-SEED SOURCE ABLATION")
    print("seed:", best["seed"])

    for key in ["all", "semantic_only", "recent_only", "no_context"]:
        value = best[key]
        print(
            f"{key:15s} "
            f"MAE={value['mae']:.6f} "
            f"reference={value['reference_mae']:.6f} "
            f"gain={value['reference_mae'] - value['mae']:+.6f} "
            f"weight_change={value['mean_abs_weight_change']:.6f}"
        )

    print()
    print("TEST EVALUATED:", False)
    print("OUTPUT:", out)


if __name__ == "__main__":
    main()
