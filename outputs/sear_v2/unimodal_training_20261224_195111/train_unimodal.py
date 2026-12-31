import sys
import os
import csv
import json
import pickle
import random
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path.cwd()))
from models.bert_tav_regression import SequenceEncoder

OUT = Path(__file__).resolve().parent
DATA = Path.home() / "CSER_DATA/processed/CHSIMS/unaligned_39.pkl"

SEED = 42
BATCH = 32
EPOCHS = 40
PATIENCE = 5
LR = 0.001

assert DATA.is_file()

print("===== DATA AND LABEL AUDIT =====", flush=True)

with DATA.open("rb") as f:
    raw = pickle.load(f)

data = {s: raw[s] for s in ["train", "valid"]}
del raw

audit = {}

for split, d in data.items():

    print(split, "keys:", sorted(d.keys()))

    audit[split] = {
        "samples": len(d["id"]),
        "keys": sorted(d.keys())
    }

    for key in d:

        if "label" in key.lower():

            x = np.asarray(d[key])

            print(
                key, "shape:", x.shape,
                "range:", np.min(x), np.max(x)
            )

            audit[split][key] = {
                "shape": list(x.shape),
                "min": float(np.min(x)),
                "max": float(np.max(x))
            }

(OUT / "data_audit.json").write_text(
    json.dumps(audit, indent=2)
)

assert len(data["train"]["id"]) == 1368
assert len(data["valid"]["id"]) == 456

assert not (
    set(map(str, data["train"]["id"]))
    & set(map(str, data["valid"]["id"]))
)

required = [
    "regression_labels",
    "regression_labels_A",
    "regression_labels_V"
]

for split, d in data.items():
    for key in required:
        assert key in d, (
            f"STOP: {split} missing {key}. "
            "Inspect saved data_audit.json"
        )

        y = np.asarray(d[key]).reshape(-1)

        assert len(y) == len(d["id"])
        assert np.isfinite(y).all()
        assert np.abs(y).max() <= 1.00001

print("[OK] Modality-specific labels verified")

assert torch.cuda.is_available()
device = torch.device("cuda:0")

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

class UnimodalModel(nn.Module):

    def __init__(self, dim):
        super().__init__()

        self.encoder = SequenceEncoder(
            dim, 64, 128, 0.3
        )

        self.head = nn.Linear(128, 1)

    def forward(self, x, lengths):
        return self.head(
            self.encoder(x, lengths)
        ).squeeze(-1)

def prepare(split, modality, native_key):

    d = data[split]

    x = np.asarray(d[modality], dtype=np.float32)

    lengths = np.asarray(
        d.get(
            modality + "_lengths",
            [x.shape[1]] * len(x)
        ),
        dtype=np.int64
    ).reshape(-1)

    lengths = np.clip(lengths, 1, x.shape[1])

    native = np.asarray(
        d[native_key], dtype=np.float32
    ).reshape(-1)

    overall = np.asarray(
        d["regression_labels"], dtype=np.float32
    ).reshape(-1)

    assert np.isfinite(x).all()

    return TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(lengths),
        torch.from_numpy(native),
        torch.from_numpy(overall)
    )

def save(state, path):

    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)

def metrics(y, p):

    corr = None

    if np.std(y) > 0 and np.std(p) > 0:
        corr = float(np.corrcoef(y, p)[0, 1])

    return {
        "mae": float(np.abs(y-p).mean()),
        "corr": corr,
        "acc2": float(np.mean((y > 0) == (p > 0)))
    }

results = {}

for modality, native_key in [
    ("audio", "regression_labels_A"),
    ("vision", "regression_labels_V")
]:

    train = prepare("train", modality, native_key)
    valid = prepare("valid", modality, native_key)

    for target in ["overall", "native"]:

        seed_all()

        name = modality + "_" + target
        run = OUT / name
        run.mkdir(exist_ok=False)

        config = {
            "seed": SEED,
            "modality": modality,
            "target": target,
            "batch_size": BATCH,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LR,
            "selection_metric": "native_validation_mae",
            "test_evaluated": False
        }

        (run / "config.json").write_text(
            json.dumps(config, indent=2)
        )

        generator = torch.Generator().manual_seed(SEED)

        loader = DataLoader(
            train, batch_size=BATCH,
            shuffle=True, generator=generator
        )

        vloader = DataLoader(
            valid, batch_size=BATCH,
            shuffle=False
        )

        model = UnimodalModel(
            train.tensors[0].shape[-1]
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=1e-4
        )

        criterion = nn.SmoothL1Loss()

        best = float("inf")
        bad = 0
        history = []

        print(f"\n===== TRAINING {name} =====", flush=True)

        for epoch in range(1, EPOCHS+1):

            model.train()
            loss_sum = 0.0

            for x, lengths, yn, yo in loader:

                y = yn if target == "native" else yo

                optimizer.zero_grad(set_to_none=True)

                p = model(
                    x.to(device), lengths
                )

                loss = criterion(p, y.to(device))
                assert torch.isfinite(loss)

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()
                loss_sum += loss.item() * len(y)

            model.eval()
            preds = []

            with torch.no_grad():

                for x, lengths, yn, yo in vloader:

                    p = model(
                        x.to(device), lengths
                    ).clamp(-1, 1)

                    preds.extend(p.cpu().tolist())

            p = np.asarray(preds)
            yn = valid.tensors[2].numpy()
            yo = valid.tensors[3].numpy()

            assert np.isfinite(p).all()

            nm = metrics(yn, p)
            om = metrics(yo, p)

            record = {
                "epoch": epoch,
                "train_loss": loss_sum/len(train),
                "native_mae": nm["mae"],
                "native_corr": nm["corr"],
                "overall_mae": om["mae"],
                "overall_corr": om["corr"]
            }

            history.append(record)
            print(json.dumps(record), flush=True)

            if nm["mae"] < best:

                best = nm["mae"]
                bad = 0

                summary = {
                    "best_epoch": epoch,
                    "native_validation": nm,
                    "overall_validation": om,
                    "test_evaluated": False
                }

                save({
                    "model": model.state_dict(),
                    "config": config,
                    "summary": summary
                }, run / "best_checkpoint.pt")

                with (run / "validation_predictions.csv").open(
                    "w", newline=""
                ) as f:

                    w = csv.writer(f)
                    w.writerow([
                        "id", "native_label",
                        "overall_label", "prediction"
                    ])

                    w.writerows(zip(
                        data["valid"]["id"], yn, yo, p
                    ))

                print("[SAVED] Best checkpoint", flush=True)

            else:
                bad += 1

            save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best": best,
                "patience": bad,
                "config": config,
                "history": history,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "loader_rng": generator.get_state()
            }, run / "last_checkpoint.pt")

            with (run / "training_log.csv").open(
                "w", newline=""
            ) as f:

                w = csv.DictWriter(
                    f, fieldnames=list(record)
                )

                w.writeheader()
                w.writerows(history)

            if bad >= PATIENCE:
                print("EARLY STOPPING")
                break

        # Compare with train-median constant predictors.
        for idx, key in [
            (2, "native"), (3, "overall")
        ]:

            median = float(
                np.median(train.tensors[idx].numpy())
            )

            y = valid.tensors[idx].numpy()

            summary[key+"_median_baseline_mae"] = float(
                np.abs(y-median).mean()
            )

        (run / "metrics.json").write_text(
            json.dumps(summary, indent=2)
        )

        results[name] = summary

        del model, optimizer
        torch.cuda.empty_cache()

print("\n===== FINAL UNIMODAL RESULTS =====")

for name, result in results.items():

    print(name, json.dumps(result), flush=True)

(OUT / "unimodal_summary.json").write_text(
    json.dumps(results, indent=2)
)

manifest = {
    "script_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "encoder_source_sha256": hashlib.sha256(
        Path("models/bert_tav_regression.py").read_bytes()
    ).hexdigest(),
    "dataset": str(DATA),
    "torch_version": str(torch.__version__),
    "seed": SEED,
    "test_evaluated": False
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("SAVED:", OUT)
print("NO TEST-BASED MODEL SELECTION")
