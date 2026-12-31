import sys
import csv
import json
import random
import os
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path.cwd()))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from models.bert_tav_regression import BertTAVRegression

OUT = Path(__file__).resolve().parent

SEED = 42
EPOCHS = 20
PATIENCE = 5
BATCH = 16
AUX_WEIGHT = 0.0

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available()
device = torch.device("cuda:0")

DATA = Path.home() / "CSER_DATA/processed/CHSIMS/unaligned_39.pkl"
BERT = Path.home() / "CSER_DATA/pretrained/bert-base-chinese"

assert DATA.is_file()
assert BERT.is_dir()

config = {

    "input_normalization": "train-only valid-frame z-score",
    "normalizer_file": "feature_normalizer.npz",
    "normalized_modalities": ["audio", "vision"],
    "dataset": "CH-SIMS",
    "seed": SEED,
    "epochs": EPOCHS,
    "patience": PATIENCE,
    "batch_size": BATCH,
    "bert_lr": 2e-5,
    "head_lr": 1e-4,
    "weight_decay": 1e-4,
    "dropout": 0.3,
    "auxiliary_weight": AUX_WEIGHT,
    "dataset_path": str(DATA),
    "bert_path": str(BERT),
    "selection_metric": "validation MAE",
    "test_evaluated": False,
    "torch_version": str(torch.__version__)
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

print("===== LOADING TRAIN AND VALIDATION =====")

train = MMSAPickleDataset(str(DATA), "train")
valid = MMSAPickleDataset(str(DATA), "valid")

assert len(train) == 1368
assert len(valid) == 456
assert not set(train.ids).intersection(valid.ids)


print("===== TRAIN-ONLY NORMALIZATION =====", flush=True)

normalizers = {}
normalization_audit = {}

for modality in ["audio", "vision"]:

    x = getattr(train, modality)
    lengths = getattr(train, modality + "_lengths")

    assert x.ndim == 3
    assert len(x) == len(lengths)
    assert np.isfinite(x).all()

    frames = np.concatenate([
        seq[:int(length)]
        for seq, length in zip(x, lengths)
    ], axis=0)

    mean = frames.mean(axis=0, dtype=np.float64)
    sd = frames.std(axis=0, dtype=np.float64)

    del frames

    assert np.isfinite(mean).all()
    assert np.isfinite(sd).all()

    scale = np.where(sd < 1e-6, 1.0, sd)

    normalizers[modality + "_mean"] = mean
    normalizers[modality + "_std"] = scale

    normalization_audit[modality] = {
        "train_frames": int(lengths.sum()),
        "original_std_min": float(sd.min()),
        "original_std_max": float(sd.max()),
        "splits": {}
    }

    for split_name, dataset in [
        ("train", train),
        ("valid", valid)
    ]:

        values = getattr(dataset, modality)
        lens = getattr(dataset, modality + "_lengths")

        normalized = np.zeros_like(
            values, dtype=np.float32
        )

        for i, length in enumerate(lens):

            length = int(length)

            assert 1 <= length <= values.shape[1]

            normalized[i, :length] = (
                (values[i, :length] - mean) / scale
            ).astype(np.float32)

        assert np.isfinite(normalized).all()

        for seq, length in zip(normalized, lens):
            assert np.all(seq[int(length):] == 0)

        setattr(dataset, modality, normalized)

        normalization_audit[modality]["splits"][split_name] = {
            "shape": list(normalized.shape),
            "max_absolute_value": float(
                np.abs(normalized).max()
            ),
            "padding_preserved": True
        }

    z = np.concatenate([
        seq[:int(length)]
        for seq, length in zip(
            getattr(train, modality), lengths
        )
    ], axis=0)

    m = z.mean(axis=0, dtype=np.float64)
    st = z.std(axis=0, dtype=np.float64)

    normalization_audit[modality]["normalized_train"] = {
        "max_absolute_mean": float(np.abs(m).max()),
        "std_min": float(st.min()),
        "std_max": float(st.max())
    }

    assert np.abs(m).max() < 1e-4

    active = sd >= 1e-6
    assert np.allclose(
        st[active], 1.0, atol=1e-4
    )

    del z, values, normalized, x

    print(
        modality,
        json.dumps(normalization_audit[modality]),
        flush=True
    )

np.savez(
    OUT / "feature_normalizer.npz",
    **normalizers
)

(OUT / "normalization_audit.json").write_text(
    json.dumps(normalization_audit, indent=2)
)

print("[OK] Train-only normalization saved", flush=True)
print("[OK] Validation uses training statistics", flush=True)
print("[OK] Zero padding preserved", flush=True)


generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train, batch_size=BATCH,
    shuffle=True, num_workers=4,
    pin_memory=True, generator=generator
)

valid_loader = DataLoader(
    valid, batch_size=BATCH,
    shuffle=False, num_workers=4,
    pin_memory=True
)

class ImprovedPredictor(BertTAVRegression):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.audio_head = nn.Linear(128, 1)
        self.vision_head = nn.Linear(128, 1)

    def forward(
        self, text_bert, audio, vision,
        audio_lengths, vision_lengths,
        return_aux=False
    ):

        bert = self.bert(
            input_ids=text_bert[:, 0, :].long(),
            attention_mask=text_bert[:, 1, :].long(),
            token_type_ids=text_bert[:, 2, :].long()
        )

        ht = self.text_proj(
            bert.last_hidden_state[:, 0, :]
        )

        ha = self.audio_encoder(
            audio, audio_lengths
        )

        hv = self.vision_encoder(
            vision, vision_lengths
        )

        text_score = self.text_head(ht).squeeze(-1)

        delta = self.fusion(
            torch.cat([ht, ha, hv], dim=-1)
        ).squeeze(-1)

        prediction = (
            text_score + self.delta_scale * delta
        )

        if return_aux:
            return (
                prediction,
                self.audio_head(ha).squeeze(-1),
                self.vision_head(hv).squeeze(-1)
            )

        return prediction

model = ImprovedPredictor(
    bert_path=str(BERT),
    audio_dim=train.audio.shape[-1],
    vision_dim=train.vision.shape[-1],
    dropout=0.3
).to(device)

bert_params = list(model.bert.parameters())
bert_ids = {id(p) for p in bert_params}

head_params = [
    p for p in model.parameters()
    if id(p) not in bert_ids
]

optimizer = torch.optim.AdamW([
    {"params": bert_params, "lr": 2e-5},
    {"params": head_params, "lr": 1e-4}
], weight_decay=1e-4)

criterion = nn.SmoothL1Loss()

def inputs(batch):
    return [
        batch[k].to(device, non_blocking=True)
        for k in [
            "text_bert", "audio", "vision",
            "audio_length", "vision_length"
        ]
    ]

@torch.no_grad()
def evaluate():

    model.eval()

    labels, preds, ap, vp = [], [], [], []

    for batch in valid_loader:

        p, a, v = model(
            *inputs(batch), return_aux=True
        )

        labels.extend(batch["label"].tolist())
        preds.extend(p.clamp(-1, 1).cpu().tolist())
        ap.extend(a.clamp(-1, 1).cpu().tolist())
        vp.extend(v.clamp(-1, 1).cpu().tolist())

    y = np.asarray(labels)
    p = np.asarray(preds)

    assert np.isfinite(p).all()

    metrics = {
        "mae": float(np.abs(y-p).mean()),
        "corr": float(np.corrcoef(y, p)[0, 1]),
        "acc2": float(np.mean((y > 0) == (p > 0))),
        "f1": float(f1_score(
            y > 0, p > 0,
            average="weighted", zero_division=0
        )),
        "audio_aux_mae": float(
            np.abs(y-np.asarray(ap)).mean()
        ),
        "vision_aux_mae": float(
            np.abs(y-np.asarray(vp)).mean()
        )
    }

    assert all(np.isfinite(v) for v in metrics.values())

    return metrics, y, p

def save_checkpoint(state, name):

    temp = OUT / (name + ".tmp")

    torch.save(state, temp)
    os.replace(temp, OUT / name)

best_mae = float("inf")
best_epoch = 0
patience = 0
history = []

print("\n===== PROPER MODEL TRAINING STARTED =====")

for epoch in range(1, EPOCHS + 1):

    model.train()

    sums = np.zeros(3)
    count = 0

    for batch in train_loader:

        y = batch["label"].to(device)

        optimizer.zero_grad(set_to_none=True)

        p, a, v = model(
            *inputs(batch), return_aux=True
        )

        lf = criterion(p, y)
        la = criterion(a, y)
        lv = criterion(v, y)

        loss = lf + AUX_WEIGHT * (la + lv) / 2

        assert torch.isfinite(loss)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        sums += np.array([
            lf.item(), la.item(), lv.item()
        ]) * len(y)

        count += len(y)

    metrics, labels, predictions = evaluate()

    record = {
        "epoch": epoch,
        "train_fusion_loss": float(sums[0]/count),
        "train_audio_loss": float(sums[1]/count),
        "train_vision_loss": float(sums[2]/count),
        **metrics
    }

    history.append(record)

    print(json.dumps(record), flush=True)

    if metrics["mae"] < best_mae:

        best_mae = metrics["mae"]
        best_epoch = epoch
        patience = 0

        save_checkpoint({
            "model": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "validation": metrics
        }, "best_checkpoint.pt")

        with (OUT / "validation_predictions.csv").open(
            "w", newline=""
        ) as f:

            writer = csv.writer(f)
            writer.writerow(["id", "label", "prediction"])

            writer.writerows(zip(
                valid.ids, labels, predictions
            ))

        print("[SAVED] Best checkpoint", flush=True)

    else:
        patience += 1

    save_checkpoint({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_mae": best_mae,
        "patience": patience,
        "config": config,
        "history": history,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "loader_rng": generator.get_state()
    }, "last_checkpoint.pt")

    with (OUT / "training_log.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(history[0])
        )

        writer.writeheader()
        writer.writerows(history)

    if patience >= PATIENCE:
        print("EARLY STOPPING")
        break

best = torch.load(
    OUT / "best_checkpoint.pt",
    map_location="cpu",
    weights_only=False
)

result = {
    "best_epoch": best_epoch,
    "validation": best["validation"],
    "old_B0_seed42_validation_mae": 0.4278007155843896,
    "mae_improvement_vs_old_B0": (
        0.4278007155843896 - best_mae
    ),
    "test_evaluated": False
}

(OUT / "metrics.json").write_text(
    json.dumps(result, indent=2)
)

manifest = {
    "config": config,
    "completed_epochs": epoch,
    "script_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "base_model_source_sha256": hashlib.sha256(
        Path("models/bert_tav_regression.py").read_bytes()
    ).hexdigest(),
    "files": sorted(p.name for p in OUT.iterdir())
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("\n===== FINAL PILOT RESULT =====")
print(json.dumps(result, indent=2))
print("SAVED:", OUT)
print("NO TEST-BASED MODEL SELECTION")

