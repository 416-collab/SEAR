import sys
import json
import math
import torch
import numpy as np

from pathlib import Path
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "scripts"))

import evaluate_chsims_deletion_faithfulness as E

OUT = Path(__file__).resolve().parent
SEEDS = [1, 42, 2026]

assert torch.cuda.is_available()
device = torch.device("cuda:0")

tokenizer = E.AutoTokenizer.from_pretrained(
    E.BERT_PATH,
    local_files_only=True,
    use_fast=True
)

dataset = E.MMSAPickleDataset(
    E.DATA_PATH, "test"
)

assert len(dataset) == 457

vision, masks = E.vision_features(dataset)

base, _ = E.load_base_model(dataset, device)
base.eval()

assert tokenizer.mask_token_id is not None

names = [
    "reference",
    "T",
    "A",
    "TA",
    "V",
    "TV",
    "AV",
    "TAV"
]

modalities = ["text", "audio", "vision"]

special_ids = set(tokenizer.all_special_ids)

# Bit 0 = text, bit 1 = audio, bit 2 = vision.
Z = np.array([
    [(m >> j) & 1 for j in range(3)]
    for m in range(8)
], dtype=int)

base_predictions = []

print("===== FROZEN BASE COALITIONS =====")

with torch.no_grad():

    for k in range(len(dataset)):

        item = dataset[k]
        stored = item["text_bert"].long()

        masked = stored.clone()

        positions = [
            j for j in range(stored.shape[-1])
            if int(stored[1, j]) == 1
            and int(stored[0, j]) not in special_ids
        ]

        masked[0, positions] = tokenizer.mask_token_id

        text_batch = torch.stack([
            stored if z[0] else masked
            for z in Z
        ])

        audio = item["audio"]
        visual = item["vision"]

        audio_batch = torch.stack([
            audio if z[1] else torch.zeros_like(audio)
            for z in Z
        ])

        vision_batch = torch.stack([
            visual if z[2] else torch.zeros_like(visual)
            for z in Z
        ])

        al = item["audio_length"].long().repeat(8)
        vl = item["vision_length"].long().repeat(8)

        bp = base(
            text_batch.to(device),
            audio_batch.to(device),
            vision_batch.to(device),
            al.to(device),
            vl.to(device)
        ).clamp(-1.0, 1.0)

        bp = bp.reshape(-1)

        assert len(bp) == 8
        assert torch.isfinite(bp).all()

        base_predictions.append(bp.cpu())

        if (k + 1) % 100 == 0:
            print(f"Base samples: {k+1}/457",
                  flush=True)

results = {}

def metrics(labels, pred):

    return {
        "mae": float(np.mean(np.abs(labels-pred))),
        "corr": float(np.corrcoef(labels, pred)[0, 1])
                if np.std(pred) > 0 else None,
        "acc2": float(np.mean(
            (labels > 0) == (pred > 0)
        )),
        "f1": float(f1_score(
            labels > 0,
            pred > 0,
            average="weighted",
            zero_division=0
        ))
    }

for seed in SEEDS:

    print(f"\n===== SEED {seed} =====")

    cache = E.make_cache_map(torch.load(
        E.QVR_ROOT / f"seed_{seed}.pt",
        map_location="cpu",
        weights_only=False
    ))

    residual, ckpt = E.load_residual(seed, device)
    residual.eval()

    all_y = []
    all_phi = []
    all_effects = []
    all_residuals = []
    labels = []

    max_error = 0.0

    with (OUT / f"modality_seed_{seed}.jsonl").open("x") as f:

        for k, sid in enumerate(dataset.ids):

            sample = cache[str(sid)]
            bp = base_predictions[k].to(device)

            y = np.empty(8, dtype=float)

            # No vision: disable visual residual.
            y[:4] = bp[:4].cpu().numpy()

            # Vision available: use original residual.
            p = E.final_predictions(
                residual,
                ckpt,
                bp[4:],
                vision[k],
                masks[k],
                device
            )

            y[4:] = (
                p.detach().cpu().numpy().reshape(-1)
            )

            assert np.isfinite(y).all()

            original = float(
                sample["original_final_prediction"]
            )

            error = abs(y[7] - original)
            max_error = max(max_error, error)

            assert error <= E.TOLERANCE, (
                seed, sid, error
            )

            phi = np.zeros(3)

            for j in range(3):

                bit = 1 << j

                for m in range(8):

                    if m & bit:
                        continue

                    size = bin(m).count("1")

                    weight = (
                        math.factorial(size)
                        * math.factorial(2-size)
                        / math.factorial(3)
                    )

                    phi[j] += weight * (
                        y[m | bit] - y[m]
                    )

            assert np.isclose(
                phi.sum(), y[7]-y[0],
                atol=1e-8
            )

            effects = np.array([
                y[7] - y[7 ^ (1 << j)]
                for j in range(3)
            ])

            residual_effect = (
                y[7] - float(bp[7].cpu())
            )

            label = float(np.clip(
                dataset.labels[k], -1.0, 1.0
            ))

            all_y.append(y)
            all_phi.append(phi)
            all_effects.append(effects)
            all_residuals.append(residual_effect)
            labels.append(label)

            f.write(json.dumps({
                "id": str(sid),
                "label": label,
                "coalition_predictions": dict(
                    zip(names, y.tolist())
                ),
                "shapley": dict(
                    zip(modalities, phi.tolist())
                ),
                "removal_effects": dict(
                    zip(modalities, effects.tolist())
                ),
                "visual_residual_effect": residual_effect
            }) + "\n")

    y = np.asarray(all_y)
    phi = np.asarray(all_phi)
    effects = np.asarray(all_effects)
    labels = np.asarray(labels)

    summary = {
        "samples": len(labels),
        "max_reproduction_error": max_error,
        "predictive_metrics": {
            name: metrics(labels, y[:, j])
            for j, name in enumerate(names)
        },
        "modalities": {
            name: {
                "mean_absolute_shapley": float(
                    np.mean(np.abs(phi[:, j]))
                ),
                "mean_absolute_removal_effect": float(
                    np.mean(np.abs(effects[:, j]))
                )
            }
            for j, name in enumerate(modalities)
        },
        "mean_absolute_visual_residual_effect": float(
            np.mean(np.abs(all_residuals))
        )
    }

    results[str(seed)] = summary

    print(json.dumps(summary, indent=2))
    del residual, ckpt, cache

print("\n===== FINAL MODALITY AGGREGATE =====")

aggregate = {}

for name in modalities:

    aggregate[name] = {}

    for metric in [
        "mean_absolute_shapley",
        "mean_absolute_removal_effect"
    ]:

        values = [
            v["modalities"][name][metric]
            for v in results.values()
        ]

        aggregate[name][metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1))
        }

        print(
            f"{name:8s} {metric:30s} "
            f"{np.mean(values):.4f} +/- "
            f"{np.std(values, ddof=1):.4f}"
        )

print("\n===== PREDICTIVE ABLATION MAE =====")

ablation = {}

for name in names:

    values = [
        v["predictive_metrics"][name]["mae"]
        for v in results.values()
    ]

    ablation[name] = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1))
    }

    print(
        f"{name:12s} "
        f"{np.mean(values):.4f} +/- "
        f"{np.std(values, ddof=1):.4f}"
    )

with (OUT / "modality_summary.json").open("x") as f:

    json.dump({
        "dataset": "CH-SIMS",
        "coalition_order": names,
        "references": {
            "text": "mask non-special active tokens",
            "audio": "zero input, original length",
            "vision": "zero input, original length",
            "visual_residual": "disabled without vision"
        },
        "training": False,
        "model_selection": False,
        "per_seed": results,
        "aggregate": aggregate,
        "ablation_mae": ablation
    }, f, indent=2)

print("\nSAVED:", OUT)
print("NO PREDICTOR RETRAINING PERFORMED")
