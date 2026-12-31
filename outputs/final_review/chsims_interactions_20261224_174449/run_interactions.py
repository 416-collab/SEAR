import csv
import sys
import json
import torch
import numpy as np

from pathlib import Path
from itertools import combinations
from collections import defaultdict
from scipy.stats import spearmanr

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "scripts"))

import evaluate_chsims_deletion_faithfulness as E

ROOT = Path("outputs/final_review")
OUT = Path(__file__).resolve().parent

D = ROOT / "chsims_unbiased_20261224_172945"
C = ROOT / "chsims_coalition_expanded_20261224_173648"

SEEDS = [1, 42, 2026]
BATCH = 8

assert torch.cuda.is_available()
device = torch.device("cuda:0")

tokenizer = E.AutoTokenizer.from_pretrained(
    E.BERT_PATH,
    local_files_only=True,
    use_fast=True
)

dataset = E.MMSAPickleDataset(E.DATA_PATH, "test")
index = {str(s): i for i, s in enumerate(dataset.ids)}

vision, masks = E.vision_features(dataset)

base, _ = E.load_base_model(dataset, device)
base.eval()

base_cache = {}
results = {}

for seed in SEEDS:

    print(f"\n===== SEED {seed} =====", flush=True)

    cache = E.make_cache_map(torch.load(
        E.QVR_ROOT / f"seed_{seed}.pt",
        map_location="cpu",
        weights_only=False
    ))

    residual, ckpt = E.load_residual(seed, device)
    residual.eval()

    groups = defaultdict(list)

    with (D / f"nodes_seed_{seed}.csv").open() as f:
        for row in csv.DictReader(f):
            groups[row["id"]].append(row)

    coalitions = {}

    with (C / f"coalitions_seed_{seed}.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            assert rec["id"] not in coalitions
            coalitions[rec["id"]] = rec

    assert set(groups) == set(coalitions)
    assert len(groups) == 221

    records = []
    sample_gains = []

    for count, (sid, rows) in enumerate(groups.items(), 1):

        sample = cache[sid]
        nodes = sample["metadata"]
        rec = coalitions[sid]

        n = len(nodes)
        full = (1 << n) - 1

        y = np.asarray(
            rec["coalition_predictions"],
            dtype=float
        )

        assert len(rows) == n
        assert y.shape == (1 << n,)
        assert np.isfinite(y).all()

        spans = [
            (int(v["start"]), int(v["end"]))
            for v in nodes
        ]

        assert spans == [
            (int(r["start"]), int(r["end"]))
            for r in rows
        ]

        assert rec["tokens"] == [
            list(map(int, v["token_indices"]))
            for v in nodes
        ]

        deletion = np.array([
            float(r["deletion_effect"])
            for r in rows
        ])

        assert np.allclose(
            deletion, rec["deletion_effects"]
        )

        original = float(
            sample["original_final_prediction"]
        )

        assert abs(y[full] - original) <= E.TOLERANCE

        pairs = list(combinations(range(n), 2))

        k = index[sid]
        item = dataset[k]
        stored = item["text_bert"].long()
        text = str(sample["model_text"])
        length = int(stored.shape[-1])

        key = (sid, text, tuple(spans))

        if key not in base_cache:

            variants = [stored]

            for i, j in pairs:

                a, b = sorted([spans[i], spans[j]])

                assert 0 <= a[0] < a[1] <= b[0]
                assert b[0] < b[1] <= len(text)

                joint = E.delete_span(text, *b)
                joint = E.delete_span(joint, *a)

                variants.append(
                    E.encode_text(
                        tokenizer, joint, length
                    )
                )

            bp = []

            for start in range(0, len(variants), BATCH):

                pred = E.predict_b0_variants(
                    base,
                    item,
                    torch.stack(
                        variants[start:start+BATCH]
                    ),
                    device
                )

                bp.append(pred.cpu())

            base_cache[key] = torch.cat(bp)

        with torch.no_grad():

            pred = E.final_predictions(
                residual,
                ckpt,
                base_cache[key].to(device),
                vision[k],
                masks[k],
                device
            )

        pred = (
            pred.detach().cpu().numpy()
            .reshape(-1).astype(float)
        )

        assert len(pred) == len(pairs) + 1
        assert np.isfinite(pred).all()
        assert abs(pred[0] - original) <= E.TOLERANCE

        gains = []

        for pos, (i, j) in enumerate(pairs, 1):

            bi = 1 << i
            bj = 1 << j

            mask_interaction = (
                y[full]
                - y[full ^ bi]
                - y[full ^ bj]
                + y[full ^ bi ^ bj]
            )

            joint_deletion = original - pred[pos]

            deletion_interaction = (
                deletion[i]
                + deletion[j]
                - joint_deletion
            )

            # Zero interaction is the additive baseline.
            error_additive = abs(deletion_interaction)

            error_mask = abs(
                mask_interaction - deletion_interaction
            )

            gains.append(error_additive - error_mask)

            records.append({
                "id": sid,
                "node_i": i,
                "node_j": j,
                "mask_interaction": float(mask_interaction),
                "deletion_interaction": float(deletion_interaction),
                "additive_error": float(error_additive),
                "mask_error": float(error_mask)
            })

        sample_gains.append(float(np.mean(gains)))

        if count == 1 or count % 50 == 0:
            print(
                f"seed={seed} samples={count}/221",
                flush=True
            )

    m = np.array([
        r["mask_interaction"] for r in records
    ])

    d = np.array([
        r["deletion_interaction"] for r in records
    ])

    valid = (
        (np.abs(m) > 1e-6)
        & (np.abs(d) > 1e-6)
    )

    summary = {
        "samples": len(groups),
        "pairs": len(records),
        "spearman_signed": float(spearmanr(m, d).statistic),
        "spearman_magnitude": float(
            spearmanr(np.abs(m), np.abs(d)).statistic
        ),
        "sign_evaluable_pairs": int(valid.sum()),
        "sign_agreement": float(
            np.mean(np.sign(m[valid]) == np.sign(d[valid]))
        ) if valid.any() else None,
        "additive_baseline_mae": float(np.mean(np.abs(d))),
        "mask_interaction_mae": float(np.mean(np.abs(m-d))),
        "mean_utterance_mae_improvement": float(
            np.mean(sample_gains)
        ),
        "mean_absolute_mask_interaction": float(
            np.mean(np.abs(m))
        ),
        "mean_absolute_deletion_interaction": float(
            np.mean(np.abs(d))
        )
    }

    results[str(seed)] = summary

    with (OUT / f"interactions_seed_{seed}.jsonl").open("x") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(json.dumps(summary, indent=2), flush=True)

    del residual, ckpt

aggregate = {}

print("\n===== FINAL AGGREGATE =====")

for metric in [
    "spearman_signed",
    "spearman_magnitude",
    "sign_agreement",
    "additive_baseline_mae",
    "mask_interaction_mae",
    "mean_utterance_mae_improvement"
]:

    values = np.array([
        v[metric] for v in results.values()
    ], dtype=float)

    assert np.isfinite(values).all()

    aggregate[metric] = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1))
    }

    print(
        f"{metric:34s} "
        f"{np.mean(values):.4f} +/- "
        f"{np.std(values, ddof=1):.4f}"
    )

with (OUT / "interaction_summary.json").open("x") as f:
    json.dump({
        "dataset": "CH-SIMS",
        "training": False,
        "model_selection": False,
        "per_seed": results,
        "aggregate": aggregate
    }, f, indent=2)

print("\nSAVED:", OUT)
print("NO PREDICTOR RETRAINING PERFORMED")
