import csv
import json
import math
import sys
import runpy
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "scripts"))

import evaluate_chsims_deletion_faithfulness as E

F = runpy.run_path(
    "scripts/final_review/31_final_predictor_ig.py"
)

OUT = Path(__file__).resolve().parent

REF = Path(
    "outputs/final_review/"
    "chsims_unbiased_20261224_172945"
)

reference = json.loads(
    (REF / "final_predictor_ig_summary.json").read_text()
)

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

    with (REF / f"nodes_seed_{seed}.csv").open() as f:
        for row in csv.DictReader(f):
            groups[row["id"]].append(row)


    previous_file = Path(
        "outputs/final_review/"
        "chsims_coalition_20261224_172229"
    ) / f"coalitions_seed_{seed}.jsonl"

    previous = {}

    with previous_file.open() as f:
        for line in f:
            record = json.loads(line)
            assert record["id"] not in previous
            previous[record["id"]] = record

    expected = {
        sid for sid, sample in cache.items()
        if len(sample["metadata"]) >= 2
    }

    assert set(groups) == expected
    assert len(groups) == 221
    assert set(previous).issubset(groups)

    reused = 0
    computed = 0

    metrics = defaultdict(list)
    records = []

    with (OUT / f"coalitions_seed_{seed}.jsonl").open("x") as saved:

        for count, (sid, rows) in enumerate(groups.items(), 1):

            sample = cache[sid]
            nodes = sample["metadata"]
            n = len(nodes)

            assert 2 <= n <= 8
            assert n == len(rows)

            tokens = []
            used = set()

            for node, row in zip(nodes, rows):

                assert int(node["start"]) == int(row["start"])
                assert int(node["end"]) == int(row["end"])

                ids = tuple(map(int, node["token_indices"]))

                assert ids and not used.intersection(ids)
                used.update(ids)
                tokens.append(ids)

            full = (1 << n) - 1

            Z = np.array([
                [(m >> j) & 1 for j in range(n)]
                for m in range(full + 1)
            ], dtype=float)

            if sid in previous:

                record = previous[sid]

                assert record["tokens"] == [
                    list(t) for t in tokens
                ]

                assert np.allclose(
                    record["deletion_effects"],
                    [
                        float(r["deletion_effect"])
                        for r in rows
                    ],
                    atol=1e-8,
                    rtol=1e-7
                )

                y = np.asarray(
                    record["coalition_predictions"],
                    dtype=float
                )

                assert y.shape == (full + 1,)
                reused += 1

            else:
                computed += 1
                i = index[sid]
                item = dataset[i]
                stored = item["text_bert"].long()

                # 1 = present, 0 = masked.
                key = (sid, tuple(tokens))

                if key not in base_cache:

                    predictions = []

                    for start in range(0, len(Z), BATCH):

                        variants = []

                        for z in Z[start:start+BATCH]:

                            variant = stored.clone()

                            for j in range(n):
                                if z[j] == 0:
                                    variant[0, list(tokens[j])] = (
                                        tokenizer.mask_token_id
                                    )

                            variants.append(variant)

                        pred = E.predict_b0_variants(
                            base,
                            item,
                            torch.stack(variants),
                            device
                        )

                        predictions.append(pred.cpu())

                    base_cache[key] = torch.cat(predictions)

                bp = base_cache[key]
                predictions = []

                for start in range(0, len(bp), BATCH):

                    pred = E.final_predictions(
                        residual,
                        ckpt,
                        bp[start:start+BATCH].to(device),
                        vision[i],
                        masks[i],
                        device
                    )

                    predictions.append(pred.cpu())

                y = torch.cat(predictions).numpy().reshape(-1)
                y = y.astype(float)

            assert np.isfinite(y).all()

            # Verify frozen predictor and cached occlusion.
            assert abs(
                y[full] - sample["original_final_prediction"]
            ) <= E.TOLERANCE, (seed, sid, "prediction")

            for j, node in enumerate(nodes):

                effect = y[full] - y[full ^ (1 << j)]

                assert abs(
                    effect - node["mask_effect"]
                ) <= 2 * E.TOLERANCE, (seed, sid, j, "mask")

            # Exact Shapley values.
            shap = np.zeros(n)

            for j in range(n):

                bit = 1 << j

                for m in range(full + 1):

                    if m & bit:
                        continue

                    k = bin(m).count("1")

                    w = (
                        math.factorial(k)
                        * math.factorial(n-k-1)
                        / math.factorial(n)
                    )

                    shap[j] += w * (y[m | bit] - y[m])

            assert np.isclose(
                shap.sum(),
                y[full] - y[0],
                atol=1e-8
            ), (seed, sid, "SHAP efficiency")

            # Exhaustive LIME-style weighted local ridge.
            distance = 100 * (
                1 - np.sqrt(Z.sum(axis=1) / n)
            )

            weights = np.exp(
                -(distance ** 2) / (2 * 25.0 ** 2)
            )

            lime = Ridge(alpha=1.0, fit_intercept=True)
            lime.fit(Z, y, sample_weight=weights)

            truth = [
                abs(float(r["deletion_effect"]))
                for r in rows
            ]

            scores = {
                "a": [
                    float(v["robust_absolute_effect"])
                    for v in nodes
                ],
                "S": [float(r["S"]) for r in rows],
                "occlusion": [
                    abs(float(v["mask_effect"]))
                    for v in nodes
                ],
                "IG": [
                    abs(float(r["fp_ig_signed"]))
                    for r in rows
                ],
                "SHAP_exact": np.abs(shap),
                "LIME_exhaustive": np.abs(lime.coef_)
            }

            for method, score in scores.items():

                assert np.isfinite(score).all()

                for metric, fn in [
                    ("concordance", F["concordance"]),
                    ("top1", F["top1_hit"])
                ]:

                    v = fn(score, truth)

                    metrics[method + "_" + metric].append(
                        np.nan if v is None else v
                    )

            # Preserve all coalition predictions for future
            # semantic-node interaction analysis.
            saved.write(json.dumps({
                "id": sid,
                "tokens": tokens,
                "coalition_predictions": y.tolist(),
                "shap_signed": shap.tolist(),
                "lime_signed": lime.coef_.tolist(),
                "deletion_effects": [
                    float(r["deletion_effect"]) for r in rows
                ]
            }) + "\n")

            if count == 1 or count % 50 == 0:
                saved.flush()
                print(
                    f"seed={seed} samples={count}/{len(groups)}"
                    " | verification passed",
                    flush=True
                )


    assert reused == len(previous)
    assert reused + computed == 221

    print(
        f"seed={seed} reused={reused} "
        f"new={computed} total={reused+computed}",
        flush=True
    )

    summary = {
        k: float(np.nanmean(v))
        for k, v in metrics.items()
    }

    for method, old in [
        ("a", "eff"), ("S", "S"), ("IG", "fp_ig_abs")
    ]:

        ref = reference["per_seed"][str(seed)]["methods"][old]

        assert np.isclose(
            summary[method + "_concordance"],
            ref["concordance"], atol=1e-8
        )

        assert np.isclose(
            summary[method + "_top1"],
            ref["top1_hit"], atol=1e-8
        )

    paired = {}

    for method in ["SHAP_exact", "LIME_exhaustive", "occlusion"]:

        for metric in ["concordance", "top1"]:

            paired[method + "_" + metric] = (
                F["bootstrap_difference"](
                    metrics["a_" + metric],
                    metrics[method + "_" + metric],
                    seed
                )
            )

    results[str(seed)] = {
        "samples": len(groups),
        "reused": reused,
        "computed": computed,
        "metrics": summary,
        "a_vs_baselines": paired
    }

    print(json.dumps(results[str(seed)], indent=2))

    del residual, ckpt

aggregate = {}

print("\n===== FINAL AGGREGATE =====")

for key in results["1"]["metrics"]:

    values = [r["metrics"][key] for r in results.values()]

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))

    aggregate[key] = {"mean": mean, "std": std}

    print(f"{key:30s} {mean:.4f} +/- {std:.4f}")

with (OUT / "coalition_summary.json").open("x") as f:

    json.dump({
        "dataset": "CH-SIMS",
        "baseline": "semantic-node mask",
        "shap": "exact coalition Shapley values",
        "lime": {
            "variant": "exhaustive weighted local ridge",
            "kernel_width": 25.0,
            "alpha": 1.0
        },
        "training": False,
        "model_selection": False,
        "per_seed": results,
        "aggregate": aggregate
    }, f, indent=2)

print("SAVED:", OUT)
print("NO PREDICTOR RETRAINING PERFORMED")
