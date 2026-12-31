import sys
import csv
import json
import runpy
import torch
import numpy as np

from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "scripts"))

import evaluate_mosei_semantic_seed as E

F = runpy.run_path(
    "scripts/final_review/31_final_predictor_ig.py"
)

OUT = Path(__file__).resolve().parent
SEEDS = [1, 12, 42, 111, 2026]
BATCH = 32
TOL = 1e-4

assert torch.cuda.is_available()
device = torch.device("cuda:0")

def resolve_data_path(value):
    p = Path(value).expanduser()

    if p.exists():
        return str(p)

    p = Path.home() / p

    assert p.exists(), str(p)
    return str(p)

E.DATA_PATH = resolve_data_path(E.DATA_PATH)
E.BERT_PATH = resolve_data_path(E.BERT_PATH)

dataset = E.MMSAPickleDataset(
    E.DATA_PATH, "test"
)

assert len(dataset) == 4659

tokenizer = E.AutoTokenizer.from_pretrained(
    E.BERT_PATH,
    local_files_only=True,
    use_fast=True
)

concordance = F["concordance"]
top1 = F["top1_hit"]

results = {}

def predict(model, jobs):

    output = []

    with torch.inference_mode():

        for start in range(0, len(jobs), BATCH):

            batch = jobs[start:start+BATCH]

            idx = np.array([
                j[0] for j in batch
            ])

            text = torch.stack([
                j[1] for j in batch
            ]).to(device)

            audio = torch.from_numpy(
                dataset.audio[idx]
            ).to(device)

            vision = torch.from_numpy(
                dataset.vision[idx]
            ).to(device)

            al = torch.from_numpy(
                dataset.audio_lengths[idx]
            ).long().to(device)

            vl = torch.from_numpy(
                dataset.vision_lengths[idx]
            ).long().to(device)

            p = model(
                text, audio, vision, al, vl
            )

            output.extend(
                p.reshape(-1).cpu().tolist()
            )

    return np.asarray(output, dtype=float)

for seed in SEEDS:

    print(f"\n===== MOSEI SEED {seed} =====",
          flush=True)

    cache = torch.load(
        E.cache_path(seed),
        map_location="cpu",
        weights_only=False
    )

    samples = cache["splits"]["test"]
    assert len(samples) == len(dataset)

    model = E.load_model(
        dataset, seed, device
    )

    model.eval()

    metrics = defaultdict(list)

    all_nodes = 0
    with_nodes = 0
    ranking_samples = 0

    max_error = 0.0

    direction = []
    reliability_rows = []

    with (OUT / f"nodes_seed_{seed}.csv").open(
        "x", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "id", "start", "end",
            "a", "mu", "q", "r", "S",
            "mask_effect", "deletion_effect"
        ])

        for start in range(0, len(dataset), 32):

            jobs = []
            groups = []

            for k in range(
                start, min(start+32, len(dataset))
            ):

                sample = samples[k]
                sid = dataset.ids[k]

                assert str(sample["id"]) == sid

                nodes = sample["metadata"]

                if not nodes:
                    continue

                with_nodes += 1
                all_nodes += len(nodes)

                stored = torch.from_numpy(
                    dataset.text_bert[k]
                ).long()

                text = E.clean_text(
                    dataset.raw_text[k]
                )

                offset = len(jobs)

                jobs.append((k, stored))

                for node in nodes:

                    a = int(node["start"])
                    b = int(node["end"])

                    assert 0 <= a < b <= len(text)

                    assert text[a:b] == node["surface"], (
                        seed, sid, a, b
                    )

                    deleted = E.delete_span(
                        text, a, b
                    )

                    encoded = E.tokenize_text(
                        tokenizer,
                        deleted,
                        stored.shape[-1]
                    )

                    jobs.append((k, encoded))

                groups.append((
                    sample, sid, offset
                ))

            if not jobs:
                continue

            p = predict(model, jobs)
            assert np.isfinite(p).all()

            for sample, sid, offset in groups:

                nodes = sample["metadata"]
                n = len(nodes)

                original = p[offset]

                expected = np.array([
                    v["base_prediction"]
                    for v in nodes
                ])

                error = float(np.max(
                    np.abs(expected-original)
                ))

                max_error = max(max_error, error)

                assert error <= TOL, (
                    seed, sid, error
                )

                deletion = (
                    original
                    - p[offset+1:offset+1+n]
                )

                a = np.array([
                    v["robust_absolute_effect"]
                    for v in nodes
                ])

                mu = np.array([
                    v["robust_effect"]
                    for v in nodes
                ])

                q = sample["q"].numpy().astype(float)
                r = sample["r"].numpy().astype(float)

                mask = np.array([
                    v["mask_effect"]
                    for v in nodes
                ])

                assert len(q) == len(r) == n

                scores = {
                    "a": a,
                    "q": q,
                    "S": q*r,
                    "r": r,
                    "occlusion": np.abs(mask),
                    "length": np.array([
                        v["end"]-v["start"]
                        for v in nodes
                    ])
                }

                if n >= 2:

                    ranking_samples += 1
                    truth = np.abs(deletion)

                    for name, score in scores.items():

                        for metric, fn in [
                            ("concordance", concordance),
                            ("top1", top1)
                        ]:

                            value = fn(score, truth)

                            metrics[
                                name+"_"+metric
                            ].append(
                                np.nan if value is None
                                else value
                            )

                for j, node in enumerate(nodes):

                    writer.writerow([
                        sid,
                        node["start"],
                        node["end"],
                        a[j], mu[j], q[j], r[j],
                        q[j]*r[j],
                        mask[j], deletion[j]
                    ])

                    if (
                        abs(mu[j]) > 1e-8
                        and abs(deletion[j]) > 1e-8
                    ):

                        correct = float(
                            np.sign(mu[j])
                            == np.sign(deletion[j])
                        )

                        direction.append(correct)

                        reliability_rows.append([
                            a[j], r[j], correct
                        ])

            if start % 512 == 0:
                print(
                    f"seed={seed} "
                    f"samples={start}/{len(dataset)} "
                    f"nodes={all_nodes}",
                    flush=True
                )

    summary = {
        "test_samples": len(dataset),
        "samples_with_nodes": with_nodes,
        "ranking_samples": ranking_samples,
        "total_nodes": all_nodes,
        "max_reproduction_error": max_error,
        "direction_agreement": float(
            np.mean(direction)
        ),
        "direction_evaluable_nodes": len(direction),
        "metrics": {
            key: float(np.nanmean(value))
            for key, value in metrics.items()
        },
        "valid_metric_counts": {
            key: int(np.isfinite(value).sum())
            for key, value in metrics.items()
        }
    }

    assert all_nodes == 19093
    assert with_nodes == 4483

    paired = {}

    for method in ["S", "occlusion"]:

        for metric in ["concordance", "top1"]:

            paired[method+"_"+metric] = (
                F["bootstrap_difference"](
                    metrics["a_"+metric],
                    metrics[method+"_"+metric],
                    seed
                )
            )

    summary["a_vs_baselines"] = paired

    results[str(seed)] = summary

    with (OUT / f"summary_seed_{seed}.json").open(
        "x"
    ) as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2),
          flush=True)

    del model, cache, samples

    torch.cuda.empty_cache()

aggregate = {}

print("\n===== FINAL MOSEI AGGREGATE =====")

for key in results["1"]["metrics"]:

    vals = [
        r["metrics"][key]
        for r in results.values()
    ]

    aggregate[key] = {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1))
    }

    print(
        f"{key:25s} "
        f"{np.mean(vals):.4f} +/- "
        f"{np.std(vals, ddof=1):.4f}"
    )

with (OUT / "mosei_transfer_summary.json").open(
    "x"
) as f:

    json.dump({
        "dataset": "CMU-MOSEI",
        "predictor": "existing frozen B0",
        "seeds": SEEDS,
        "eligibility": "at least two semantic nodes",
        "training": False,
        "model_selection": False,
        "per_seed": results,
        "aggregate": aggregate
    }, f, indent=2)

print("\nSAVED:", OUT)
print("NO PREDICTOR RETRAINING PERFORMED")
