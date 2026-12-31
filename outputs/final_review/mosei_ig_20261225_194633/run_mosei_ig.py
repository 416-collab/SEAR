import sys
import csv
import gc
import json
import runpy
import hashlib
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))

from scripts import evaluate_mosei_semantic_seed as E

OUT = Path(__file__).resolve().parent

SRC = Path(
    "outputs/final_review/"
    "mosei_transfer_20261224_175231"
)

REFERENCE = Path(
    "scripts/final_review/31_final_predictor_ig.py"
)

SEEDS = [1, 12, 42, 111, 2026]
STEPS = 16
BATCH = 4
TOL = 1e-5

METHODS = [
    "a", "q", "r", "S",
    "occlusion", "ig"
]

assert torch.cuda.is_available()
device = torch.device("cuda:0")

assert SRC.is_dir(), SRC
assert REFERENCE.is_file(), REFERENCE

ref = runpy.run_path(str(REFERENCE))

concordance = ref["concordance"]
top1_hit = ref["top1_hit"]
bootstrap = ref["bootstrap_difference"]

for attr in ["DATA_PATH", "BERT_PATH"]:

    p = Path(getattr(E, attr))

    if not p.exists():
        p = Path.home() / p

    assert p.exists(), p
    setattr(E, attr, str(p.resolve()))

print("===== MOSEI IG PRE-FLIGHT =====")

for seed in SEEDS:

    for p in [
        E.checkpoint_path(seed),
        E.cache_path(seed),
        SRC / f"nodes_seed_{seed}.csv"
    ]:

        assert p.is_file(), p
        print("[OK]", p)

dataset = E.MMSAPickleDataset(
    E.DATA_PATH, "test"
)

assert len(dataset) == 4659

index_map = {
    str(sid): i
    for i, sid in enumerate(dataset.ids)
}

assert len(index_map) == len(dataset)

config = {
    "dataset": "MOSEI",
    "split": "test",
    "predictor": "existing_frozen_B0",
    "seeds": SEEDS,
    "ig_steps": STEPS,
    "sample_batch": BATCH,
    "integration": "right_endpoint",
    "embedding_baseline": "zero_word_embeddings",
    "audio_vision": "fixed",
    "prediction_clipping": False,
    "deletion_reference": str(SRC),
    "ranking_eligibility": "at_least_two_nodes",
    "reproduction_tolerance": TOL,
    "training": False,
    "model_selection": False
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2)
)

def read_cached_nodes(seed):

    rows = defaultdict(list)

    path = SRC / f"nodes_seed_{seed}.csv"

    with path.open(newline="") as f:

        for row in csv.DictReader(f):

            for k in ["start", "end"]:
                row[k] = int(row[k])

            for k in [
                "a", "mu", "q", "r", "S",
                "mask_effect", "deletion_effect"
            ]:
                row[k] = float(row[k])
                assert np.isfinite(row[k])

            rows[str(row["id"])].append(row)

    assert len(rows) == 4483
    assert sum(map(len, rows.values())) == 19093
    assert sum(len(v) >= 2 for v in rows.values()) == 3922

    return rows

def match_metadata(seed, rows):

    cache = torch.load(
        E.cache_path(seed),
        map_location="cpu",
        weights_only=False
    )

    samples = cache["splits"]["test"]

    assert len(samples) == len(dataset)

    matched = []

    for i, sample in enumerate(samples):

        sid = str(sample["id"])

        assert sid == str(dataset.ids[i])

        nodes = sample["metadata"]

        if not nodes:

            assert sid not in rows
            continue

        assert sid in rows
        assert len(nodes) == len(rows[sid])

        lookup = defaultdict(deque)

        for row in rows[sid]:
            lookup[
                (row["start"], row["end"])
            ].append(row)

        prepared = []

        for j, node in enumerate(nodes):

            key = (
                int(node["start"]),
                int(node["end"])
            )

            assert lookup[key], (seed, sid, key)

            row = dict(lookup[key].popleft())

            expected = {
                "a": float(node["robust_absolute_effect"]),
                "mu": float(node["robust_effect"]),
                "q": float(sample["q"][j]),
                "r": float(sample["r"][j])
            }

            for k, value in expected.items():

                assert np.isclose(
                    row[k], value,
                    atol=1e-6, rtol=1e-6
                ), (seed, sid, key, k)

            assert np.isclose(
                row["S"],
                expected["q"] * expected["r"],
                atol=1e-6, rtol=1e-6
            )

            assert np.isclose(
                abs(row["mask_effect"]),
                abs(float(node["mask_effect"])),
                atol=1e-6, rtol=1e-6
            )

            idx = list(map(int, node["token_indices"]))

            assert idx
            assert len(idx) == len(set(idx))

            attention = dataset.text_bert[i, 1]

            assert all(
                0 <= k < len(attention)
                and attention[k] == 1
                for k in idx
            ), (sid, idx)

            row["token_indices"] = idx
            prepared.append(row)

        assert all(not q for q in lookup.values())

        base = float(nodes[0]["base_prediction"])

        assert all(
            abs(float(n["base_prediction"]) - base) <= TOL
            for n in nodes
        )

        matched.append({
            "id": sid,
            "index": i,
            "base_prediction": base,
            "nodes": prepared
        })

    del cache, samples
    gc.collect()

    assert len(matched) == 4483

    print(
        "[OK] All 19093 cached nodes matched",
        flush=True
    )

    return matched

def integrated_gradients(model, group):

    items = [
        dataset[s["index"]]
        for s in group
    ]

    n = len(items)

    # Alpha 0 is included only for completeness
    # diagnostics. IG uses alpha 1/16 ... 1.
    k = STEPS + 1

    def stack(name):

        return torch.stack(
            [x[name] for x in items]
        ).repeat_interleave(
            k, dim=0
        ).to(device)

    text = stack("text_bert")
    audio = stack("audio")
    vision = stack("vision")
    alen = stack("audio_length")
    vlen = stack("vision_length")

    alphas = (
        torch.arange(
            k, dtype=torch.float32,
            device=device
        ) / STEPS
    ).repeat(n)

    captured = {}

    def hook(module, inputs, output):

        captured["original"] = output.detach()

        scaled = (
            output.detach()
            * alphas[:, None, None]
        ).requires_grad_(True)

        captured["scaled"] = scaled

        return scaled

    handle = (
        model.bert.embeddings.word_embeddings
        .register_forward_hook(hook)
    )

    try:

        with torch.enable_grad():

            predictions = model(
                text, audio, vision, alen, vlen
            ).reshape(n, k)

            gradients = torch.autograd.grad(
                predictions[:, 1:].sum(),
                captured["scaled"],
                retain_graph=False,
                create_graph=False
            )[0]

        gradients = gradients.reshape(
            n, k,
            gradients.shape[-2],
            gradients.shape[-1]
        )

        original = captured["original"].reshape(
            n, k,
            gradients.shape[-2],
            gradients.shape[-1]
        )[:, -1]

        # Signed sum over embedding dimensions.
        attribution = (
            original
            * gradients[:, 1:].mean(dim=1)
        ).sum(dim=-1)

        result = (
            attribution.detach().cpu().numpy(),
            predictions[:, -1].detach().cpu().numpy(),
            predictions[:, 0].detach().cpu().numpy()
        )

    finally:

        handle.remove()

    return result

def evaluate_group(model, group):

    attr, pred, base = integrated_gradients(
        model, group
    )

    assert np.isfinite(attr).all()
    assert np.isfinite(pred).all()
    assert np.isfinite(base).all()

    expected = np.asarray([
        s["base_prediction"]
        for s in group
    ])

    # Retry individual samples only if numerical
    # batch reproduction exceeds the tolerance.
    if np.max(np.abs(pred - expected)) > TOL and len(group) > 1:

        results = [
            evaluate_group(model, [s])
            for s in group
        ]

        return tuple(
            np.concatenate([r[i] for r in results], axis=0)
            for i in range(3)
        )

    assert np.max(
        np.abs(pred - expected)
    ) <= TOL, (
        "Predictor reproduction failed",
        [s["id"] for s in group],
        pred.tolist(),
        expected.tolist()
    )

    return attr, pred, base

def run_seed(seed):

    print(f"\n===== MOSEI IG SEED {seed} =====", flush=True)

    rows = read_cached_nodes(seed)
    matched = match_metadata(seed, rows)

    model = E.load_model(
        dataset, seed, device
    )

    model.eval()

    # Disable parameter gradients. Only the
    # interpolated word embeddings need gradients.
    model.requires_grad_(False)

    assert not model.training
    assert not any(
        p.requires_grad for p in model.parameters()
    )

    values = {
        m: {
            "concordance": [],
            "top1": []
        }
        for m in METHODS
    }

    direction = []
    completeness = []
    max_error = 0.0
    node_count = 0

    fields = [
        "id", "start", "end", "token_indices",
        "a", "mu", "q", "r", "S",
        "mask_effect", "deletion_effect",
        "ig_signed", "ig_abs",
        "original_prediction",
        "ig_baseline_prediction"
    ]

    tmp = OUT / f"nodes_seed_{seed}.partial.csv"

    with tmp.open("x", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()

        for pos in range(0, len(matched), BATCH):

            group = matched[pos:pos+BATCH]

            attr, pred, base = evaluate_group(
                model, group
            )

            for j, sample in enumerate(group):

                nodes = sample["nodes"]

                max_error = max(
                    max_error,
                    abs(
                        float(pred[j])
                        - sample["base_prediction"]
                    )
                )

                completeness.append(
                    abs(
                        float(attr[j].sum())
                        - float(pred[j] - base[j])
                    )
                )

                for node in nodes:

                    row = dict(node)

                    idx = row["token_indices"]

                    signed = float(
                        attr[j, idx].sum()
                    )

                    node["ig_signed"] = signed
                    node["ig_abs"] = abs(signed)

                    row.update({
                        "token_indices": json.dumps(idx),
                        "ig_signed": signed,
                        "ig_abs": abs(signed),
                        "original_prediction": float(pred[j]),
                        "ig_baseline_prediction": float(base[j])
                    })

                    writer.writerow(row)

                    direction.append([
                        node["mu"],
                        signed,
                        node["deletion_effect"]
                    ])

                    node_count += 1

                if len(nodes) < 2:
                    continue

                truth = [
                    abs(r["deletion_effect"])
                    for r in nodes
                ]

                scores = {
                    "a": [r["a"] for r in nodes],
                    "q": [r["q"] for r in nodes],
                    "r": [r["r"] for r in nodes],
                    "S": [r["S"] for r in nodes],
                    "occlusion": [
                        abs(r["mask_effect"])
                        for r in nodes
                    ],
                    "ig": [r["ig_abs"] for r in nodes]
                }

                for m, score in scores.items():

                    values[m]["concordance"].append(
                        concordance(score, truth)
                    )

                    values[m]["top1"].append(
                        top1_hit(score, truth)
                    )

            f.flush()

            if pos % 200 == 0:

                print(
                    f"seed={seed} | "
                    f"utterances={min(pos+BATCH, len(matched))}"
                    f"/{len(matched)} | "
                    f"nodes={node_count} | "
                    f"max_error={max_error:.3e}",
                    flush=True
                )

    assert node_count == 19093
    assert len(values["a"]["concordance"]) == 3922

    summary = {
        "seed": seed,
        "test_utterances": len(dataset),
        "utterances_with_nodes": len(matched),
        "ranking_utterances": 3922,
        "nodes": node_count,
        "max_reproduction_error": max_error,
        "methods": {},
        "paired_a_vs_ig": {},
        "training": False
    }

    for m in METHODS:

        summary["methods"][m] = {}

        for metric in ["concordance", "top1"]:

            x = np.asarray(
                values[m][metric],
                dtype=float
            )

            summary["methods"][m][metric] = float(
                np.nanmean(x)
            )

            summary["methods"][m][metric+"_n"] = int(
                np.isfinite(x).sum()
            )

    for metric in ["concordance", "top1"]:

        summary["paired_a_vs_ig"][metric] = bootstrap(
            values["a"][metric],
            values["ig"][metric],
            seed
        )

    # Direction comparison on shared nonzero nodes.
    d = np.asarray(direction)

    mask = (
        (np.abs(d[:, 0]) > 1e-8)
        & (np.abs(d[:, 1]) > 1e-8)
        & (np.abs(d[:, 2]) > 1e-8)
    )

    assert mask.any()

    summary["direction_shared"] = {
        "n": int(mask.sum()),
        "mu": float(np.mean(
            np.sign(d[mask, 0]) == np.sign(d[mask, 2])
        )),
        "ig": float(np.mean(
            np.sign(d[mask, 1]) == np.sign(d[mask, 2])
        ))
    }

    summary["ig_completeness_diagnostic"] = {
        "mean_absolute_error": float(
            np.mean(completeness)
        ),
        "median_absolute_error": float(
            np.median(completeness)
        )
    }

    tmp.rename(
        OUT / f"nodes_seed_{seed}.csv"
    )

    with (OUT / f"summary_seed_{seed}.json").open("x") as f:
        json.dump(summary, f, indent=2)

    print(
        json.dumps(summary, indent=2),
        flush=True
    )

    del model, matched, rows
    gc.collect()
    torch.cuda.empty_cache()

    return summary

results = {}

for seed in SEEDS:

    results[str(seed)] = run_seed(seed)

    tmp = OUT / "progress.json.tmp"

    tmp.write_text(
        json.dumps(results, indent=2)
    )

    tmp.replace(OUT / "progress.json")

print("\n===== FINAL MOSEI IG COMPARISON =====")

aggregate = {}

for method in METHODS:

    aggregate[method] = {}

    for metric in ["concordance", "top1"]:

        x = np.asarray([
            results[str(seed)]["methods"][method][metric]
            for seed in SEEDS
        ])

        aggregate[method][metric] = {
            "mean": float(x.mean()),
            "std": float(x.std(ddof=1))
        }

        print(
            f"{method:12s} {metric:12s} "
            f"{x.mean():.6f} +/- {x.std(ddof=1):.6f}",
            flush=True
        )

print("\n===== PAIRED A VS IG =====")

for seed in SEEDS:

    print(
        seed,
        json.dumps(
            results[str(seed)]["paired_a_vs_ig"]
        )
    )

summary = {
    "config": config,
    "per_seed": results,
    "aggregate": aggregate,
    "training": False,
    "model_selection": False
}

(OUT / "mosei_ig_summary.json").write_text(
    json.dumps(summary, indent=2)
)

(OUT / "manifest.json").write_text(
    json.dumps({
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "reference_ig_sha256": hashlib.sha256(
            REFERENCE.read_bytes()
        ).hexdigest(),
        "source_deletion_results": str(SRC),
        "checkpoint_paths": [
            str(E.checkpoint_path(s))
            for s in SEEDS
        ],
        "files": sorted(
            p.name for p in OUT.iterdir()
        )
    }, indent=2)
)

print("SAVED:", OUT)
print("NO TRAINING OR MODEL SELECTION PERFORMED")
