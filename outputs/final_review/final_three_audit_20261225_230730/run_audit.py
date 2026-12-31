import csv
import gc
import json
from pathlib import Path
from collections import defaultdict, deque

import numpy as np
import torch
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
BASE = Path("outputs/final_review")
SEEDS = [1, 12, 42, 111, 2026]

MOSEI = BASE / "mosei_pack_20261225_200540"
IG = BASE / "mosei_ig_20261225_194633"

CH = BASE / "chsims_unbiased_20261224_172945"

def load(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

def save(name, obj):
    (OUT / name).write_text(
        json.dumps(
            obj, indent=2, allow_nan=False
        )
    )

def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def stats(x):
    x = np.asarray(x, dtype=float)
    assert len(x) and np.isfinite(x).all()
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "std": float(x.std(ddof=1)) if len(x)>1 else 0.0
    }

print("===== 1. AUDIO / VISUAL CONTRIBUTIONS =====")

modality = {}

ch_modality = (
    BASE / "chsims_modality_20261224_174736"
    / "modality_summary.json"
)

if ch_modality.is_file():
    modality["chsims_existing_modality"] = json.loads(
        ch_modality.read_text()
    )

modality["mosei_segment_evidence"] = {}

for seed in SEEDS:

    path = Path(
        f"data/evidence/mosei/seed_{seed}/av.pt"
    )

    assert path.is_file(), path

    cache = load(path)
    samples = cache["splits"]["test"]

    result = {}

    for m in ["audio", "vision"]:

        nodes = [
            node
            for s in samples
            for node in s[m+"_nodes"]
        ]

        a = [
            float(n["robust_absolute_effect"])
            for n in nodes
        ]

        r = [
            float(n["r"])
            for n in nodes
        ]

        result[m] = {
            "absolute_effect": stats(a),
            "reliability": stats(r),
            "fraction_effect_ge_001": float(
                np.mean(np.asarray(a) >= 0.01)
            )
        }

    modality["mosei_segment_evidence"][str(seed)] = result

    print(seed, json.dumps(result), flush=True)

    del cache, samples, nodes
    gc.collect()

modality["limitation"] = (
    "Segment perturbation evidence is not "
    "text-only versus TAV text attribution."
)

save("modality_audit.json", modality)

print("\n===== 2. TOP-1 / TOP-2 INTERACTIONS =====")

interaction = {}

for seed in SEEDS:

    rows = defaultdict(list)

    for r in read_rows(
        IG / f"nodes_seed_{seed}.csv"
    ):
        rows[str(r["id"])].append(r)

    records = []

    path = MOSEI / f"coalitions_seed_{seed}.jsonl"

    with path.open() as f:

        for line in f:

            rec = json.loads(line)
            sid = str(rec["id"])
            ns = rows[sid]

            tokens = [
                json.loads(r["token_indices"])
                for r in ns
            ]

            assert tokens == rec["tokens"]

            n = len(ns)

            p = np.asarray(
                rec["predictions"],
                dtype=float
            )

            assert len(p) == 2**n

            order = np.argsort(
                -np.asarray(
                    [float(r["a"]) for r in ns]
                ),
                kind="stable"
            )

            i, j = map(int, order[:2])

            full = 2**n - 1

            di = p[full] - p[full ^ (1 << i)]
            dj = p[full] - p[full ^ (1 << j)]

            joint = p[full] - p[
                full ^ (1 << i) ^ (1 << j)
            ]

            additive = di + dj

            records.append({
                "id": sid,
                "top1_index": i,
                "top2_index": j,
                "single_1": float(di),
                "single_2": float(dj),
                "joint_mask_effect": float(joint),
                "additive_effect": float(additive),
                "interaction": float(joint-additive)
            })

    assert len(records) == 3588

    x = np.asarray([
        r["interaction"] for r in records
    ])

    interaction[str(seed)] = {
        "utterances": len(records),
        "signed_interaction": stats(x),
        "absolute_nonadditivity": stats(abs(x)),
        "fraction_abs_interaction_ge_001": float(
            np.mean(abs(x) >= 0.01)
        ),
        "fraction_abs_interaction_ge_005": float(
            np.mean(abs(x) >= 0.05)
        )
    }

    save(
        f"top2_mask_interaction_seed_{seed}.json",
        records
    )

    print(
        seed,
        json.dumps(interaction[str(seed)]),
        flush=True
    )

save("mosei_top2_mask_interaction.json", {
    "per_seed": interaction,
    "coverage_of_ranking_cohort": 3588/3922,
    "ranking": "raw attribution a",
    "operator": "joint MASK, not physical deletion"
})

print("\n===== 3. ROBUSTNESS AUDIT =====")

def extract(cache, split):

    result = []

    for sample in cache["splits"][split]:

        sid = str(sample["id"])

        for j, node in enumerate(sample["metadata"]):

            drop_key = (
                "drop_effect"
                if "drop_effect" in node
                else "attention_drop_effect"
            )

            effects = np.asarray([
                float(node["mask_effect"]),
                float(node["unk_effect"]),
                float(node[drop_key])
            ])

            a = float(node["robust_absolute_effect"])
            mu = float(node["robust_effect"])

            assert np.isclose(
                a, np.median(abs(effects)), atol=1e-6
            )

            assert np.isclose(
                mu, np.median(effects), atol=1e-6
            )

            dispersion = np.median(
                abs(effects-np.median(effects))
            )

            stability = np.exp(
                -dispersion/(a+0.05)
            )

            def reliability(epsilon):

                active = abs(effects) >= epsilon

                return float(
                    abs(np.sum(
                        np.sign(effects)*active
                    ))/len(effects)*stability
                )

            r01 = reliability(0.01)
            r05 = reliability(0.05)

            assert np.isclose(
                r01,
                float(sample["r"][j]),
                atol=2e-6
            ), (split, sid, j)

            result.append({
                "id": sid,
                "start": int(node["start"]),
                "end": int(node["end"]),
                "a": a,
                "mu": mu,
                "r01": r01,
                "r05": r05
            })

    return result

def robustness(dataset, seed, path, csv_path):

    cache = load(path)

    tau = float(cache["tau"])
    assert tau > 0

    train = extract(cache, "train")
    test = extract(cache, "test")

    n_total = len(cache["splits"]["test"])

    lookup = defaultdict(deque)

    for r in test:

        key = (
            r["id"], r["start"], r["end"]
        )

        lookup[key].append(r)

    matched = []

    for row in read_rows(csv_path):

        key = (
            str(row["id"]),
            int(row["start"]),
            int(row["end"])
        )

        assert lookup[key], key

        r = lookup[key].popleft()

        assert np.isclose(
            r["mu"], float(row["mu"]), atol=2e-6
        )

        assert np.isclose(
            r["r01"], float(row["r"]), atol=2e-6
        )

        r["deletion"] = float(row["deletion_effect"])

        matched.append(r)

    d = np.asarray([
        [
            r["a"], r["r01"], r["r05"],
            r["mu"], r["deletion"]
        ]
        for r in matched
    ])

    valid = (
        (abs(d[:,3]) > 1e-8)
        & (abs(d[:,4]) > 1e-8)
    )

    x = d[valid]

    agree = (
        np.sign(x[:,3]) == np.sign(x[:,4])
    )

    tr = np.asarray([
        [r["a"], r["r01"], r["r05"]]
        for r in train
    ])

    cuts = np.quantile(
        tr[:,0], [1/3, 2/3]
    )

    tr_strata = np.searchsorted(
        cuts, tr[:,0], side="right"
    )

    te_strata = np.searchsorted(
        cuts, x[:,0], side="right"
    )

    sensitivity = {}

    for name, col in [
        ("epsilon_001",1),
        ("epsilon_005",2)
    ]:

        report = {
            "nonzero_r_fraction": float(
                np.mean(d[:,col] > 0)
            ),
            "mean_r": float(d[:,col].mean()),
            "risk_coverage": {},
            "conditional_direction": {}
        }

        order = np.argsort(
            -x[:,col], kind="stable"
        )

        for coverage in [1,.8,.6,.4,.2]:

            k = int(np.ceil(coverage*len(x)))

            agreement = float(
                agree[order[:k]].mean()
            )

            report["risk_coverage"][str(coverage)] = {
                "n": k,
                "direction_agreement": agreement,
                "risk": 1-agreement
            }

        for j, label in enumerate(
            ["low_a","medium_a","high_a"]
        ):

            threshold = float(np.median(
                tr[tr_strata==j,col]
            ))

            report["conditional_direction"][label] = {
                "train_r_median": threshold
            }

            for group, m in [
                ("low_r", x[:,col] <= threshold),
                ("high_r", x[:,col] > threshold)
            ]:

                m = m & (te_strata == j)

                report["conditional_direction"][label][group] = {
                    "n": int(m.sum()),
                    "agreement": (
                        float(agree[m].mean())
                        if m.any() else None
                    )
                }

        sensitivity[name] = report

    groups = defaultdict(list)

    for r in matched:
        groups[r["id"]].append(r["a"])

    tau_report = {}

    for multiplier in [0.5,1.0,2.0]:

        changed = 0
        n = 0

        for values in groups.values():

            if len(values) < 2:
                continue

            a = np.asarray(values)

            q = 1-np.exp(
                -a.astype(np.float32)
                / np.float32(tau*multiplier)
            )

            changed += int(
                not np.array_equal(
                    rankdata(a),rankdata(q)
                )
            )

            n += 1

        tau_report[str(multiplier)] = {
            "tau": tau*multiplier,
            "ranking_groups": n,
            "q_rank_changes_due_to_numerics": changed,
            "primary_a_changed": False
        }

    result = {
        "dataset": dataset,
        "seed": seed,
        "train_nodes": len(train),
        "cached_test_nodes": len(test),
        "matched_deletion_nodes": len(matched),
        "direction_evaluable_nodes": int(valid.sum()),
        "total_test_utterances": n_total,
        "utterances_with_matched_nodes": len(groups),
        "ranking_utterances": sum(
            len(v)>=2 for v in groups.values()
        ),
        "ranking_coverage": sum(
            len(v)>=2 for v in groups.values()
        )/n_total,
        "threshold_sensitivity": sensitivity,
        "tau_sanity_check": tau_report
    }

    del cache, train, test
    gc.collect()

    return result

results = {}

for dataset, seeds in [
    ("chsims",[1,42,2026]),
    ("mosei",SEEDS)
]:

    results[dataset] = {}

    for seed in seeds:

        if dataset == "chsims":

            path = Path(
                f"outputs/chsims_semantic/qvr/seed_{seed}.pt"
            )

            csv_path = CH / f"nodes_seed_{seed}.csv"

        else:

            path = Path(
                f"data/evidence/mosei/seed_{seed}/robust.pt"
            )

            csv_path = IG / f"nodes_seed_{seed}.csv"

        assert path.is_file(), path
        assert csv_path.is_file(), csv_path

        result = robustness(
            dataset, seed, path, csv_path
        )

        results[dataset][str(seed)] = result

        save(
            f"robustness_{dataset}_seed_{seed}.json",
            result
        )

        print(
            dataset, seed, json.dumps(result),
            flush=True
        )

save("robustness_summary.json", results)

print("\n===== EXISTING CACHE INVENTORY =====")

inventory = []

for p in BASE.rglob("*"):

    if not p.is_file():
        continue

    if OUT in p.parents:
        continue

    name = str(p).lower()

    if any(k in name for k in [
        "modality",
        "interaction",
        "text_only",
        "text-only",
        "joint_deletion"
    ]):

        inventory.append(str(p))

        print(p, flush=True)

save("existing_cache_inventory.json", inventory)

print("\n===== CPU CACHE AUDIT COMPLETE =====")
print("SAVED:", OUT)
print("NO MODEL TRAINING OR GPU INFERENCE")

