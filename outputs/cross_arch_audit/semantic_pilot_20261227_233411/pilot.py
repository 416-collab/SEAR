import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from sklearn.linear_model import Ridge

PREVIOUS = Path(
    "outputs/cross_arch_audit/"
    "validation_smoke_tail_20261227_232512"
)

old = PREVIOUS / "smoke.py"

assert hashlib.sha256(
    old.read_bytes()
).hexdigest() == (
    "59e1a723e0d94122e29c29ae30677429a"
    "3135bb55ca75c382a83ec60b6b63a1e"
)

summary = json.loads(
    (PREVIOUS / "summary.json").read_text()
)

assert summary["verified_checkpoints"] == 27
assert summary["test_evaluated"] is False

# Reuse verified inference functions without
# rerunning the previous smoke-test loop.

source = old.read_text()
tree = ast.parse(source)

cut = [
    n.lineno
    for n in tree.body
    if isinstance(n, ast.Assign)
    and any(
        isinstance(t, ast.Name)
        and t.id == "previous_file"
        for t in n.targets
    )
]

assert len(cut) == 1

prefix = "\n".join(
    source.splitlines()[:cut[0]-1]
)

exec(
    compile(prefix, str(old), "exec"),
    globals()
)

print("VERIFIED INFERENCE FUNCTIONS: REUSED")

EPS = 1e-8
PILOT_SAMPLES = 2
BATCH = 8

# Original text reliability function.

rp = ROOT / "scripts/build_robust_evidence_cache.py"
rs = rp.read_text()

rn = [
    n for n in ast.parse(rs).body
    if isinstance(n, ast.FunctionDef)
    and n.name == "reliability_from_effects"
]

assert len(rn) == 1

exec(
    ast.get_source_segment(rs, rn[0]),
    globals()
)


def save(path, obj):

    path.write_text(
        json.dumps(
            obj, indent=2, allow_nan=False
        )
    )


def cache_paths(ds):

    if ds == "sims":

        return [
            ROOT / "outputs/chsims_semantic/qvr"
            / f"seed_{s}.pt"
            for s in SEEDS
        ]

    if ds == "mosei":

        return [
            ROOT / "data/evidence/mosei"
            / f"seed_{s}/robust.pt"
            for s in SEEDS
        ]

    return [
        ROOT / "data/evidence/mosi_robust_evidence.pt"
    ]


def geometry(sample):

    return tuple(sorted(
        (
            int(n["start"]),
            int(n["end"]),
            tuple(map(int, n["token_indices"]))
        )
        for n in sample["metadata"]
    ))


def read_cache(ds):

    master = None

    for p in cache_paths(ds):

        assert p.is_file(), p

        print("READING CACHE:", p)

        c = torch.load(
            p,
            map_location="cpu",
            weights_only=False
        )

        rows = c["splits"]["valid"]

        current = {
            str(r["id"]): {
                "nodes": geometry(r),
                "model_text": r.get("model_text")
            }
            for r in rows
        }

        assert len(current) == len(rows)

        if master is None:

            master = current

        else:

            assert master == current, (
                "Semantic geometry differs across seeds"
            )

        del c, rows, current
        gc.collect()

    return master


def encode(tokenizer, text, length):

    enc = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=length,
        return_offsets_mapping=True,
        return_tensors="pt"
    )

    ids = enc["input_ids"]
    mask = enc["attention_mask"]

    types = enc.get(
        "token_type_ids",
        torch.zeros_like(ids)
    )

    t = torch.stack([
        ids[0], mask[0], types[0]
    ]).long()

    return t, enc["offset_mapping"][0].tolist()


def clean_text(x):

    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")

    return str(x)


def build_cohort(ds, dataset, tokenizer):

    cache = read_cache(ds)

    assert len(set(dataset.ids)) == len(dataset)

    assert set(cache) == set(dataset.ids)

    accepted = []
    excluded = Counter()

    for i, sid in enumerate(dataset.ids):

        row = cache[sid]
        nodes = row["nodes"]

        text = (
            str(row["model_text"])
            if ds == "sims"
            else clean_text(dataset.raw_text[i])
        )

        stored = dataset[i]["text_bert"]

        t, offsets = encode(
            tokenizer,
            text,
            stored.shape[-1]
        )

        if not torch.equal(t, stored):

            excluded["tokenization_mismatch"] += 1
            continue

        if not nodes:

            excluded["no_nodes"] += 1
            continue

        valid = True

        for start, end, tokens in nodes:

            expected = tuple(
                j for j, (a, b) in enumerate(offsets)
                if b > a
                and b > start
                and a < end
                and int(stored[1, j]) == 1
            )

            if not (
                0 <= start < end <= len(text)
                and len(tokens) > 0
                and tokens == expected
                and all(
                    int(stored[0, j])
                    not in tokenizer.all_special_ids
                    for j in tokens
                )
            ):
                valid = False
                break

        if not valid:

            excluded["invalid_node_alignment"] += 1
            continue

        flat = [
            t for _, _, tokens in nodes
            for t in tokens
        ]

        coalition_ok = (
            2 <= len(nodes) <= 8
            and len(flat) == len(set(flat))
        )

        accepted.append({
            "index": i,
            "id": sid,
            "text": text,
            "nodes": nodes,
            "coalition_eligible": coalition_ok
        })

    eligible = [
        r for r in accepted
        if r["coalition_eligible"]
    ]

    report = {
        "dataset": ds,
        "validation_samples": len(dataset),
        "aligned_samples": len(accepted),
        "ranking_samples": sum(
            len(r["nodes"]) >= 2
            for r in accepted
        ),
        "coalition_eligible": len(eligible),
        "excluded": dict(excluded)
    }

    print("COHORT:", json.dumps(report))

    save(
        OUT / f"{ds}_validation_cohort.json",
        {
            "report": report,
            "samples": accepted
        }
    )

    assert len(eligible) >= PILOT_SAMPLES

    # Fixed selection, independent of predictions.

    positions = np.linspace(
        0, len(eligible)-1,
        PILOT_SAMPLES,
        dtype=int
    )

    return [
        eligible[j] for j in positions
    ]


def gamescores(p, n):

    p = np.asarray(p, dtype=float)

    assert p.shape == (2**n,)
    assert np.isfinite(p).all()

    masks = np.arange(2**n)
    X = (
        (masks[:, None] >> np.arange(n)) & 1
    ).astype(float)

    counts = X.sum(axis=1).astype(int)

    shap = np.zeros(n)

    for i in range(n):

        absent = masks[
            (masks & (1 << i)) == 0
        ]

        weights = np.array([
            1 / (
                n * math.comb(
                    n-1, int(counts[k])
                )
            )
            for k in absent
        ])

        shap[i] = np.sum(
            weights * (
                p[absent | (1 << i)]
                - p[absent]
            )
        )

    assert abs(
        shap.sum() - (p[-1] - p[0])
    ) < 1e-8

    dist = 100 * (
        1 - np.sqrt(counts/n)
    )

    w = np.exp(
        -dist**2 / (2 * 25.0**2)
    )

    lime = Ridge(
        alpha=1.0,
        fit_intercept=True
    ).fit(
        X, p, sample_weight=w
    ).coef_

    assert np.isfinite(lime).all()

    return shap, lime


def ranking(score, truth):

    s = np.asarray(score, dtype=float)
    d = np.asarray(truth, dtype=float)

    assert s.shape == d.shape
    assert np.isfinite(s).all()
    assert np.isfinite(d).all()

    hits = []

    for i in range(len(d)):
        for j in range(i+1, len(d)):

            dy = d[i] - d[j]
            dx = s[i] - s[j]

            if abs(dy) <= EPS:
                continue

            hits.append(
                0.5 if abs(dx) <= EPS
                else float(dx*dy > 0)
            )

    if not hits:

        return {
            "concordance": None,
            "top1": None
        }

    top_s = s >= s.max() - EPS
    top_d = d >= d.max() - EPS

    return {
        "concordance": float(np.mean(hits)),
        "top1": float(
            (top_s & top_d).sum()
            / top_s.sum()
        )
    }


assert ranking([2,1], [2,1])["concordance"] == 1
assert ranking([1,2], [2,1])["concordance"] == 0
assert ranking([1,1], [2,1])["top1"] == 0.5
assert ranking([1,1], [2,1])["concordance"] == 0.5
assert ranking([2,1], [1,1])["top1"] is None

shap, lime = gamescores(
    [0., 2., 3., 5.], 2
)

assert np.allclose(shap, [2.,3.])

print("RANKING AND COALITION UNIT TESTS: PASS")


def text_pilot(name, ds, model, item, row, tokenizer):

    t = item["text_bert"].long()
    n = len(row["nodes"])

    def predict_text(variants):

        pred = []

        for chunk in torch.stack(variants).split(BATCH):

            pred.extend(
                evaluate_variants(
                    name, model, item,
                    "text", chunk, None
                ).tolist()
            )

        return np.asarray(pred)

    # Single-span SEAR operators and
    # independent character-span deletion.

    variants = [t]

    for start, end, tokens in row["nodes"]:

        tokens = list(tokens)

        mask = t.clone()
        unk = t.clone()
        drop = t.clone()

        mask[0, tokens] = tokenizer.mask_token_id
        unk[0, tokens] = tokenizer.unk_token_id

        drop[1, tokens] = 0

        if ds != "sims":
            drop[0, tokens] = tokenizer.pad_token_id

        text = row["text"]

        if ds == "sims":

            deleted = text[:start] + text[end:]

        else:

            deleted = re.sub(
                r"\s+", " ",
                text[:start] + " " + text[end:]
            ).strip()

        deleted_t, _ = encode(
            tokenizer,
            deleted,
            t.shape[-1]
        )

        variants.extend([
            mask, unk, drop, deleted_t
        ])

    y = predict_text(variants)
    original = float(y[0])

    effects = (
        original - y[1:].reshape(n,4)
    )

    e = effects[:, :3]
    truth = np.abs(effects[:,3])

    a = np.median(np.abs(e), axis=1)
    mu = np.median(e, axis=1)

    r = [
        reliability_from_effects(z)
        for z in e
    ]

    # Complete MASK-based coalition game.

    coalitions = []

    for subset in range(2**n):

        v = t.clone()

        for j, (_, _, tokens) in enumerate(row["nodes"]):

            if not subset & (1 << j):

                v[0, list(tokens)] = (
                    tokenizer.mask_token_id
                )

        coalitions.append(v)

    p = predict_text(coalitions)

    assert abs(p[-1] - original) <= TOL

    for j in range(n):

        masked = p[(2**n-1) ^ (1 << j)]

        assert abs(
            original - masked - e[j,0]
        ) <= TOL

    shap, lime = gamescores(p, n)

    scores = {
        "a": a.tolist(),
        "occlusion": np.abs(e[:,0]).tolist(),
        "shapley": np.abs(shap).tolist(),
        "lime": np.abs(lime).tolist(),
        "r": r
    }

    return {
        "id": row["id"],
        "nodes": row["nodes"],
        "prediction": original,
        "operator_effects": e.tolist(),
        "deletion_effect": effects[:,3].tolist(),
        "mu": mu.tolist(),
        "scores": scores,
        "coalition_predictions": p.tolist(),
        "metrics": {
            k: ranking(v, truth)
            for k,v in scores.items()
        }
    }


results = []

for ds, path in FILES.items():

    print("\n===== VALIDATION DATASET:", ds, "=====")

    dataset = MMSAPickleDataset(path, "valid")

    cfg = R["settings_for"]("self_mm", ds)

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["pretrained"],
        local_files_only=True
    )

    selected = build_cohort(
        ds, dataset, tokenizer
    )

    print(
        "FIXED PILOT IDS:",
        [r["id"] for r in selected]
    )

    for name in MODELS:

        for seed in SEEDS:

            print(
                "\nSEMANTIC PILOT:",
                name, ds, seed
            )

            model, ck_hash = load_model(
                name, ds, seed, dataset
            )

            rows = [
                text_pilot(
                    name, ds, model,
                    dataset[r["index"]],
                    r, tokenizer
                )
                for r in selected
            ]

            rec = {
                "model": name,
                "dataset": ds,
                "seed": seed,
                "checkpoint_sha256": ck_hash,
                "split": "valid",
                "samples": rows,
                "status": "PASS"
            }

            with (OUT / "pilot_results.jsonl").open("a") as f:

                f.write(
                    json.dumps(
                        rec, allow_nan=False
                    ) + "\n"
                )

            results.append({
                "model": name,
                "dataset": ds,
                "seed": seed,
                "status": "PASS"
            })

            print(
                "SEMANTIC PILOT PASS:",
                len(results), "/27"
            )

            del model
            gc.collect()
            torch.cuda.empty_cache()

    del dataset, tokenizer
    gc.collect()

assert len(results) == 27

save(
    OUT / "summary.json",
    {
        "status": "COMPLETE",
        "verified_checkpoints": len(results),
        "pilot_samples_per_checkpoint": PILOT_SAMPLES,
        "split": "valid",
        "protocol_frozen": False,
        "training": False,
        "test_evaluated": False,
        "results": results
    }
)

print("\n===== SEMANTIC VALIDATION COMPLETE =====")
print("SEMANTIC SPAN ALIGNMENT: PASS")
print("TEXT PHYSICAL DELETION: PASS")
print("SEAR OPERATORS: PASS")
print("OCCLUSION: PASS")
print("EXACT SHAPLEY: PASS")
print("LIME: PASS")
print("NO TRAINING")
print("NO TEST EVALUATION")
print("SAVED:", OUT)

