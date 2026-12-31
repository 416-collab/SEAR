import ast
import json
import hashlib
from pathlib import Path

PREV = Path(
    "outputs/cross_arch_audit/"
    "semantic_pilot_20261227_233411"
)

meta = json.loads(
    (PREV / "summary.json").read_text()
)

assert meta["status"] == "COMPLETE"
assert meta["verified_checkpoints"] == 27
assert meta["test_evaluated"] is False

source = (PREV / "pilot.py").read_text()

tree = ast.parse(source)

cuts = [
    n.lineno
    for n in tree.body
    if isinstance(n, ast.Assign)
    and any(
        isinstance(t, ast.Name)
        and t.id == "results"
        for t in n.targets
    )
]

assert len(cuts) == 1

exec(
    compile(
        "\n".join(source.splitlines()[:cuts[0]-1]),
        str(PREV / "pilot.py"),
        "exec"
    ),
    globals()
)

print("VERIFIED FUNCTIONS: REUSED")

STEPS = 64
COARSE = 16

old_records = [
    json.loads(line)
    for line in (
        PREV / "pilot_results.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

assert len(old_records) == 27

previous = {
    (r["model"], r["dataset"], r["seed"]): r
    for r in old_records
}

assert len(previous) == 27

print("SEMANTIC PILOT RECORDS: REUSED")


def forward_raw(name, model, t, a, v, al, vl):

    if name == "b0":
        y = model(t.long(), a, v, al, vl)

    elif name == "self_mm":
        y = model(
            t.float(), (a, al), (v, vl)
        )["M"]

    else:
        y = model(t.float(), a, v)

    return y.reshape(-1)


def ig(name, model, item, modality, expected):

    t = item["text_bert"].unsqueeze(0).to(DEVICE)
    a = item["audio"].unsqueeze(0).to(DEVICE)
    v = item["vision"].unsqueeze(0).to(DEVICE)

    al = item["audio_length"].reshape(1)
    vl = item["vision_length"].reshape(1)

    embedding = None

    if modality == "text":

        candidates = [
            m for k, m in model.named_modules()
            if k.endswith("word_embeddings")
            and isinstance(m, torch.nn.Embedding)
        ]

        assert len(candidates) == 1

        embedding = candidates[0]

        original = embedding(
            t[:, 0, :].long()
        ).detach()

        baseline = torch.zeros_like(original)

    elif modality == "audio":

        original = a.detach().clone()
        baseline = original.clone()
        baseline[:, :int(al.item())] = 0

    else:

        original = v.detach().clone()
        baseline = original.clone()
        baseline[:, :int(vl.item())] = 0

    delta = original - baseline

    sums = {
        COARSE: torch.zeros_like(
            delta, dtype=torch.float64
        ),
        STEPS: torch.zeros_like(
            delta, dtype=torch.float64
        )
    }

    endpoints = {}

    # cuDNN RNN backward in eval mode is unsupported
    # on some versions. Keep eval mode and disable
    # cuDNN only inside the gradient calculation.

    with torch.enable_grad(), \
         torch.backends.cudnn.flags(enabled=False):

        for j in range(STEPS + 1):

            alpha = j / STEPS

            z = (
                baseline + alpha * delta
            ).detach().requires_grad_(True)

            handle = None
            calls = []

            if modality == "text":

                def hook(module, inputs, output):
                    calls.append(1)
                    assert output.shape == z.shape
                    return z

                handle = embedding.register_forward_hook(
                    hook
                )

            try:

                y = forward_raw(
                    name, model, t,
                    z if modality == "audio" else a,
                    z if modality == "vision" else v,
                    al, vl
                )

                assert y.numel() == 1
                assert torch.isfinite(y).all()

                if modality == "text":
                    assert len(calls) == 1

                g = torch.autograd.grad(
                    y.sum(), z,
                    retain_graph=False,
                    create_graph=False
                )[0]

                assert torch.isfinite(g).all()

                g = g.detach().double()

                weight = (
                    0.5 if j in [0, STEPS]
                    else 1.0
                )

                sums[STEPS] += weight * g

                if j % (STEPS // COARSE) == 0:
                    sums[COARSE] += weight * g

                if j in [0, STEPS]:
                    endpoints[j] = float(
                        y.detach().item()
                    )

            finally:

                if handle is not None:
                    handle.remove()

    assert abs(
        endpoints[STEPS] - expected
    ) <= TOL, "IG endpoint mismatch"

    change = endpoints[STEPS] - endpoints[0]

    result = {}
    attrs = {}

    for n in [COARSE, STEPS]:

        attr = (
            delta.double() * sums[n] / n
        ).detach().cpu().numpy()[0]

        assert np.isfinite(attr).all()

        total = float(attr.sum())
        residual = abs(total - change)

        attrs[n] = attr

        result[str(n)] = {
            "attribution_sum": total,
            "prediction_change": change,
            "absolute_residual": residual,
            "relative_residual": (
                residual / abs(change)
                if abs(change) >= 0.005
                else None
            )
        }

    result["baseline_prediction"] = endpoints[0]
    result["original_prediction"] = endpoints[STEPS]

    result["integration_difference_l1"] = float(
        np.abs(
            attrs[STEPS] - attrs[COARSE]
        ).sum()
    )

    return attrs[STEPS], result


def av_compare(name, model, item, mod, original):

    x = item[mod]
    length = int(item[mod + "_length"].item())

    segments = segments_fn(length, 4)

    if len(segments) < 2:

        return {
            "status": "NOT_ELIGIBLE",
            "reason": "fewer_than_two_segments"
        }

    rows = av_smoke(
        name, model, item, mod, original
    )

    assert len(rows) == len(segments)

    n = len(segments)

    variants = []

    for subset in range(2**n):

        z = x.clone()

        for j, (_, start, end) in enumerate(segments):

            if not subset & (1 << j):
                z[start:end] = 0

        assert torch.equal(
            z[length:], x[length:]
        )

        variants.append(z)

    p = []

    for chunk in torch.stack(variants).split(8):

        lens = torch.full(
            (len(chunk),),
            length, dtype=torch.long
        )

        p.extend(
            evaluate_variants(
                name, model, item,
                mod, chunk, lens
            ).tolist()
        )

    p = np.asarray(p)

    assert abs(p[-1] - original) <= TOL

    shap, lime = gamescores(p, n)

    occlusion = [
        abs(original - p[(2**n-1) ^ (1 << j)])
        for j in range(n)
    ]

    attr, diagnostic = ig(
        name, model, item, mod, original
    )

    assert abs(
        diagnostic["baseline_prediction"] - p[0]
    ) <= TOL

    ig_scores = [
        abs(float(attr[start:end].sum()))
        for _, start, end in segments
    ]

    truth = [
        abs(r["deletion_effect"])
        for r in rows
    ]

    scores = {
        "a": [r["a"] for r in rows],
        "r": [r["r"] for r in rows],
        "occlusion": occlusion,
        "shapley": np.abs(shap).tolist(),
        "lime": np.abs(lime).tolist(),
        "ig64": ig_scores
    }

    return {
        "status": "PASS",
        "segments": rows,
        "scores": scores,
        "ig_diagnostics": diagnostic,
        "coalition_predictions": p.tolist(),
        "metrics": {
            k: ranking(s, truth)
            for k, s in scores.items()
        }
    }


def tail_sensitivity(name, model, dataset, indices):

    effects = []

    for offset in range(0, len(indices), 8):

        selected = indices[offset:offset+8]

        items = [dataset[i] for i in selected]

        t = torch.stack(
            [x["text_bert"] for x in items]
        )

        a = torch.stack(
            [x["audio"] for x in items]
        )

        v = torch.stack(
            [x["vision"] for x in items]
        )

        al = torch.stack(
            [x["audio_length"].reshape(())
             for x in items]
        )

        vl = torch.stack(
            [x["vision_length"].reshape(())
             for x in items]
        )

        clean = v.clone()

        for j, length in enumerate(vl):
            clean[j, int(length.item()):] = 0

        y0 = predict(
            name, model, t, a, v, al, vl
        )

        y1 = predict(
            name, model, t, a, clean, al, vl
        )

        for item, d in zip(items, y0-y1):

            effects.append({
                "id": item["id"],
                "effect": float(d)
            })

    values = np.array(
        [x["effect"] for x in effects]
    )

    assert np.isfinite(values).all()

    return {
        "n": len(values),
        "mean_abs_effect": float(
            np.abs(values).mean()
        ),
        "median_abs_effect": float(
            np.median(np.abs(values))
        ),
        "max_abs_effect": float(
            np.abs(values).max()
        ),
        "fraction_ge_005": float(
            np.mean(np.abs(values) >= 0.005)
        ),
        "fraction_ge_01": float(
            np.mean(np.abs(values) >= 0.01)
        ),
        "effects": effects
    }


results = []

for ds, path in FILES.items():

    print("\n===== VALIDATION:", ds, "=====")

    dataset = MMSAPickleDataset(path, "valid")

    index_by_id = {
        sid: i for i, sid in enumerate(dataset.ids)
    }

    assert len(index_by_id) == len(dataset)

    affected = []

    if ds == "mosei":

        for i in range(len(dataset)):

            length = int(dataset.vision_lengths[i])

            if np.count_nonzero(
                dataset.vision[i, length:]
            ):
                affected.append(i)

        assert len(affected) == 350

        print("NONZERO VISUAL TAILS:", len(affected))

    for name in MODELS:

        for seed in SEEDS:

            print(
                "\nIG/A-V PILOT:",
                name, ds, seed
            )

            old = previous[(name, ds, seed)]

            assert old["split"] == "valid"
            assert old["status"] == "PASS"

            model, ck_hash = load_model(
                name, ds, seed, dataset
            )

            assert ck_hash == old["checkpoint_sha256"]

            rec = {
                "model": name,
                "dataset": ds,
                "seed": seed,
                "checkpoint_sha256": ck_hash,
                "samples": []
            }

            for row in old["samples"]:

                item = dataset[index_by_id[row["id"]]]

                original = row["prediction"]

                print("SAMPLE:", row["id"])

                attr, diagnostics = ig(
                    name, model, item,
                    "text", original
                )

                ig_scores = [
                    abs(float(attr[list(tokens)].sum()))
                    for _, _, tokens in row["nodes"]
                ]

                text = {
                    "ig_scores": ig_scores,
                    "ig_diagnostics": diagnostics,
                    "metrics": ranking(
                        ig_scores,
                        np.abs(row["deletion_effect"])
                    )
                }

                audio = av_compare(
                    name, model, item,
                    "audio", original
                )

                vision = av_compare(
                    name, model, item,
                    "vision", original
                )

                rec["samples"].append({
                    "id": row["id"],
                    "text": text,
                    "audio": audio,
                    "vision": vision
                })

                print(
                    "TEXT IG RESIDUALS:",
                    json.dumps(diagnostics)
                )

                for mod, r in [
                    ("audio", audio),
                    ("vision", vision)
                ]:

                    print(
                        mod, r["status"],
                        json.dumps(
                            r.get("ig_diagnostics")
                        )
                    )

            if ds == "mosei":

                print("FULL TAIL SENSITIVITY")

                tail = tail_sensitivity(
                    name, model, dataset, affected
                )

                rec["tail_sensitivity"] = tail

                print(
                    "TAIL SUMMARY:",
                    json.dumps({
                        k:v for k,v in tail.items()
                        if k != "effects"
                    })
                )

            rec["status"] = "PASS"

            with (
                OUT / "ig_av_results.jsonl"
            ).open("a") as f:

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
                "TECHNICAL CHECKS COMPLETE:",
                len(results), "/27"
            )

            del model
            gc.collect()
            torch.cuda.empty_cache()

    del dataset
    gc.collect()

assert len(results) == 27

save(
    OUT / "summary.json",
    {
        "status": "COMPLETE",
        "verified_checkpoints": len(results),
        "ig_intervals": [16, 64],
        "ig_integration": "trapezoidal",
        "split": "valid",
        "training": False,
        "test_evaluated": False,
        "protocol_frozen": False,
        "results": results
    }
)

print("\n===== VALIDATION PILOT COMPLETE =====")
print("IG GRADIENT COMPATIBILITY: PASS")
print("IG ENDPOINT REPRODUCTION: PASS")
print("IG CONVERGENCE: REVIEW RESIDUALS")
print("A/V BASELINE PILOT: COMPLETE")
print("MOSEI TAIL DIAGNOSTICS: COMPLETE")
print("NO TRAINING")
print("NO TEST EVALUATION")
print("SAVED:", OUT)

