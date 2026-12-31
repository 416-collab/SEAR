import ast
import json
import hashlib
from pathlib import Path

IG_DIR = Path(
    "outputs/cross_arch_audit/"
    "ig_av_pilot_20261228_003645"
)

ig_meta = json.loads(
    (IG_DIR / "summary.json").read_text()
)

assert ig_meta["status"] == "COMPLETE"
assert ig_meta["verified_checkpoints"] == 27
assert ig_meta["test_evaluated"] is False

ig_src = (IG_DIR / "pilot.py").read_text()

cuts = [
    n.lineno
    for n in ast.parse(ig_src).body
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
        "\n".join(
            ig_src.splitlines()[:cuts[0]-1]
        ),
        str(IG_DIR / "pilot.py"),
        "exec"
    ),
    globals()
)

print("EXISTING VERIFIED FUNCTIONS: REUSED")

ig_records = {}

for line in (
    IG_DIR / "ig_av_results.jsonl"
).read_text().splitlines():

    if not line.strip():
        continue

    r = json.loads(line)

    key = (
        r["model"], r["dataset"], r["seed"]
    )

    assert key not in ig_records
    assert r["status"] == "PASS"

    ig_records[key] = r

assert len(ig_records) == 27

ORDERS = [64, 128, 256, 512]
GRAD_BATCH = 4

RULES = {
    "completeness_atol": 0.001,
    "completeness_rtol": 0.05,
    "node_stability_atol": 0.0001,
    "node_stability_rtol": 0.05
}

QUAD = {
    n: np.polynomial.legendre.leggauss(n)
    for n in ORDERS
}

save(
    OUT / "refinement_settings.json",
    {
        "orders": ORDERS,
        "rules": RULES,
        "integration": "gauss_legendre_alpha_u_squared",
        "source_sha256": hashlib.sha256(
            ig_src.encode()
        ).hexdigest(),
        "split": "valid",
        "test_evaluated": False
    }
)


def refined_ig(
    name, model, item,
    mod, groups, old_diag
):

    t = item["text_bert"]
    a = item["audio"]
    v = item["vision"]

    al = item["audio_length"].reshape(1)
    vl = item["vision_length"].reshape(1)

    embedding = None

    if mod == "text":

        candidates = [
            m for k, m in model.named_modules()
            if k.endswith("word_embeddings")
            and isinstance(m, torch.nn.Embedding)
        ]

        assert len(candidates) == 1

        embedding = candidates[0]

        original = embedding(
            t[0].unsqueeze(0).long().to(DEVICE)
        )[0].detach()

        baseline = torch.zeros_like(original)

    elif mod == "audio":

        original = a.to(DEVICE).detach()
        baseline = original.clone()
        baseline[:int(al.item())] = 0

    else:

        original = v.to(DEVICE).detach()
        baseline = original.clone()
        baseline[:int(vl.item())] = 0

    delta = original - baseline

    def gradients(alphas):

        n = len(alphas)

        alpha = torch.as_tensor(
            alphas,
            dtype=delta.dtype,
            device=DEVICE
        ).reshape(
            n, *([1] * delta.ndim)
        )

        with torch.enable_grad(), \
             torch.backends.cudnn.flags(enabled=False):

            z = (
                baseline.unsqueeze(0)
                + alpha * delta.unsqueeze(0)
            ).detach().requires_grad_(True)

            tb = repeat(t, n).to(DEVICE)
            ab = repeat(a, n).to(DEVICE)
            vb = repeat(v, n).to(DEVICE)

            handle = None
            calls = []

            if mod == "text":

                def hook(module, inputs, output):
                    calls.append(1)
                    assert output.shape == z.shape
                    return z

                handle = embedding.register_forward_hook(
                    hook
                )

            try:

                y = forward_raw(
                    name, model,
                    tb,
                    z if mod == "audio" else ab,
                    z if mod == "vision" else vb,
                    al.repeat(n),
                    vl.repeat(n)
                )

                assert y.numel() == n
                assert torch.isfinite(y).all()

                if mod == "text":
                    assert len(calls) == 1

                g = torch.autograd.grad(
                    y.sum(), z
                )[0]

                assert torch.isfinite(g).all()

                return (
                    y.detach().double().cpu().numpy(),
                    g.detach().double()
                )

            finally:

                if handle is not None:
                    handle.remove()

    # Confirm original and baseline endpoints.

    y0, _ = gradients([0.0])
    y1, _ = gradients([1.0])

    assert abs(
        y0[0] - old_diag["baseline_prediction"]
    ) <= TOL

    assert abs(
        y1[0] - old_diag["original_prediction"]
    ) <= TOL

    change = float(y1[0] - y0[0])

    # Verify batched gradients against singleton
    # gradients before using batch acceleration.

    probes = [0.17, 0.73]

    by, bg = gradients(probes)

    batch_size = GRAD_BATCH

    for j, alpha in enumerate(probes):

        sy, sg = gradients([alpha])

        diff = float(
            (
                delta.double() *
                (bg[j] - sg[0])
            ).abs().sum().item()
        )

        scale = float(
            (
                delta.double() * sg[0]
            ).abs().sum().item()
        )

        if (
            abs(by[j] - sy[0]) > TOL
            or diff > 1e-5 + 0.001 * scale
        ):
            batch_size = 1

    history = []
    prior = None
    converged = False

    for n in ORDERS:

        nodes, weights = QUAD[n]

        # Transform alpha = u^2 to increase
        # resolution near the zero baseline.

        u = (nodes + 1) / 2

        alphas = u ** 2

        weights = weights * u

        assert abs(weights.sum() - 1) < 1e-10

        integral = torch.zeros_like(
            delta, dtype=torch.float64
        )

        for start in range(0, n, batch_size):

            end = min(start + batch_size, n)

            _, g = gradients(
                alphas[start:end]
            )

            w = torch.as_tensor(
                weights[start:end],
                dtype=torch.float64,
                device=DEVICE
            ).reshape(
                end-start,
                *([1] * delta.ndim)
            )

            integral += (g*w).sum(dim=0)

        attr = (
            delta.double() * integral
        ).detach().cpu().numpy()

        assert np.isfinite(attr).all()

        signed = np.array([
            attr[list(indices)].sum()
            for indices in groups
        ], dtype=float)

        residual = abs(
            float(attr.sum()) - change
        )

        completeness_ok = (
            residual <=
            RULES["completeness_atol"]
            + RULES["completeness_rtol"]
            * abs(change)
        )

        difference = None
        stability_ok = False

        if prior is not None:

            difference = float(
                np.abs(signed-prior).sum()
            )

            stability_ok = (
                difference <=
                RULES["node_stability_atol"]
                + RULES["node_stability_rtol"]
                * float(np.abs(signed).sum())
            )

        converged = (
            completeness_ok and stability_ok
        )

        history.append({
            "points": n,
            "residual": residual,
            "relative_residual": (
                residual / abs(change)
                if abs(change) >= 0.005
                else None
            ),
            "signed_node_scores": signed.tolist(),
            "node_difference_l1": difference,
            "completeness_ok": completeness_ok,
            "stability_ok": stability_ok
        })

        print(
            mod,
            "points:", n,
            "residual:", round(residual, 8),
            "converged:", converged,
            flush=True
        )

        if converged:
            break

        prior = signed.copy()

    return {
        "status": (
            "CONVERGED" if converged
            else "BUDGET_LIMIT"
        ),
        "points": n,
        "gradient_batch": batch_size,
        "prediction_change": change,
        "old_ig64_residual":
            old_diag["64"]["absolute_residual"],
        "final_residual": residual,
        "scores": np.abs(signed).tolist(),
        "history": history
    }


def find_tails(dataset, mod):

    features = getattr(dataset, mod)

    lengths = np.asarray(
        getattr(dataset, mod + "_lengths")
    ).reshape(-1)

    return [
        i for i in range(len(dataset))
        if np.count_nonzero(
            features[i, int(lengths[i]):]
        )
    ]


def extra_tail_audit(
    name, model, dataset, mod, indices
):

    effects = []

    for start in range(0, len(indices), 8):

        items = [
            dataset[i]
            for i in indices[start:start+8]
        ]

        t = torch.stack([
            x["text_bert"] for x in items
        ])

        a = torch.stack([
            x["audio"] for x in items
        ])

        v = torch.stack([
            x["vision"] for x in items
        ])

        al = torch.cat([
            x["audio_length"].reshape(1)
            for x in items
        ])

        vl = torch.cat([
            x["vision_length"].reshape(1)
            for x in items
        ])

        altered = (
            a.clone() if mod == "audio"
            else v.clone()
        )

        lengths = al if mod == "audio" else vl

        for j, length in enumerate(lengths):
            altered[j, int(length.item()):] = 0

        y0 = predict(
            name, model, t, a, v, al, vl
        )

        y1 = predict(
            name, model, t,
            altered if mod == "audio" else a,
            altered if mod == "vision" else v,
            al, vl
        )

        effects.extend([
            {
                "id": item["id"],
                "effect": float(d)
            }
            for item, d in zip(items, y0-y1)
        ])

    d = np.abs([
        r["effect"] for r in effects
    ])

    return {
        "n": len(effects),
        "mean_abs_effect": (
            float(d.mean()) if len(d) else None
        ),
        "max_abs_effect": (
            float(d.max()) if len(d) else None
        ),
        "fraction_ge_005": (
            float(np.mean(d >= 0.005))
            if len(d) else None
        ),
        "effects": effects
    }


results = []

for ds, path in FILES.items():

    print("\n===== VALIDATION:", ds, "=====")

    dataset = MMSAPickleDataset(path, "valid")

    ids = {
        sid: i
        for i, sid in enumerate(dataset.ids)
    }

    assert len(ids) == len(dataset)

    tails = {}

    if ds != "mosei":

        tails = {
            mod: find_tails(dataset, mod)
            for mod in ["audio", "vision"]
        }

        print(
            "TAIL INVENTORY:",
            {k: len(v) for k,v in tails.items()}
        )

    for name in MODELS:

        for seed in SEEDS:

            key = (name, ds, seed)

            print("\nREFINEMENT:", *key)

            old = ig_records[key]
            sem = previous[key]

            model, ck_hash = load_model(
                name, ds, seed, dataset
            )

            assert ck_hash == old["checkpoint_sha256"]
            assert ck_hash == sem["checkpoint_sha256"]

            sem_rows = {
                s["id"]: s
                for s in sem["samples"]
            }

            record = {
                "model": name,
                "dataset": ds,
                "seed": seed,
                "checkpoint_sha256": ck_hash,
                "split": "valid",
                "samples": []
            }

            for row in old["samples"]:

                sid = row["id"]
                item = dataset[ids[sid]]

                print("SAMPLE:", sid)

                sr = sem_rows[sid]

                sample = {"id": sid}

                for mod in [
                    "text", "audio", "vision"
                ]:

                    old_mod = row[mod]

                    if mod == "text":

                        groups = [
                            tokens
                            for _, _, tokens
                            in sr["nodes"]
                        ]

                        truth = np.abs(
                            sr["deletion_effect"]
                        )

                    else:

                        if old_mod["status"] != "PASS":

                            sample[mod] = old_mod
                            continue

                        groups = [
                            list(range(
                                seg["start"],
                                seg["end"]
                            ))
                            for seg in old_mod["segments"]
                        ]

                        truth = np.abs([
                            seg["deletion_effect"]
                            for seg in old_mod["segments"]
                        ])

                    refined = refined_ig(
                        name, model, item,
                        mod, groups,
                        old_mod["ig_diagnostics"]
                    )

                    refined["metrics"] = ranking(
                        refined["scores"], truth
                    )

                    sample[mod] = refined

                record["samples"].append(sample)

            if ds == "mosei":

                print("MOSEI TAIL AUDIT: REUSED")

                record["tail_sensitivity"] = (
                    old["tail_sensitivity"]
                )

            else:

                record["tail_sensitivity"] = {}

                for mod, indices in tails.items():

                    record["tail_sensitivity"][mod] = (
                        extra_tail_audit(
                            name, model, dataset,
                            mod, indices
                        )
                    )

            with (
                OUT / "refinement_results.jsonl"
            ).open("a") as f:

                f.write(
                    json.dumps(
                        record, allow_nan=False
                    ) + "\n"
                )

            results.append(record)

            print(
                "CHECKPOINT COMPLETE:",
                len(results), "/27"
            )

            del model
            gc.collect()
            torch.cuda.empty_cache()

    del dataset
    gc.collect()

assert len(results) == 27

report = {}

for mod in ["text", "audio", "vision"]:

    rows = [
        s[mod]
        for r in results
        for s in r["samples"]
        if s[mod]["status"] in [
            "CONVERGED", "BUDGET_LIMIT"
        ]
    ]

    report[mod] = {
        "calculations": len(rows),
        "converged": sum(
            r["status"] == "CONVERGED"
            for r in rows
        ),
        "budget_limit": sum(
            r["status"] == "BUDGET_LIMIT"
            for r in rows
        ),
        "mean_old_ig64_residual": float(
            np.mean([
                r["old_ig64_residual"]
                for r in rows
            ])
        ),
        "mean_refined_residual": float(
            np.mean([
                r["final_residual"]
                for r in rows
            ])
        ),
        "median_refined_residual": float(
            np.median([
                r["final_residual"]
                for r in rows
            ])
        ),
        "points_used": dict(Counter(
            r["points"] for r in rows
        ))
    }

    print(mod, json.dumps(report[mod]))

save(
    OUT / "summary.json",
    {
        "status": "COMPLETE",
        "verified_checkpoints": 27,
        "protocol_frozen": False,
        "split": "valid",
        "training": False,
        "test_evaluated": False,
        "report": report
    }
)

print("\n===== IG REFINEMENT COMPLETE =====")
print("UNCONVERGED CASES RETAINED")
print("NO TRAINING")
print("NO TEST EVALUATION")
print("SAVED:", OUT)

