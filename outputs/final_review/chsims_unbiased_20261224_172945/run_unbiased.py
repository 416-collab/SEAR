import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np


ROOT = Path("/home/insuper/CSER-Net")

OUT = (
    ROOT
    / "outputs/final_review"
    / 'chsims_unbiased_20261224_172945'
)

SEEDS = [1, 42, 2026]
STEPS = 16
NBOOT = 5000

METHODS = [
    "S",
    "q",
    "eff",
    "r",
    "len",
    "fp_ig_abs",
    "rand",
]


def concordance(score, truth):
    s = np.asarray(score, float)
    t = np.asarray(truth, float)

    num = 0.0
    den = 0

    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if abs(t[i] - t[j]) < 1e-9:
                continue

            den += 1

            if abs(s[i] - s[j]) < 1e-12:
                num += 0.5
            elif (
                (s[i] - s[j])
                * (t[i] - t[j])
                > 0
            ):
                num += 1.0

    return None if den == 0 else num / den


def top1_hit(score, truth):
    s = np.asarray(score, float)
    t = np.asarray(truth, float)

    if t.max() - t.min() < 1e-9:
        return None

    tops = np.where(
        s >= s.max() - 1e-12
    )[0]

    return (
        float(int(np.argmax(t)) in tops)
        / len(tops)
    )


def sample_metrics(scores, truth):
    out = {}

    for method, score in scores.items():
        out[method] = (
            concordance(score, truth),
            top1_hit(score, truth),
        )

    return out


def bootstrap_difference(a, b, seed):
    a = np.asarray(a, float)
    b = np.asarray(b, float)

    mask = np.isfinite(a) & np.isfinite(b)

    d = a[mask] - b[mask]

    if len(d) == 0:
        return None

    rng = np.random.default_rng(seed)

    idx = rng.integers(
        0,
        len(d),
        size=(NBOOT, len(d)),
    )

    boot = d[idx].mean(axis=1)

    return {
        "n": int(len(d)),
        "mean_difference": float(d.mean()),
        "ci95": [
            float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975)),
        ],
    }


def node_ig(attr, node):
    idx = [
        int(i)
        for i in node["token_indices"]
        if 0 <= int(i) < len(attr)
    ]

    if not idx:
        return 0.0

    return float(
        attr[idx].sum()
    )


def prepare_residual_inputs(
    torch,
    checkpoint,
    raw_vision,
    raw_mask,
    count,
    device,
):
    mean = torch.as_tensor(
        checkpoint["feature_mean"],
        dtype=torch.float32,
        device=device,
    )

    std = torch.as_tensor(
        checkpoint["feature_std"],
        dtype=torch.float32,
        device=device,
    )

    vision = torch.as_tensor(
        raw_vision,
        dtype=torch.float32,
        device=device,
    )

    mask = torch.as_tensor(
        raw_mask,
        dtype=torch.bool,
        device=device,
    )

    vision = (
        vision
        - mean.unsqueeze(0)
    ) / std.unsqueeze(0)

    vision = vision.clone()

    vision[~mask] = 0.0

    vision = (
        vision
        .unsqueeze(0)
        .repeat(
            count,
            1,
            1,
        )
    )

    mask = (
        mask
        .unsqueeze(0)
        .repeat(
            count,
            1,
        )
    )

    return vision, mask


def final_predictor_ig(
    torch,
    E,
    base_model,
    residual_model,
    residual_checkpoint,
    item,
    stored,
    raw_vision,
    raw_mask,
    device,
):
    from scripts.build_chsims_final_qvr import CLIP_MIN, CLIP_MAX
    steps = STEPS

    text = (
        stored
        .unsqueeze(0)
        .repeat(
            steps,
            1,
            1,
        )
        .to(device)
    )

    audio = (
        item["audio"]
        .unsqueeze(0)
        .repeat(
            steps,
            1,
            1,
        )
        .to(device)
    )

    vision = (
        item["vision"]
        .unsqueeze(0)
        .repeat(
            steps,
            1,
            1,
        )
        .to(device)
    )

    audio_lengths = torch.full(
        (steps,),
        int(item["audio_length"]),
        dtype=torch.long,
        device=device,
    )

    vision_lengths = torch.full(
        (steps,),
        int(item["vision_length"]),
        dtype=torch.long,
        device=device,
    )

    residual_vision, residual_mask = (
        prepare_residual_inputs(
            torch,
            residual_checkpoint,
            raw_vision,
            raw_mask,
            steps,
            device,
        )
    )

    alphas = (
        torch.arange(
            1,
            steps + 1,
            dtype=torch.float32,
            device=device,
        )
        / steps
    )

    captured = {}

    def hook(module, inputs, output):
        captured["original"] = (
            output.detach()
        )

        scaled = (
            output.detach()
            * alphas.view(
                -1,
                1,
                1,
            )
        ).requires_grad_(True)

        captured["scaled"] = scaled

        return scaled

    handle = (
        base_model
        .bert
        .embeddings
        .word_embeddings
        .register_forward_hook(hook)
    )

    try:
        with torch.enable_grad():
            base_prediction = base_model(
                text,
                audio,
                vision,
                audio_lengths,
                vision_lengths,
            )

            base_prediction = (
                base_prediction.clamp(
                    CLIP_MIN,
                    CLIP_MAX,
                )
            )

            output = residual_model(
                base_prediction,
                residual_vision,
                residual_mask,
            )

            final_prediction = (
                output["prediction"]
                .clamp(
                    CLIP_MIN,
                    CLIP_MAX,
                )
            )

            grads = torch.autograd.grad(
                final_prediction.sum(),
                captured["scaled"],
                retain_graph=False,
                create_graph=False,
            )[0]

    finally:
        handle.remove()

    attribution = (
        captured["original"][0]
        * grads.mean(dim=0)
    ).sum(dim=-1)

    alpha1_prediction = float(
        final_prediction[-1]
        .detach()
        .cpu()
    )

    return (
        attribution
        .detach()
        .cpu()
        .numpy(),
        alpha1_prediction,
    )


def summarize_seed(
    per_sample,
    direction_rows,
    seed,
):
    result = {
        "seed": seed,
        "n_samples": len(per_sample),
        "methods": {},
        "paired_vs_final_predictor_ig": {},
    }

    arrays = {}

    for method in METHODS:
        conc = np.asarray([
            (
                p[method][0]
                if p[method][0] is not None
                else np.nan
            )
            for p in per_sample
        ])

        hit = np.asarray([
            (
                p[method][1]
                if p[method][1] is not None
                else np.nan
            )
            for p in per_sample
        ])

        arrays[method] = {
            "concordance": conc,
            "top1_hit": hit,
        }

        result["methods"][method] = {
            "concordance": float(
                np.nanmean(conc)
            ),
            "top1_hit": float(
                np.nanmean(hit)
            ),
            "n_concordance": int(
                np.isfinite(conc).sum()
            ),
            "n_top1": int(
                np.isfinite(hit).sum()
            ),
        }

    for method in [
        "S",
        "q",
        "eff",
        "r",
        "len",
        "rand",
    ]:
        for metric in [
            "concordance",
            "top1_hit",
        ]:
            result[
                "paired_vs_final_predictor_ig"
            ][
                f"{method}_minus_fp_ig_{metric}"
            ] = bootstrap_difference(
                arrays[method][metric],
                arrays["fp_ig_abs"][metric],
                seed + len(method) + len(metric),
            )

    deletion = np.asarray([
        r["deletion_effect"]
        for r in direction_rows
    ])

    fp_ig = np.asarray([
        r["fp_ig_signed"]
        for r in direction_rows
    ])

    mu = np.asarray([
        r["mu"]
        for r in direction_rows
    ])

    m_fp = (
        (np.abs(deletion) > 1e-8)
        &
        (np.abs(fp_ig) > 1e-8)
    )

    m_mu = (
        (np.abs(deletion) > 1e-8)
        &
        (np.abs(mu) > 1e-8)
    )

    result[
        "direction_agreement_final_predictor_ig"
    ] = {
        "n": int(m_fp.sum()),
        "fraction": float(
            np.mean(
                np.sign(fp_ig[m_fp])
                ==
                np.sign(deletion[m_fp])
            )
        ),
    }

    result[
        "direction_agreement_mu"
    ] = {
        "n": int(m_mu.sum()),
        "fraction": float(
            np.mean(
                np.sign(mu[m_mu])
                ==
                np.sign(deletion[m_mu])
            )
        ),
    }

    return result


def aggregate(per_seed):
    out = {}

    for method in METHODS:
        for metric in [
            "concordance",
            "top1_hit",
        ]:
            values = np.asarray([
                per_seed[str(seed)]
                ["methods"]
                [method]
                [metric]
                for seed in SEEDS
            ])

            out[
                f"{method}_{metric}"
            ] = {
                "mean": float(values.mean()),
                "std": float(
                    values.std(ddof=1)
                ),
            }

    for key in [
        "direction_agreement_final_predictor_ig",
        "direction_agreement_mu",
    ]:
        values = np.asarray([
            per_seed[str(seed)]
            [key]
            ["fraction"]
            for seed in SEEDS
        ])

        out[key] = {
            "mean": float(values.mean()),
            "std": float(
                values.std(ddof=1)
            ),
        }

    return out


def run_seed(
    E,
    seed,
    dataset,
    tokenizer,
    base_model,
    raw_vision_features,
    raw_vision_masks,
    device,
):
    torch = E.torch

    cache = torch.load(
        E.QVR_ROOT / f"seed_{seed}.pt",
        map_location="cpu",
        weights_only=False,
    )

    cache_map = E.make_cache_map(
        cache
    )

    residual_model, checkpoint = (
        E.load_residual(
            seed,
            device,
        )
    )

    for parameter in (
        residual_model.parameters()
    ):
        parameter.requires_grad_(False)

    per_sample = []
    direction_rows = []

    node_rows = []

    previous = {}
    old_csv = Path(
        "outputs/final_review/"
        "chsims_final_predictor_ig_clipfix_20261224_165934"
    ) / f"nodes_seed_{seed}.csv"

    with old_csv.open() as f:
        for row in csv.DictReader(f):
            previous.setdefault(row["id"], []).append(row)

    reused = 0
    computed = 0

    for index in range(len(dataset)):
        item = dataset[index]

        sid = str(item["id"])

        cached = cache_map[sid]

        nodes = cached["metadata"]

        if len(nodes) < 2:
            continue

        if sid in previous:

            rows = previous[sid]
            assert len(rows) == len(nodes)

            for row, node in zip(rows, nodes):

                assert int(row["start"]) == int(node["start"])
                assert int(row["end"]) == int(node["end"])

                for col, key in [
                    ("q", "relevance_q"),
                    ("r", "reliability_r"),
                    ("S", "evidence_strength"),
                    ("mu", "robust_effect")
                ]:
                    assert np.isclose(
                        float(row[col]), float(node[key]),
                        atol=1e-7, rtol=1e-6
                    )

            deletion_effects = [
                float(row["deletion_effect"])
                for row in rows
            ]

            fp_scores = [
                float(row["fp_ig_signed"])
                for row in rows
            ]

            truth = [abs(x) for x in deletion_effects]
            reused += 1

        else:
            computed += 1
            text = str(
                cached["model_text"]
            )

            stored = (
                item["text_bert"]
                .long()
            )

            length = int(
                stored.shape[-1]
            )

            spans = {}

            for node in nodes:
                key = (
                    int(node["start"]),
                    int(node["end"]),
                )

                spans.setdefault(
                    key,
                    len(spans) + 1,
                )

            variants = (
                [stored]
                + [None] * len(spans)
            )

            for (start, end), pos in spans.items():
                variants[pos] = E.encode_text(
                    tokenizer,
                    E.delete_span(
                        text,
                        start,
                        end,
                    ),
                    length,
                )

            base_predictions = (
                E.predict_b0_variants(
                    base_model,
                    item,
                    torch.stack(variants),
                    device,
                )
            )

            final_predictions = (
                E.final_predictions(
                    residual_model,
                    checkpoint,
                    base_predictions,
                    raw_vision_features[index],
                    raw_vision_masks[index],
                    device,
                )
            )

            preds = (
                final_predictions
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )

            cached_prediction = float(
                cached[
                    "original_final_prediction"
                ]
            )

            if (
                abs(
                    preds[0]
                    - cached_prediction
                )
                > E.TOLERANCE
            ):
                raise RuntimeError(
                    "Deletion reproduction failed "
                    f"seed={seed} id={sid}"
                )

            deletion_effects = []

            for node in nodes:
                pos = spans[
                    (
                        int(node["start"]),
                        int(node["end"]),
                    )
                ]

                deletion_effects.append(
                    float(
                        preds[0]
                        - preds[pos]
                    )
                )

            truth = [
                abs(x)
                for x in deletion_effects
            ]

            fp_attr, fp_prediction = (
                final_predictor_ig(
                    torch,
                    E,
                    base_model,
                    residual_model,
                    checkpoint,
                    item,
                    stored,
                    raw_vision_features[index],
                    raw_vision_masks[index],
                    device,
                )
            )

            if (
                abs(
                    fp_prediction
                    - cached_prediction
                )
                > E.TOLERANCE
            ):
                raise RuntimeError(
                    "Final-predictor IG reproduction "
                    f"failed seed={seed} id={sid} "
                    f"ig={fp_prediction} "
                    f"cache={cached_prediction}"
                )

            fp_scores = [
                node_ig(
                    fp_attr,
                    node,
                )
                for node in nodes
            ]

        rng = np.random.default_rng([
            seed,
            zlib.crc32(
                sid.encode()
            ),
        ])

        scores = {
            "S": [
                float(
                    n["evidence_strength"]
                )
                for n in nodes
            ],
            "q": [
                float(
                    n["relevance_q"]
                )
                for n in nodes
            ],
            "eff": [
                float(
                    n[
                        "robust_absolute_effect"
                    ]
                )
                for n in nodes
            ],
            "r": [
                float(
                    n["reliability_r"]
                )
                for n in nodes
            ],
            "len": [
                int(n["end"])
                - int(n["start"])
                for n in nodes
            ],
            "fp_ig_abs": [
                abs(x)
                for x in fp_scores
            ],
            "rand": list(
                rng.random(
                    len(nodes)
                )
            ),
        }

        per_sample.append(
            sample_metrics(
                scores,
                truth,
            )
        )

        for node, deletion, ig in zip(
            nodes,
            deletion_effects,
            fp_scores,
        ):
            row = {
                "seed": seed,
                "id": sid,
                "start": int(
                    node["start"]
                ),
                "end": int(
                    node["end"]
                ),
                "deletion_effect": float(
                    deletion
                ),
                "fp_ig_signed": float(
                    ig
                ),
                "mu": float(
                    node["robust_effect"]
                ),
                "q": float(
                    node["relevance_q"]
                ),
                "r": float(
                    node["reliability_r"]
                ),
                "S": float(
                    node["evidence_strength"]
                ),
            }

            direction_rows.append(row)
            node_rows.append(row)

        if len(per_sample) % 50 == 0:
            print(
                f"seed={seed} "
                f"samples={len(per_sample)}",
                flush=True,
            )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        OUT
        / f"nodes_seed_{seed}.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                node_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(node_rows)


    assert reused == len(previous)

    print(
        f"seed={seed} reused={reused} "
        f"new={computed} total={len(per_sample)}",
        flush=True
    )

    return summarize_seed(
        per_sample,
        direction_rows,
        seed,
    )


def main():
    sys.path.insert(
        0,
        str(ROOT),
    )

    sys.path.insert(
        0,
        str(ROOT / "scripts"),
    )

    import evaluate_chsims_deletion_faithfulness as E

    device = E.torch.device(
        "cuda:0"
        if E.torch.cuda.is_available()
        else "cpu"
    )

    print("DEVICE:", device)

    tokenizer = (
        E.AutoTokenizer
        .from_pretrained(
            E.BERT_PATH,
            local_files_only=True,
            use_fast=True,
        )
    )

    dataset = E.MMSAPickleDataset(
        E.DATA_PATH,
        "test",
    )

    (
        raw_vision_features,
        raw_vision_masks,
    ) = E.vision_features(
        dataset
    )

    base_model, _ = E.load_base_model(
        dataset,
        device,
    )

    for parameter in (
        base_model.parameters()
    ):
        parameter.requires_grad_(False)

    per_seed = {}

    for seed in SEEDS:
        print()
        print("=" * 70)
        print(
            "FINAL-PREDICTOR IG SEED:",
            seed,
        )
        print("=" * 70)

        per_seed[str(seed)] = run_seed(
            E,
            seed,
            dataset,
            tokenizer,
            base_model,
            raw_vision_features,
            raw_vision_masks,
            device,
        )

    final = {
        "dataset": "CH-SIMS",
        "analysis": (
            "final-predictor Integrated Gradients "
            "baseline against independent physical "
            "character-span deletion"
        ),
        "ig_target": (
            "B0 plus frozen selective-vision residual "
            "final prediction"
        ),
        "ig_steps": STEPS,
        "ig_baseline": (
            "zero word-embedding baseline; "
            "position/type embeddings unchanged, "
            "matching the previous B0-IG protocol"
        ),
        "truth": (
            "absolute change of the same final "
            "predictor after physical span deletion "
            "and re-tokenization"
        ),
        "eligibility": "at least two semantic nodes",
        "score_based_selection": False,
        "model_selection": False,
        "training": False,
        "per_seed": per_seed,
        "aggregate": aggregate(
            per_seed
        ),
    }

    old_path = (
        ROOT
        / "outputs/final_review"
        / "chsims_attribution_baseline"
        / "attribution_baseline_summary.json"
    )

    if old_path.exists():
        old = json.loads(
            old_path.read_text(
                encoding="utf-8"
            )
        )

        final[
            "previous_B0_only_IG_reference"
        ] = {
            "concordance": (
                old["aggregate"]
                ["ig_abs_concordance"]
            ),
            "top1_hit": (
                old["aggregate"]
                ["ig_abs_top1_hit"]
            ),
        }

    output_path = (
        OUT
        / "final_predictor_ig_summary.json"
    )

    output_path.write_text(
        json.dumps(
            final,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print("FINAL AGGREGATE")
    print("=" * 70)

    for method in METHODS:
        c = final["aggregate"][
            f"{method}_concordance"
        ]

        h = final["aggregate"][
            f"{method}_top1_hit"
        ]

        print(
            f"{method:10s} "
            f"concordance="
            f"{c['mean']:.3f}+-"
            f"{c['std']:.3f} "
            f"top1="
            f"{h['mean']:.3f}+-"
            f"{h['std']:.3f}"
        )

    d = final["aggregate"][
        "direction_agreement_final_predictor_ig"
    ]

    print(
        "FP-IG direction agreement:",
        f"{d['mean']:.3f}+-"
        f"{d['std']:.3f}",
    )

    print()
    print("SAVED:", output_path)
    print(
        "NO TRAINING OR MODEL SELECTION "
        "WAS PERFORMED."
    )


if __name__ == "__main__":
    main()
