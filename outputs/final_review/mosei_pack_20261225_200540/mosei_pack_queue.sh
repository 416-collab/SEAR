#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/CSER-Net"

BASE="$(pwd)/outputs/final_review"
IG="$BASE/mosei_ig_20261225_194633"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

if [[ "${1:-}" == "--worker" ]]; then

    OUT="$2"

    exec 9>"$BASE/.mosei_pack.lock"

    flock -n 9 || {
        echo "STOP: Another MOSEI pack running"
        exit 1
    }

    trap 'rc=$?; if ((rc)); then echo "STOP: Queue failed, exit=$rc. Inspect queue.log."; fi' EXIT

    echo "===== STAGE 1: EXISTING IG ====="

    while pgrep -u "$(id -u)" \
        -f '[p]ython.*mosei_ig_20261225_194633/run_mosei_ig.py' \
        >/dev/null; do

        echo "$(date) | Existing IG running"
        tail -n 1 "$IG/run.log" || true
        sleep 60
    done

    if [[ ! -s "$IG/mosei_ig_summary.json" ]]; then
        echo "STOP: Existing IG incomplete"
        tail -n 25 "$IG/run.log" || true
        exit 1
    fi

    CUDA_VISIBLE_DEVICES="" \
        python -u "$OUT/run_pack.py" audit

    if [[ ! -s "$OUT/mosei_coalition_summary.json" ]]; then

        echo "===== STAGE 2: WAITING FOR GPU 0 ====="

        while true; do

            FREE=$(nvidia-smi -i 0 \
                --query-gpu=memory.free \
                --format=csv,noheader,nounits \
                | tr -d '[:space:]')

            [[ "$FREE" =~ ^[0-9]+$ ]] || exit 1

            echo "$(date) | GPU 0 free: $FREE MiB"

            if [[ "$FREE" -ge 20480 ]] && \
                ! pgrep -u "$(id -u)" \
                -f '[p]ython.*(run_mosei_ig|train_[^ ]*\.py|run_pairs\.py)' \
                >/dev/null; then
                break
            fi

            sleep 60
        done

        CUDA_VISIBLE_DEVICES=0 \
            python -u "$OUT/run_pack.py" coalitions

    else
        echo "===== EXISTING COALITION SUMMARY REUSED ====="
    fi

    echo "===== STAGE 3: CPU RELIABILITY ====="

    CUDA_VISIBLE_DEVICES="" \
        python -u "$OUT/run_pack.py" reliability

    CUDA_VISIBLE_DEVICES="" \
        python -u "$OUT/run_pack.py" finalize

    exit 0
fi

command -v python >/dev/null
command -v flock >/dev/null
command -v nvidia-smi >/dev/null

[[ -f "$IG/run_mosei_ig.py" && -f "$IG/run.log" ]] || {
    echo "STOP: Existing IG directory missing"
    exit 1
}

if pgrep -u "$(id -u)" \
    -af '[b]ash.*mosei_pack_queue.sh --worker'; then

    echo "STOP: MOSEI pack already queued"
    exit 1
fi

if [[ "${1:-}" == "--resume" ]]; then

    OUT=$(realpath "$2")

    [[ "$OUT" == "$BASE"/mosei_pack_* \
        && -f "$OUT/run_pack.py" \
        && -f "$OUT/mosei_pack_queue.sh" ]] || {
        echo "STOP: Invalid resume directory"
        exit 1
    }

    LOG="$OUT/queue.log"
    printf '\n===== RESUMED %s =====\n' "$(date)" >> "$LOG"

else

    OUT="$BASE/mosei_pack_$(date +%Y%m%d_%H%M%S)"
    mkdir "$OUT"

    cp "${BASH_SOURCE[0]}" "$OUT/mosei_pack_queue.sh"

    cat > "$OUT/run_pack.py" <<'PY_PACK'
import csv
import gc
import hashlib
import json
import math
import os
import runpy
import sys

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT))

from scripts import evaluate_mosei_semantic_seed as E

OUT = Path(__file__).resolve().parent

IG = ROOT / "outputs/final_review/mosei_ig_20261225_194633"

TRANSFER = ROOT / (
    "outputs/final_review/"
    "mosei_transfer_20261224_175231"
)

REF = ROOT / "scripts/final_review/31_final_predictor_ig.py"

SEEDS = [1, 12, 42, 111, 2026]

TOL = 1e-5
MAX_N = 8
BATCH = 64
EPS = 1e-8

COVER = [1.0, 0.8, 0.6, 0.4, 0.2]

ref = runpy.run_path(str(REF))

assert ref["STEPS"] == 16
assert ref["NBOOT"] == 5000

concordance = ref["concordance"]
top1 = ref["top1_hit"]
bootstrap = ref["bootstrap_difference"]


def dump(path, value):

    p = Path(path)

    tmp = p.with_suffix(p.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    os.replace(tmp, p)


def sha(p):

    h = hashlib.sha256()

    with Path(p).open("rb") as f:

        for b in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(b)

    return h.hexdigest()


def stats(values):

    x = np.asarray(
        [v for v in values if v is not None],
        dtype=float
    )

    return {
        "mean": float(x.mean()) if len(x) else None,
        "std": float(x.std(ddof=1)) if len(x) > 1 else None,
        "n": len(x)
    }


def read_nodes(seed):

    rows = defaultdict(list)

    with (
        IG / f"nodes_seed_{seed}.csv"
    ).open(newline="") as f:

        for row in csv.DictReader(f):

            for k in ["start", "end"]:
                row[k] = int(row[k])

            for k in [
                "a", "mu", "q", "r", "S",
                "mask_effect", "deletion_effect",
                "ig_signed", "ig_abs",
                "original_prediction"
            ]:

                row[k] = float(row[k])

                assert np.isfinite(row[k]), (seed, k)

            row["token_indices"] = tuple(
                int(i)
                for i in json.loads(row["token_indices"])
            )

            assert row["token_indices"]

            assert len(set(row["token_indices"])) == len(
                row["token_indices"]
            )

            assert -1e-6 <= row["r"] <= 1 + 1e-6

            rows[str(row["id"])].append(row)

    assert len(rows) == 4483
    assert sum(map(len, rows.values())) == 19093

    assert sum(
        len(v) >= 2 for v in rows.values()
    ) == 3922

    original = defaultdict(list)

    with (
        TRANSFER / f"nodes_seed_{seed}.csv"
    ).open(newline="") as f:

        for row in csv.DictReader(f):

            key = (
                str(row["id"]),
                int(row["start"]),
                int(row["end"])
            )

            original[key].append(row)

    for sid, nodes in rows.items():

        for row in nodes:

            key = (
                sid, row["start"], row["end"]
            )

            assert original[key], key

            old = original[key].pop(0)

            for k in [
                "a", "mu", "q", "r", "S",
                "mask_effect", "deletion_effect"
            ]:

                assert np.isclose(
                    row[k],
                    float(old[k]),
                    atol=1e-7,
                    rtol=1e-7
                ), (seed, key, k)

    assert not any(original.values())

    return rows


def signature(rows):

    return {
        sid: [
            (
                n["start"],
                n["end"],
                n["token_indices"]
            )
            for n in ns
        ]
        for sid, ns in rows.items()
    }


def audit():

    s = json.loads(
        (IG / "mosei_ig_summary.json").read_text()
    )

    assert s["training"] is False
    assert s["model_selection"] is False
    assert s["config"]["ig_steps"] == 16
    assert s["config"]["seeds"] == SEEDS

    assert s["config"]["embedding_baseline"] == (
        "zero_word_embeddings"
    )

    assert s["config"]["integration"] == "right_endpoint"

    assert s["config"]["prediction_clipping"] is False

    master = None

    histogram = Counter()
    eligible = []
    excluded = Counter()
    logical_all = 0

    for seed in SEEDS:

        ss = s["per_seed"][str(seed)]

        assert ss["ranking_utterances"] == 3922
        assert ss["nodes"] == 19093

        assert ss["max_reproduction_error"] <= TOL

        rows = read_nodes(seed)

        sig = signature(rows)

        if master is not None:

            assert sig == master, (
                "Cross-seed node mismatch", seed
            )

            continue

        master = sig

        for sid, ns in rows.items():

            n = len(ns)

            if n < 2:
                continue

            histogram[n] += 1
            logical_all += 2 ** n

            flat = [
                t for node in ns
                for t in node["token_indices"]
            ]

            if n > MAX_N:

                excluded["over_8_nodes"] += 1

                continue

            if len(flat) != len(set(flat)):

                excluded["overlapping_token_groups"] += 1

                continue

            eligible.append(sid)

    assert eligible

    assert len(eligible) + sum(
        excluded.values()
    ) == 3922

    logical = sum(
        2 ** len(master[s])
        for s in eligible
    )

    cohort = {
        "ranking_full": 3922,
        "eligible": len(eligible),
        "coverage": len(eligible) / 3922,
        "ids": eligible,
        "histogram": dict(sorted(histogram.items())),
        "excluded": dict(excluded),
        "logical_coalitions_per_seed": logical,
        "logical_coalitions_all_five": logical * 5,
        "unrestricted_logical_coalitions_per_seed": logical_all,
        "eligibility": "2-8 disjoint token groups; score-independent",
        "ig_source": str(IG),
        "ig_summary_sha256": sha(
            IG / "mosei_ig_summary.json"
        )
    }

    dump(
        OUT / "coalition_cohort.json",
        cohort
    )

    print(
        "===== COHORT AUDIT =====",
        json.dumps(
            {
                k: v for k, v in cohort.items()
                if k != "ids"
            },
            indent=2
        ),
        flush=True
    )

    return cohort


def load_cache(seed, split):

    cache = torch.load(
        E.cache_path(seed),
        map_location="cpu",
        weights_only=False
    )

    samples = cache["splits"][split]

    del cache

    return samples


def cache_nodes(seed, rows):

    samples = load_cache(seed, "test")

    assert len(samples) == 4659

    result = {}

    for sample in samples:

        sid = str(sample["id"])

        ns = sample["metadata"]

        if not ns:

            assert sid not in rows

            continue

        assert sid in rows

        assert len(ns) == len(rows[sid])

        assert sid not in result

        result[sid] = []

        for j, (node, row) in enumerate(
            zip(ns, rows[sid])
        ):

            assert (
                int(node["start"]),
                int(node["end"]),
                tuple(map(int, node["token_indices"]))
            ) == (
                row["start"],
                row["end"],
                row["token_indices"]
            )

            for k, v in [
                ("a", node["robust_absolute_effect"]),
                ("mu", node["robust_effect"]),
                ("q", sample["q"][j]),
                ("r", sample["r"][j])
            ]:

                assert np.isclose(
                    row[k],
                    float(v),
                    atol=1e-6,
                    rtol=1e-6
                ), (seed, sid, k)

            base = float(node["base_prediction"])
            masked = float(node["masked_prediction"])

            assert abs(
                base - row["original_prediction"]
            ) <= TOL

            assert abs(
                abs(base - masked)
                - abs(row["mask_effect"])
            ) <= TOL

            result[sid].append((base, masked))

    assert set(result) == set(rows)

    del samples
    gc.collect()

    return result


def gamescores(p, n):

    p = np.asarray(p, dtype=float)

    assert p.shape == (2 ** n,)
    assert np.isfinite(p).all()

    masks = np.arange(
        2 ** n, dtype=np.int64
    )

    X = (
        (masks[:, None] >> np.arange(n)) & 1
    ).astype(float)

    shap = np.zeros(n)

    counts = X.sum(axis=1).astype(int)

    for i in range(n):

        absent = masks[
            (masks & (1 << i)) == 0
        ]

        weights = np.asarray([
            1 / (
                n * math.comb(
                    n - 1, int(counts[k])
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

    distance = 100 * (
        1 - np.sqrt(counts / n)
    )

    weights = np.exp(
        -distance ** 2 / (2 * 25.0 ** 2)
    )

    lime = Ridge(
        alpha=1.0,
        fit_intercept=True
    ).fit(
        X, p,
        sample_weight=weights
    ).coef_

    assert np.isfinite(lime).all()

    return shap, lime


def verify_game(p, expected):

    n = len(expected)

    full = 2 ** n - 1

    err = [
        abs(float(p[full]) - expected[0][0])
    ]

    for i, (b, m) in enumerate(expected):

        err.extend([
            abs(float(p[full]) - b),
            abs(
                float(p[full ^ (1 << i)]) - m
            )
        ])

    return max(err)


@torch.inference_mode()
def predict_game(
    model, item, nodes,
    mask_id, device, expected
):

    n = len(nodes)

    original = item["text_bert"].long()

    flat = [
        t for x in nodes
        for t in x["token_indices"]
    ]

    assert len(flat) == len(set(flat))

    assert all(
        0 <= t < original.shape[-1]
        and int(original[1, t]) == 1
        for t in flat
    )

    text = original.unsqueeze(0).repeat(
        2 ** n, 1, 1
    )

    for i, node in enumerate(nodes):

        indices = torch.arange(2 ** n)

        absent = indices[
            (indices & (1 << i)) == 0
        ]

        text[
            absent[:, None],
            0,
            torch.tensor(
                node["token_indices"]
            )[None, :]
        ] = mask_id

    audio = item["audio"].unsqueeze(0).to(device)

    vision = item["vision"].unsqueeze(0).to(device)

    al = item["audio_length"].reshape(1).to(device)

    vl = item["vision_length"].reshape(1).to(device)

    ha = model.audio_encoder(audio, al)

    hv = model.vision_encoder(vision, vl)

    def fast():

        pred = []

        for tb in text.split(BATCH):

            tb = tb.to(device)

            h = model.bert(
                input_ids=tb[:, 0, :],
                attention_mask=tb[:, 1, :],
                token_type_ids=tb[:, 2, :]
            ).last_hidden_state[:, 0, :]

            ht = model.text_proj(h)

            k = len(tb)

            p = (
                model.text_head(ht).squeeze(-1)
                + model.delta_scale
                * model.fusion(
                    torch.cat([
                        ht,
                        ha.expand(k, -1),
                        hv.expand(k, -1)
                    ], dim=-1)
                ).squeeze(-1)
            )

            pred.extend(p.cpu().tolist())

        return pred

    p = fast()

    err = verify_game(p, expected)

    if err > TOL:

        for chunk in [16, 1]:

            p = []

            for tb in text.split(chunk):

                k = len(tb)

                y = model(
                    tb.to(device),
                    audio.repeat(k, 1, 1),
                    vision.repeat(k, 1, 1),
                    al.repeat(k),
                    vl.repeat(k)
                )

                p.extend(y.cpu().tolist())

            err = verify_game(p, expected)

            if err <= TOL:
                break

    assert err <= TOL, (
        "Coalition reproduction failure",
        item["id"], err
    )

    assert len(p) == 2 ** n
    assert np.isfinite(p).all()

    return p, err


def coalitions():

    cohort = json.loads(
        (OUT / "coalition_cohort.json").read_text()
    )

    ids = cohort["ids"]

    for k in ["DATA_PATH", "BERT_PATH"]:

        p = Path(getattr(E, k))

        p = p if p.exists() else Path.home() / p

        assert p.exists(), p

        setattr(E, k, str(p.resolve()))

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    dataset = E.MMSAPickleDataset(
        E.DATA_PATH, "test"
    )

    assert len(dataset) == 4659

    ix = {
        str(s): i
        for i, s in enumerate(dataset.ids)
    }

    assert len(ix) == 4659

    tokenizer = E.AutoTokenizer.from_pretrained(
        E.BERT_PATH,
        local_files_only=True
    )

    mask_id = tokenizer.mask_token_id

    assert mask_id is not None

    all_results = {}

    methods = [
        "a", "q", "r", "S",
        "occlusion", "ig",
        "shapley_exact",
        "lime_exhaustive_ridge"
    ]

    for seed in SEEDS:

        rows = read_nodes(seed)

        expected = cache_nodes(seed, rows)

        cache_path = (
            OUT / f"coalitions_seed_{seed}.jsonl"
        )

        done = {}

        if cache_path.exists():

            with cache_path.open() as f:

                for line in f:

                    rec = json.loads(line)

                    sid = rec["id"]

                    assert sid in ids
                    assert sid not in done

                    done[sid] = rec

        model = None

        if len(done) < len(ids):

            model = E.load_model(
                dataset, seed, device
            )

            model.eval()

            model.requires_grad_(False)

            assert not any(
                p.requires_grad
                for p in model.parameters()
            )

        vals = {
            m: {
                "concordance": [],
                "top1": []
            }
            for m in methods
        }

        max_err = 0.0
        computed = 0

        print(
            f"===== COALITIONS seed={seed}; "
            f"reused={len(done)}/{len(ids)} =====",
            flush=True
        )

        with cache_path.open("a") as f:

            for pos, sid in enumerate(ids, 1):

                nodes = rows[sid]

                n = len(nodes)

                tokens = [
                    list(r["token_indices"])
                    for r in nodes
                ]

                if sid in done:

                    rec = done[sid]

                    assert rec["tokens"] == tokens
                    assert rec["seed"] == seed

                    p = rec["predictions"]

                    err = verify_game(
                        p, expected[sid]
                    )

                    assert err <= TOL

                    shap, lime = gamescores(p, n)

                    assert np.allclose(
                        shap,
                        rec["shap_signed"],
                        rtol=0,
                        atol=1e-9
                    )

                    assert np.allclose(
                        lime,
                        rec["lime_signed"],
                        rtol=0,
                        atol=1e-9
                    )

                else:

                    p, err = predict_game(
                        model,
                        dataset[ix[sid]],
                        nodes,
                        mask_id,
                        device,
                        expected[sid]
                    )

                    shap, lime = gamescores(p, n)

                    rec = {
                        "seed": seed,
                        "id": sid,
                        "tokens": tokens,
                        "predictions": p,
                        "shap_signed": shap.tolist(),
                        "lime_signed": lime.tolist(),
                        "max_reproduction_error": err
                    }

                    f.write(
                        json.dumps(
                            rec, allow_nan=False
                        ) + "\n"
                    )

                    f.flush()

                    computed += 1

                max_err = max(max_err, err)

                truth = [
                    abs(r["deletion_effect"])
                    for r in nodes
                ]

                scores = {
                    k: [r[k] for r in nodes]
                    for k in ["a", "q", "r", "S"]
                }

                scores.update(
                    occlusion=[
                        abs(r["mask_effect"])
                        for r in nodes
                    ],
                    ig=[
                        r["ig_abs"]
                        for r in nodes
                    ],
                    shapley_exact=abs(shap),
                    lime_exhaustive_ridge=abs(lime)
                )

                for m, x in scores.items():

                    vals[m]["concordance"].append(
                        concordance(x, truth)
                    )

                    vals[m]["top1"].append(
                        top1(x, truth)
                    )

                if pos % 100 == 0 or pos == len(ids):

                    print(
                        f"seed={seed} "
                        f"{pos}/{len(ids)} | "
                        f"new={computed} | "
                        f"max_error={max_err:.3e}",
                        flush=True
                    )

        summary = {
            "seed": seed,
            "eligible": len(ids),
            "logical_coalitions": cohort[
                "logical_coalitions_per_seed"
            ],
            "max_reproduction_error": max_err,
            "methods": {},
            "paired_a_vs": {},
            "training": False
        }

        for m in methods:

            summary["methods"][m] = {}

            for metric in ["concordance", "top1"]:

                x = np.asarray(
                    vals[m][metric],
                    dtype=float
                )

                valid = np.isfinite(x)

                assert valid.any()

                summary["methods"][m][metric] = float(
                    x[valid].mean()
                )

                summary["methods"][m][
                    metric + "_n"
                ] = int(valid.sum())

            if m != "a":

                summary["paired_a_vs"][m] = {
                    k: bootstrap(
                        vals["a"][k],
                        vals[m][k],
                        seed
                    )
                    for k in ["concordance", "top1"]
                }

        dump(
            OUT / f"coalition_summary_seed_{seed}.json",
            summary
        )

        all_results[str(seed)] = summary

        print(
            json.dumps(summary, indent=2),
            flush=True
        )

        del model, rows, expected, done

        gc.collect()

        torch.cuda.empty_cache()

    agg = {
        m: {
            k: stats([
                all_results[str(s)]["methods"][m][k]
                for s in SEEDS
            ])
            for k in ["concordance", "top1"]
        }
        for m in methods
    }

    result = {
        "cohort": {
            k: v for k, v in cohort.items()
            if k != "ids"
        },
        "game": "Exact semantic MASK coalitions; A/V fixed",
        "lime": "Exhaustive weighted Ridge; alpha=1; kernel width=25",
        "per_seed": all_results,
        "aggregate": agg,
        "training": False,
        "model_selection": False
    }

    dump(
        OUT / "mosei_coalition_summary.json",
        result
    )

    print(
        "===== FINAL COALITION COMPARISON =====",
        json.dumps(agg, indent=2),
        flush=True
    )


def reliability():

    all_results = {}

    labels = ["low_a", "medium_a", "high_a"]

    for seed in SEEDS:

        train = load_cache(seed, "train")

        tr = []

        for sample in train:

            for j, node in enumerate(
                sample["metadata"]
            ):

                tr.append([
                    float(node["robust_absolute_effect"]),
                    float(sample["r"][j])
                ])

        del train

        gc.collect()

        tr = np.asarray(tr, dtype=float)

        assert len(tr) > 0
        assert np.isfinite(tr).all()

        cuts = np.quantile(
            tr[:, 0], [1/3, 2/3]
        )

        assert cuts[0] < cuts[1]

        stratum = np.searchsorted(
            cuts, tr[:, 0], side="right"
        )

        thresholds = [
            float(
                np.median(
                    tr[stratum == j, 1]
                )
            )
            for j in range(3)
        ]

        assert np.isfinite(thresholds).all()

        rows = read_nodes(seed)

        d = np.asarray([
            [
                r["a"],
                r["r"],
                r["mu"],
                r["deletion_effect"]
            ]
            for ns in rows.values()
            for r in ns
        ], dtype=float)

        valid = (
            (abs(d[:, 2]) > EPS)
            & (abs(d[:, 3]) > EPS)
        )

        x = d[valid]

        y = (
            np.sign(x[:, 2])
            == np.sign(x[:, 3])
        ).astype(float)

        assert len(x) > 0

        strata = np.searchsorted(
            cuts,
            x[:, 0],
            side="right"
        )

        conditional = {}

        for j, label in enumerate(labels):

            conditional[label] = {}

            for name, select in [
                ("low_r", x[:, 1] <= thresholds[j]),
                ("high_r", x[:, 1] > thresholds[j])
            ]:

                m = (strata == j) & select

                conditional[label][name] = {
                    "n": int(m.sum()),
                    "direction_agreement": (
                        float(y[m].mean())
                        if m.any()
                        else None
                    )
                }

        risk = {}

        for name, col in [
            ("a", 0),
            ("r", 1)
        ]:

            order = np.argsort(
                -x[:, col],
                kind="stable"
            )

            risk[name] = {}

            for c in COVER:

                k = max(
                    1,
                    int(np.ceil(c * len(x)))
                )

                agreement = float(
                    y[order[:k]].mean()
                )

                risk[name][str(int(c * 100))] = {
                    "n": k,
                    "coverage": k / len(x),
                    "direction_agreement": agreement,
                    "risk": 1 - agreement,
                    "boundary_tied_total": int(
                        (
                            x[:, col]
                            == x[order[k-1], col]
                        ).sum()
                    )
                }

        global_threshold = float(
            np.median(tr[:, 1])
        )

        global_strata = {}

        for name, m in [
            ("low_r", x[:, 1] <= global_threshold),
            ("high_r", x[:, 1] > global_threshold)
        ]:

            global_strata[name] = {
                "n": int(m.sum()),
                "direction_agreement": (
                    float(y[m].mean())
                    if m.any()
                    else None
                )
            }

        res = {
            "seed": seed,
            "global_train_r_median": global_threshold,
            "direction_by_r": global_strata,
            "train_nodes": len(tr),
            "test_nodes": len(d),
            "direction_evaluable": len(x),
            "direction_excluded": len(d) - len(x),
            "train_a_terciles": cuts.tolist(),
            "train_r_median_by_a_stratum": dict(
                zip(labels, thresholds)
            ),
            "direction_by_a_and_r": conditional,
            "risk_coverage": risk
        }

        all_results[str(seed)] = res

        dump(
            OUT / f"reliability_seed_{seed}.json",
            res
        )

        print(
            json.dumps(res, indent=2),
            flush=True
        )

    agg = {
        "conditional": {},
        "risk_coverage": {},
        "direction_by_r": {
            name: stats([
                all_results[str(s)]["direction_by_r"][
                    name
                ]["direction_agreement"]
                for s in SEEDS
            ])
            for name in ["low_r", "high_r"]
        }
    }

    for label in labels:

        agg["conditional"][label] = {
            name: stats([
                all_results[str(s)][
                    "direction_by_a_and_r"
                ][label][name]["direction_agreement"]
                for s in SEEDS
            ])
            for name in ["low_r", "high_r"]
        }

    for name in ["a", "r"]:

        agg["risk_coverage"][name] = {
            str(int(c * 100)): stats([
                all_results[str(s)]["risk_coverage"][
                    name
                ][str(int(c * 100))]["direction_agreement"]
                for s in SEEDS
            ])
            for c in COVER
        }

    result = {
        "role_of_r": "Selective explanation only; a remains primary",
        "train_thresholds": "a terciles and within-tercile median r",
        "direction": "sign(mu) vs sign(physical deletion effect)",
        "coverage": "Descriptive test rank retention; stable tie order; not calibrated confidence",
        "per_seed": all_results,
        "aggregate": agg,
        "training": False
    }

    dump(
        OUT / "mosei_reliability_summary.json",
        result
    )

    print(
        "===== FINAL RELIABILITY =====",
        json.dumps(agg, indent=2),
        flush=True
    )


def finalize():

    files = [
        "coalition_cohort.json",
        "mosei_coalition_summary.json",
        "mosei_reliability_summary.json"
    ]

    for name in files:
        assert (OUT / name).is_file()

    result = {
        "ig": json.loads(
            (IG / "mosei_ig_summary.json").read_text()
        )["aggregate"],
        "coalition": json.loads(
            (OUT / files[1]).read_text()
        )["aggregate"],
        "reliability": json.loads(
            (OUT / files[2]).read_text()
        )["aggregate"],
        "training": False,
        "predictor": "Existing frozen B0 per seed; not ensemble",
        "files": {
            str(IG / "mosei_ig_summary.json"): sha(
                IG / "mosei_ig_summary.json"
            ),
            **{
                f: sha(OUT / f)
                for f in files
            }
        },
        "script_sha256": sha(__file__),
        "reference_sha256": sha(REF),
        "checkpoints": {
            str(s): {
                "path": str(E.checkpoint_path(s)),
                "sha256": sha(E.checkpoint_path(s))
            }
            for s in SEEDS
        }
    }

    dump(
        OUT / "mosei_complete_summary.json",
        result
    )

    print(
        "===== MOSEI PACK COMPLETE =====",
        flush=True
    )

    print(
        "SAVED:", OUT,
        flush=True
    )


if __name__ == "__main__":

    {
        "audit": audit,
        "coalitions": coalitions,
        "reliability": reliability,
        "finalize": finalize
    }[sys.argv[1]]()

PY_PACK

    LOG="$OUT/queue.log"

fi

python -m py_compile "$OUT/run_pack.py"

nohup bash "$OUT/mosei_pack_queue.sh" \
    --worker "$OUT" \
    >> "$LOG" 2>&1 < /dev/null &

echo "PID: $!"
echo "OUTPUT: $OUT"
echo "MONITOR: tail -f '$LOG'"

