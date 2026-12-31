import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer


ROOT = Path("/home/insuper/CSER-Net")
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from models.bert_tav_regression import BertTAVRegression


DATA = (
    "/home/insuper/CSER_DATA/"
    "processed/CHSIMS/unaligned_39.pkl"
)

BERT = (
    "/home/insuper/CSER_DATA/"
    "pretrained/bert-base-chinese"
)

TEMPLATE = (
    ROOT
    / "outputs/chsims_semantic/qvr/seed_42.pt"
)

SEEDS = [1, 12, 42, 111, 2026]

OUT = (
    ROOT
    / "outputs/final_review/"
      "chsims_five_b0_attribution_robustness.json"
)


def reliability_from_effects(effects):
    effects = np.asarray(
        effects,
        dtype=float,
    )

    active = (
        np.abs(effects)
        >= 0.01
    )

    coverage = float(
        np.mean(active)
    )

    if not np.any(active):
        return 0.0

    active_effects = effects[
        active
    ]

    signs = np.sign(
        active_effects
    )

    sign_agreement = float(
        abs(signs.mean())
    )

    center = float(
        np.median(effects)
    )

    magnitude = float(
        np.median(
            np.abs(effects)
        )
    )

    dispersion = float(
        np.median(
            np.abs(
                effects
                - center
            )
        )
    )

    stability = math.exp(
        -dispersion
        / (
            magnitude
            + 0.05
        )
    )

    return float(
        np.clip(
            coverage
            * sign_agreement
            * stability,
            0.0,
            1.0,
        )
    )


def get_state(checkpoint):
    if not isinstance(
        checkpoint,
        dict,
    ):
        return checkpoint

    for key in [
        "model",
        "model_state_dict",
        "state_dict",
    ]:
        if key in checkpoint:
            return checkpoint[key]

    tensor_values = [
        torch.is_tensor(v)
        for v in checkpoint.values()
    ]

    if tensor_values and all(
        tensor_values
    ):
        return checkpoint

    raise RuntimeError(
        "Could not identify model state_dict"
    )


def load_model(
    checkpoint_path,
    dataset,
    device,
):
    model = BertTAVRegression(
        bert_path=BERT,
        audio_dim=dataset.audio.shape[-1],
        vision_dim=dataset.vision.shape[-1],
        dropout=0.3,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        get_state(checkpoint)
    )

    model.eval()

    return model


def model_prediction(output):
    if torch.is_tensor(output):
        return output.reshape(-1)

    if isinstance(output, dict):
        for key in [
            "prediction",
            "predictions",
            "output",
            "logits",
        ]:
            if key in output:
                return output[key].reshape(-1)

    raise RuntimeError(
        f"Unknown model output: {type(output)}"
    )


def predict_variants(
    model,
    item,
    variants,
    device,
):
    count = variants.shape[0]

    audio = (
        item["audio"]
        .unsqueeze(0)
        .repeat(count, 1, 1)
        .to(device)
    )

    vision = (
        item["vision"]
        .unsqueeze(0)
        .repeat(count, 1, 1)
        .to(device)
    )

    audio_length = (
        item["audio_length"]
        .reshape(1)
        .repeat(count)
        .to(device)
    )

    vision_length = (
        item["vision_length"]
        .reshape(1)
        .repeat(count)
        .to(device)
    )

    with torch.no_grad():
        output = model(
            variants.to(device),
            audio,
            vision,
            audio_length,
            vision_length,
        )

    return (
        model_prediction(output)
        .detach()
        .cpu()
        .numpy()
    )


def node_key(
    sid,
    node,
    index,
):
    tokens = tuple(
        int(x)
        for x in node.get(
            "token_indices",
            [],
        )
    )

    return (
        str(sid),
        int(node.get("start", -1)),
        int(node.get("end", -1)),
        str(node.get("type", "")),
        str(node.get("surface", "")),
        tokens,
        int(index),
    )


def process_split(
    split,
    model,
    template,
    tokenizer,
    device,
):
    dataset = MMSAPickleDataset(
        DATA,
        split,
    )

    template_samples = template[
        "splits"
    ][split]

    if len(dataset) != len(
        template_samples
    ):
        raise RuntimeError(
            f"{split}: dataset/template length mismatch"
        )

    rows = {}
    robust_abs_values = []

    for index in range(len(dataset)):
        item = dataset[index]
        cached = template_samples[index]

        if str(item["id"]) != str(
            cached["id"]
        ):
            raise RuntimeError(
                "ID mismatch "
                f"{split} index={index}: "
                f"{item['id']} vs {cached['id']}"
            )

        nodes = cached["metadata"]

        if not nodes:
            continue

        stored = (
            item["text_bert"]
            .long()
        )

        variants = [
            stored.clone()
        ]

        for node in nodes:
            token_indices = (
                node["token_indices"]
            )

            mask = stored.clone()
            mask[
                0,
                token_indices
            ] = int(
                tokenizer.mask_token_id
            )

            unk = stored.clone()
            unk[
                0,
                token_indices
            ] = int(
                tokenizer.unk_token_id
            )

            drop = stored.clone()
            drop[
                1,
                token_indices
            ] = 0

            variants.extend(
                [mask, unk, drop]
            )

        variants = torch.stack(
            variants
        )

        predictions = predict_variants(
            model,
            item,
            variants,
            device,
        )

        original = float(
            predictions[0]
        )

        for node_index, node in enumerate(
            nodes
        ):
            offset = (
                1
                + 3 * node_index
            )

            perturbed = predictions[
                offset:offset + 3
            ]

            effects = (
                original
                - perturbed
            )

            mu = float(
                np.median(effects)
            )

            absolute = float(
                np.median(
                    np.abs(effects)
                )
            )

            reliability = (
                reliability_from_effects(
                    effects
                )
            )

            key = node_key(
                item["id"],
                node,
                node_index,
            )

            rows[key] = {
                "mu": mu,
                "a": absolute,
                "r": reliability,
            }

            robust_abs_values.append(
                absolute
            )

        if (
            (index + 1) % 100
            == 0
        ):
            print(
                split,
                index + 1,
                "/",
                len(dataset),
                flush=True,
            )

    return (
        rows,
        np.asarray(
            robust_abs_values,
            dtype=float,
        ),
    )


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)

    if (
        len(a) < 2
        or np.std(a) < 1e-12
        or np.std(b) < 1e-12
    ):
        return float("nan")

    return float(
        np.corrcoef(a, b)[0, 1]
    )


def spear(a, b):
    if len(a) < 2:
        return float("nan")

    return float(
        spearmanr(a, b).statistic
    )


def icc21(matrix):
    x = np.asarray(
        matrix,
        dtype=float,
    )

    n, k = x.shape

    grand = x.mean()
    row_means = x.mean(axis=1)
    col_means = x.mean(axis=0)

    ss_rows = (
        k
        * np.sum(
            (row_means - grand) ** 2
        )
    )

    ss_cols = (
        n
        * np.sum(
            (col_means - grand) ** 2
        )
    )

    residual = (
        x
        - row_means[:, None]
        - col_means[None, :]
        + grand
    )

    ss_error = np.sum(
        residual ** 2
    )

    ms_rows = (
        ss_rows / (n - 1)
    )

    ms_cols = (
        ss_cols / (k - 1)
    )

    ms_error = (
        ss_error
        / (
            (n - 1)
            * (k - 1)
        )
    )

    denominator = (
        ms_rows
        + (k - 1) * ms_error
        + (
            k
            * (ms_cols - ms_error)
            / n
        )
    )

    if abs(denominator) < 1e-12:
        return float("nan")

    return float(
        (ms_rows - ms_error)
        / denominator
    )


device = torch.device(
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)

print("DEVICE:", device)

tokenizer = (
    AutoTokenizer.from_pretrained(
        BERT,
        local_files_only=True,
        use_fast=True,
    )
)

template = torch.load(
    TEMPLATE,
    map_location="cpu",
    weights_only=False,
)

all_test = {}
seed_meta = {}


for seed in SEEDS:
    print()
    print("=" * 70)
    print("B0 SEED:", seed)
    print("=" * 70)

    checkpoint = (
        ROOT
        / "outputs/baseline_bert/"
          f"chsims/seed_{seed}/checkpoint.pt"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(
            checkpoint
        )

    train_dataset = (
        MMSAPickleDataset(
            DATA,
            "train",
        )
    )

    model = load_model(
        checkpoint,
        train_dataset,
        device,
    )

    train_rows, train_abs = (
        process_split(
            "train",
            model,
            template,
            tokenizer,
            device,
        )
    )

    if len(train_abs) == 0:
        raise RuntimeError(
            f"No train evidence for seed {seed}"
        )

    tau = float(
        np.median(train_abs)
    )

    tau = max(
        tau,
        1e-8,
    )

    test_rows, _ = (
        process_split(
            "test",
            model,
            template,
            tokenizer,
            device,
        )
    )

    for key, row in test_rows.items():
        row["q"] = float(
            1.0
            - math.exp(
                -row["a"]
                / tau
            )
        )

        row["v"] = float(
            math.tanh(
                row["mu"]
                / tau
            )
        )

        row["S"] = float(
            row["q"]
            * row["r"]
        )

        row["C"] = float(
            row["S"]
            * row["v"]
        )

    all_test[seed] = test_rows

    seed_meta[str(seed)] = {
        "checkpoint": str(
            checkpoint
        ),
        "tau_train_median_raw_abs": tau,
        "train_nodes": int(
            len(train_rows)
        ),
        "test_nodes": int(
            len(test_rows)
        ),
    }

    del model
    torch.cuda.empty_cache()


common = set.intersection(
    *[
        set(all_test[s])
        for s in SEEDS
    ]
)

common = sorted(common)

print()
print(
    "COMMON TEST NODES:",
    len(common)
)

quantities = [
    "mu",
    "a",
    "q",
    "v",
    "r",
    "S",
    "C",
]

metrics = {}


for quantity in quantities:
    pairwise = []

    for a_seed, b_seed in combinations(
        SEEDS,
        2,
    ):
        a_values = [
            all_test[a_seed][key][
                quantity
            ]
            for key in common
        ]

        b_values = [
            all_test[b_seed][key][
                quantity
            ]
            for key in common
        ]

        pairwise.append(
            {
                "seed_a": a_seed,
                "seed_b": b_seed,
                "pearson": pearson(
                    a_values,
                    b_values,
                ),
                "spearman": spear(
                    a_values,
                    b_values,
                ),
                "mad": float(
                    np.mean(
                        np.abs(
                            np.asarray(a_values)
                            - np.asarray(
                                b_values
                            )
                        )
                    )
                ),
            }
        )

    matrix = np.asarray(
        [
            [
                all_test[s][key][
                    quantity
                ]
                for s in SEEDS
            ]
            for key in common
        ],
        dtype=float,
    )

    metrics[quantity] = {
        "pearson_mean": float(
            np.nanmean(
                [
                    x["pearson"]
                    for x in pairwise
                ]
            )
        ),
        "spearman_mean": float(
            np.nanmean(
                [
                    x["spearman"]
                    for x in pairwise
                ]
            )
        ),
        "icc_2_1": icc21(
            matrix
        ),
        "mad_mean": float(
            np.nanmean(
                [
                    x["mad"]
                    for x in pairwise
                ]
            )
        ),
        "pairwise": pairwise,
    }


mu = np.asarray(
    [
        [
            all_test[s][key]["mu"]
            for s in SEEDS
        ]
        for key in common
    ],
    dtype=float,
)

active = np.all(
    np.abs(mu) > 1e-12,
    axis=1,
)

same_sign = np.all(
    np.sign(mu[active])
    == np.sign(mu[active])[:, [0]],
    axis=1,
)

result = {
    "dataset": "CH-SIMS",
    "analysis": (
        "auxiliary inference-only attribution "
        "robustness across five independently "
        "trained B0 checkpoints"
    ),
    "important_scope": (
        "This does not replace the primary "
        "final-predictor explanation analysis; "
        "it tests whether the attribution "
        "procedure is robust to B0 training seed."
    ),
    "candidate_nodes": "same frozen V3 nodes",
    "perturbations": [
        "mask",
        "unk",
        "attention_drop",
    ],
    "seeds": SEEDS,
    "seed_metadata": seed_meta,
    "common_test_nodes": len(
        common
    ),
    "metrics": metrics,
    "raw_effect_all_five_sign_agreement": {
        "eligible_nodes": int(
            np.sum(active)
        ),
        "fraction": float(
            np.mean(same_sign)
        ),
    },
}


OUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    )
)

print(
    json.dumps(
        result,
        indent=2,
    )
)

print("SAVED:", OUT)
print(
    "NO TRAINING OR MODEL SELECTION "
    "WAS PERFORMED."
)

import numpy as _np
_np.save(str(OUT.parent / "b0_mu_matrix.npy"), mu)
print("SAVED MU", mu.shape)
