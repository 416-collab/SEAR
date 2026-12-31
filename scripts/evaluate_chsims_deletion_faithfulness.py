import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer


ROOT = Path(
    "/home/insuper/CSER-Net"
)

sys.path.insert(
    0,
    str(ROOT)
)


from data.loaders.mmsa_pickle import (
    MMSAPickleDataset
)

from scripts.build_chsims_final_qvr import (
    load_base_model,
    load_residual,
    predict_b0_variants,
    final_predictions,
)

from scripts.train_chsims_oof_vision_residual import (
    vision_features,
)


DATA_PATH = (
    "/home/insuper/CSER_DATA/"
    "processed/CHSIMS/unaligned_39.pkl"
)

BERT_PATH = (
    "/home/insuper/CSER_DATA/"
    "pretrained/bert-base-chinese"
)

QVR_ROOT = (
    ROOT
    / "outputs/chsims_semantic/qvr"
)

OUT_ROOT = (
    ROOT
    / "outputs/chsims_semantic/"
      "deletion_faithfulness"
)

SEEDS = [
    1,
    42,
    2026
]

TOLERANCE = 1e-5


def encode_text(
    tokenizer,
    text,
    max_length
):
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    ids = encoded[
        "input_ids"
    ][0].long()

    mask = encoded[
        "attention_mask"
    ][0].long()

    token_type = encoded.get(
        "token_type_ids"
    )

    if token_type is None:
        token_type = torch.zeros_like(
            ids
        )
    else:
        token_type = token_type[
            0
        ].long()

    return torch.stack(
        [
            ids,
            mask,
            token_type
        ],
        dim=0
    )


def delete_span(
    text,
    start,
    end
):
    if not (
        0
        <= start
        < end
        <= len(text)
    ):
        raise RuntimeError(
            f"Invalid span: "
            f"{start}:{end} "
            f"len={len(text)}"
        )

    deleted = (
        text[
            :start
        ]
        + text[
            end:
        ]
    )

    return deleted


def correlation(
    x,
    y
):
    x = np.asarray(
        x,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    if (
        len(x) < 2
        or np.std(x) == 0
        or np.std(y) == 0
    ):
        return 0.0

    return float(
        np.corrcoef(
            x,
            y
        )[0, 1]
    )


def bootstrap_mean_difference(
    top,
    bottom,
    seed,
    n_boot=5000
):
    top = np.asarray(
        top,
        dtype=float
    )

    bottom = np.asarray(
        bottom,
        dtype=float
    )

    difference = (
        top
        - bottom
    )

    rng = np.random.default_rng(
        12000
        + seed
    )

    means = np.empty(
        n_boot,
        dtype=float
    )

    n = len(
        difference
    )

    for i in range(
        n_boot
    ):
        indices = rng.integers(
            0,
            n,
            size=n
        )

        means[
            i
        ] = difference[
            indices
        ].mean()

    low, high = np.percentile(
        means,
        [
            2.5,
            97.5
        ]
    )

    return {
        "mean_difference": float(
            difference.mean()
        ),
        "ci95_low": float(
            low
        ),
        "ci95_high": float(
            high
        )
    }


def mean_std(
    values
):
    x = np.asarray(
        values,
        dtype=float
    )

    return {
        "mean": float(
            x.mean()
        ),
        "std": float(
            x.std(
                ddof=1
            )
        )
    }


def make_cache_map(
    cache
):
    result = {}

    for sample in cache[
        "splits"
    ][
        "test"
    ]:
        sample_id = str(
            sample[
                "id"
            ]
        )

        if sample_id in result:
            raise RuntimeError(
                f"Duplicate cache ID: "
                f"{sample_id}"
            )

        result[
            sample_id
        ] = sample

    return result


def choose_top_bottom(
    metadata
):
    if len(
        metadata
    ) < 2:
        return (
            None,
            None
        )

    ordered = sorted(
        metadata,
        key=lambda node: (
            float(
                node[
                    "evidence_strength"
                ]
            ),
            float(
                node[
                    "robust_absolute_effect"
                ]
            ),
            -int(
                node[
                    "start"
                ]
            )
        )
    )

    bottom = ordered[
        0
    ]

    top = ordered[
        -1
    ]

    if (
        float(
            top[
                "evidence_strength"
            ]
        )
        <=
        float(
            bottom[
                "evidence_strength"
            ]
        )
        + 1e-12
    ):
        return (
            None,
            None
        )

    return (
        top,
        bottom
    )


def evaluate_seed(
    seed,
    dataset,
    cache_map,
    tokenizer,
    base_model,
    residual_model,
    residual_checkpoint,
    raw_vision_features,
    raw_vision_masks,
    device
):
    rows = []

    skipped_fewer_than_two = 0
    skipped_equal_strength = 0

    for index in range(
        len(
            dataset
        )
    ):
        item = dataset[
            index
        ]

        sample_id = str(
            item[
                "id"
            ]
        )

        if sample_id not in cache_map:
            raise RuntimeError(
                f"Missing qvr sample: "
                f"{sample_id}"
            )

        cached = cache_map[
            sample_id
        ]

        metadata = cached[
            "metadata"
        ]

        if len(
            metadata
        ) < 2:
            skipped_fewer_than_two += 1
            continue

        (
            top,
            bottom
        ) = choose_top_bottom(
            metadata
        )

        if (
            top is None
            or bottom is None
        ):
            skipped_equal_strength += 1
            continue

        model_text = str(
            cached[
                "model_text"
            ]
        )

        stored = item[
            "text_bert"
        ].long()

        max_length = int(
            stored.shape[
                -1
            ]
        )

        top_deleted_text = (
            delete_span(
                model_text,
                int(
                    top[
                        "start"
                    ]
                ),
                int(
                    top[
                        "end"
                    ]
                )
            )
        )

        bottom_deleted_text = (
            delete_span(
                model_text,
                int(
                    bottom[
                        "start"
                    ]
                ),
                int(
                    bottom[
                        "end"
                    ]
                )
            )
        )

        top_variant = encode_text(
            tokenizer,
            top_deleted_text,
            max_length
        )

        bottom_variant = encode_text(
            tokenizer,
            bottom_deleted_text,
            max_length
        )

        # Original + two independent
        # physical-deletion inputs are
        # evaluated together.
        variants = torch.stack(
            [
                stored,
                top_variant,
                bottom_variant
            ]
        )

        base_predictions = (
            predict_b0_variants(
                base_model,
                item,
                variants,
                device
            )
        )

        final = final_predictions(
            residual_model,
            residual_checkpoint,
            base_predictions,
            raw_vision_features[
                index
            ],
            raw_vision_masks[
                index
            ],
            device
        )

        original_prediction = float(
            final[
                0
            ].detach().cpu()
        )

        top_prediction = float(
            final[
                1
            ].detach().cpu()
        )

        bottom_prediction = float(
            final[
                2
            ].detach().cpu()
        )

        cached_original = float(
            cached[
                "original_final_prediction"
            ]
        )

        reproduction_difference = abs(
            original_prediction
            - cached_original
        )

        if (
            reproduction_difference
            > TOLERANCE
        ):
            raise RuntimeError(
                "Frozen predictor reproduction "
                f"failed: seed={seed} "
                f"id={sample_id} "
                f"diff={reproduction_difference}"
            )

        top_effect = (
            original_prediction
            - top_prediction
        )

        bottom_effect = (
            original_prediction
            - bottom_prediction
        )

        top_change = abs(
            top_effect
        )

        bottom_change = abs(
            bottom_effect
        )

        qvr_top_effect = float(
            top[
                "robust_effect"
            ]
        )

        label = float(
            cached[
                "label"
            ]
        )

        original_error = abs(
            original_prediction
            - label
        )

        top_error = abs(
            top_prediction
            - label
        )

        bottom_error = abs(
            bottom_prediction
            - label
        )

        rows.append(
            {
                "id": sample_id,
                "raw_text": str(
                    cached[
                        "raw_text"
                    ]
                ),
                "model_text": (
                    model_text
                ),
                "label": label,
                "original_prediction": (
                    original_prediction
                ),

                "top_surface": str(
                    top[
                        "surface"
                    ]
                ),
                "top_type": str(
                    top[
                        "type"
                    ]
                ),
                "top_start": int(
                    top[
                        "start"
                    ]
                ),
                "top_end": int(
                    top[
                        "end"
                    ]
                ),
                "top_token_count": len(
                    top[
                        "token_indices"
                    ]
                ),
                "top_strength": float(
                    top[
                        "evidence_strength"
                    ]
                ),
                "top_q": float(
                    top[
                        "relevance_q"
                    ]
                ),
                "top_v": float(
                    top[
                        "valence_v"
                    ]
                ),
                "top_r": float(
                    top[
                        "reliability_r"
                    ]
                ),
                "top_qvr_effect": (
                    qvr_top_effect
                ),
                "top_deleted_text": (
                    top_deleted_text
                ),
                "top_deleted_prediction": (
                    top_prediction
                ),
                "top_deletion_effect": (
                    top_effect
                ),
                "top_prediction_change": (
                    top_change
                ),
                "top_error_change": float(
                    top_error
                    - original_error
                ),

                "bottom_surface": str(
                    bottom[
                        "surface"
                    ]
                ),
                "bottom_type": str(
                    bottom[
                        "type"
                    ]
                ),
                "bottom_start": int(
                    bottom[
                        "start"
                    ]
                ),
                "bottom_end": int(
                    bottom[
                        "end"
                    ]
                ),
                "bottom_token_count": len(
                    bottom[
                        "token_indices"
                    ]
                ),
                "bottom_strength": float(
                    bottom[
                        "evidence_strength"
                    ]
                ),
                "bottom_q": float(
                    bottom[
                        "relevance_q"
                    ]
                ),
                "bottom_v": float(
                    bottom[
                        "valence_v"
                    ]
                ),
                "bottom_r": float(
                    bottom[
                        "reliability_r"
                    ]
                ),
                "bottom_deleted_text": (
                    bottom_deleted_text
                ),
                "bottom_deleted_prediction": (
                    bottom_prediction
                ),
                "bottom_deletion_effect": (
                    bottom_effect
                ),
                "bottom_prediction_change": (
                    bottom_change
                ),
                "bottom_error_change": float(
                    bottom_error
                    - original_error
                ),

                "reproduction_difference": (
                    reproduction_difference
                )
            }
        )

        if (
            len(
                rows
            )
            % 50
            == 0
        ):
            print(
                f"seed={seed} "
                f"faithfulness="
                f"{len(rows)}",
                flush=True
            )

    if not rows:
        raise RuntimeError(
            f"No eligible samples "
            f"for seed {seed}"
        )

    top_changes = np.asarray(
        [
            row[
                "top_prediction_change"
            ]
            for row in rows
        ],
        dtype=float
    )

    bottom_changes = np.asarray(
        [
            row[
                "bottom_prediction_change"
            ]
            for row in rows
        ],
        dtype=float
    )

    top_effects = np.asarray(
        [
            row[
                "top_deletion_effect"
            ]
            for row in rows
        ],
        dtype=float
    )

    qvr_effects = np.asarray(
        [
            row[
                "top_qvr_effect"
            ]
            for row in rows
        ],
        dtype=float
    )

    direction_mask = (
        (
            np.abs(
                top_effects
            )
            > 1e-8
        )
        &
        (
            np.abs(
                qvr_effects
            )
            > 1e-8
        )
    )

    if np.any(
        direction_mask
    ):
        direction_agreement = float(
            np.mean(
                np.sign(
                    top_effects[
                        direction_mask
                    ]
                )
                ==
                np.sign(
                    qvr_effects[
                        direction_mask
                    ]
                )
            )
        )

        effect_corr = correlation(
            qvr_effects[
                direction_mask
            ],
            top_effects[
                direction_mask
            ]
        )
    else:
        direction_agreement = 0.0
        effect_corr = 0.0

    mean_top = float(
        top_changes.mean()
    )

    mean_bottom = float(
        bottom_changes.mean()
    )

    ratio = float(
        mean_top
        / max(
            mean_bottom,
            1e-12
        )
    )

    bootstrap = (
        bootstrap_mean_difference(
            top_changes,
            bottom_changes,
            seed
        )
    )

    summary = {
        "seed": seed,
        "eligible_samples": len(
            rows
        ),
        "skipped_fewer_than_two_nodes": (
            skipped_fewer_than_two
        ),
        "skipped_equal_strength": (
            skipped_equal_strength
        ),
        "mean_top_prediction_change": (
            mean_top
        ),
        "mean_bottom_prediction_change": (
            mean_bottom
        ),
        "top_bottom_change_ratio": (
            ratio
        ),
        "fraction_top_gt_bottom": float(
            np.mean(
                top_changes
                > bottom_changes
            )
        ),
        "fraction_top_ge_bottom": float(
            np.mean(
                top_changes
                >= bottom_changes
            )
        ),
      
  "paired_change_difference": (
            bootstrap
        ),
        "direction_evaluable_samples": int(
            np.sum(
                direction_mask
            )
        ),
        "top_deletion_direction_agreement": (
            direction_agreement
        ),
        "qvr_vs_physical_deletion_effect_corr": (
            effect_corr
        ),
        "mean_top_error_change": float(
            np.mean(
                [
                    row[
                        "top_error_change"
                    ]
                    for row in rows
                ]
            )
        ),
        "mean_bottom_error_change": float(
            np.mean(
                [
                    row[
                        "bottom_error_change"
                    ]
                    for row in rows
                ]
            )
        ),
        "mean_top_token_count": float(
            np.mean(
                [
                    row[
                        "top_token_count"
                    ]
                    for row in rows
                ]
            )
        ),
        "mean_bottom_token_count": float(
            np.mean(
                [
                    row[
                        "bottom_token_count"
                    ]
                    for row in rows
                ]
            )
        ),
        "maximum_reproduction_difference": float(
            max(
                row[
                    "reproduction_difference"
                ]
                for row in rows
            )
        )
    }

    return (
        rows,
        summary
    )


def write_rows(
    path,
    rows
):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[
                    0
                ].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


def main():
    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "DEVICE:",
        device
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            BERT_PATH,
            local_files_only=True,
            use_fast=True
        )
    )

    dataset = MMSAPickleDataset(
        DATA_PATH,
        "test"
    )

    (
        raw_vision_features,
        raw_vision_masks
    ) = vision_features(
        dataset
    )

    (
        base_model,
        _
    ) = load_base_model(
        dataset,
        device
    )

    summaries = {}

    for seed in SEEDS:
        print()
        print(
            "=" * 70
        )
        print(
            "PHYSICAL DELETION SEED:",
            seed
        )

        cache = torch.load(
            QVR_ROOT
            / f"seed_{seed}.pt",
            map_location="cpu",
            weights_only=False
        )

        cache_map = (
            make_cache_map(
                cache
            )
        )

        (
            residual_model,
            residual_checkpoint
        ) = load_residual(
            seed,
            device
        )

        (
            rows,
            summary
        ) = evaluate_seed(
            seed,
            dataset,
            cache_map,
            tokenizer,
            base_model,
            residual_model,
            residual_checkpoint,
            raw_vision_features,
            raw_vision_masks,
            device
        )

        summaries[
            str(
                seed
            )
        ] = summary

        write_rows(
            OUT_ROOT
            / f"seed_{seed}_rows.csv",
            rows
        )

        (
            OUT_ROOT
            / f"seed_{seed}_summary.json"
        ).write_text(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            )
        )

    aggregate = {
        "mean_top_prediction_change": (
            mean_std(
                [
                    summaries[
                        str(seed)
                    ][
                        "mean_top_prediction_change"
                    ]
                    for seed in SEEDS
                ]
            )
        ),
        "mean_bottom_prediction_change": (
            mean_std(
                [
                    summaries[
                        str(seed)
                    ][
                        "mean_bottom_prediction_change"
                    ]
                    for seed in SEEDS
                ]
            )
        ),
        "top_bottom_change_ratio": (
            mean_std(
                [
                    summaries[
                        str(seed)
                    ][
                        "top_bottom_change_ratio"
                    ]
                    for seed in SEEDS
                ]
            )
        ),
        "fraction_top_gt_bottom": (
            mean_std(
                [
                    summaries[
                        str(seed)
                    ][
                        "fraction_top_gt_bottom"
                    ]
                    for seed in SEEDS
                ]
            )
        ),
        "top_deletion_direction_agreement": (
            mean_std(
                [
                    summaries[
                        str(seed)
                    ][
                        "top_deletion_direction_agreement"
                    ]
                    for seed in SEEDS
                ]
            )
        ),
        "qvr_vs_physical_deletion_effect_corr": (
            mean_std(
                [
                    summaries[
                        str(seed)
                    ][
                        "qvr_vs_physical_deletion_effect_corr"
                    ]
                    for seed in SEEDS
                ]
            )
        )
    }

    final = {
        "dataset": "chsims",
        "protocol": (
            "independent_physical_"
            "semantic_span_deletion"
        ),
        "ranking": (
            "seed_specific_frozen_"
            "evidence_strength_q_times_r"
        ),
        "independence": (
            "physical character-span deletion "
            "was not used to construct q/v/r; "
            "q/v/r used mask, unk, and "
            "attention-drop perturbations"
        ),
        "selection": (
            "highest-strength versus "
            "lowest-strength distinct node "
            "within each eligible test sample"
        ),
        "test_used_for_model_selection": False,
        "seeds": summaries,
        "aggregate": aggregate
    }

    out = (
        OUT_ROOT
        / "three_seed_summary.json"
    )

    out.write_text(
        json.dumps(
            final,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(
        "=" * 70
    )
    print(
        "CH-SIMS INDEPENDENT DELETION "
        "FAITHFULNESS"
    )
    print(
        json.dumps(
            final,
            indent=2,
            ensure_ascii=False
        )
    )

    print()
    print(
        "OUTPUT:",
        out
    )
    print(
        "NO MODEL SELECTION WAS PERFORMED."
    )


if __name__ == "__main__":
    main()
