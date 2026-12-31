import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_cser_core import (
    CSEREvidenceDataset,
    make_collate,
    move_batch
)

from scripts.train_text_conditioned_nonverbal_suite import (
    train_mode,
    make_model,
    forward_mode
)


class Args:
    gpu = 0
    batch_size = 32
    epochs = 40
    patience = 8
    lr = 1e-4
    weight_decay = 1e-4
    seed = 42


SEEDS = [
    1,
    12,
    42,
    111,
    2026
]


def selector_analysis(
    model,
    loader,
    device
):
    model.eval()

    rows = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(
                batch,
                device
            )

            output = forward_mode(
                model,
                batch,
                "vision_reference"
            )

            prediction = (
                output[
                    "prediction"
                ]
                .cpu()
                .numpy()
            )

            base = (
                batch[
                    "base_prediction"
                ]
                .cpu()
                .numpy()
            )

            label = (
                batch[
                    "label"
                ]
                .cpu()
                .numpy()
            )

            weights = (
                output[
                    "modality_weights"
                ]
                .cpu()
                .numpy()
            )

            correction = (
                output[
                    "correction"
                ]
                .cpu()
                .numpy()
            )

            for i in range(
                len(
                    label
                )
            ):
                base_error = abs(
                    float(
                        label[i]
                    )
                    - float(
                        base[i]
                    )
                )

                model_error = abs(
                    float(
                        label[i]
                    )
                    - float(
                        prediction[i]
                    )
                )

                utility = (
                    base_error
                    - model_error
                )

                rows.append(
                    {
                        "vision_weight": float(
                            weights[
                                i,
                                2
                            ]
                        ),
                        "null_weight": float(
                            weights[
                                i,
                                0
                            ]
                        ),
                        "utility": float(
                            utility
                        ),
                        "helpful": bool(
                            utility > 0
                        ),
                        "correction": float(
                            correction[
                                i
                            ]
                        ),
                        "base_error": float(
                            base_error
                        ),
                        "model_error": float(
                            model_error
                        )
                    }
                )

    vision_weight = np.asarray(
        [
            row[
                "vision_weight"
            ]
            for row in rows
        ],
        dtype=float
    )

    utility = np.asarray(
        [
            row[
                "utility"
            ]
            for row in rows
        ],
        dtype=float
    )

    helpful = utility > 0

    if (
        np.std(
            vision_weight
        ) > 0
        and np.std(
            utility
        ) > 0
    ):
        correlation = float(
            np.corrcoef(
                vision_weight,
                utility
            )[0, 1]
        )
    else:
        correlation = 0.0

    q25 = float(
        np.quantile(
            vision_weight,
            0.25
        )
    )

    q75 = float(
        np.quantile(
            vision_weight,
            0.75
        )
    )

    low = (
        vision_weight
        <= q25
    )

    high = (
        vision_weight
        >= q75
    )

    result = {
        "samples": len(
            rows
        ),
        "mean_utility": float(
            utility.mean()
        ),
        "median_utility": float(
            np.median(
                utility
            )
        ),
        "helpful_fraction": float(
            helpful.mean()
        ),
        "vision_weight_utility_corr": (
            correlation
        ),
        "mean_vision_weight": float(
            vision_weight.mean()
        ),
        "mean_weight_helpful": float(
            vision_weight[
                helpful
            ].mean()
            if helpful.any()
            else 0.0
        ),
        "mean_weight_harmful": float(
            vision_weight[
                ~helpful
            ].mean()
            if (
                ~helpful
            ).any()
            else 0.0
        ),
        "low_weight_mean_utility": float(
            utility[
                low
            ].mean()
        ),
        "high_weight_mean_utility": float(
            utility[
                high
            ].mean()
        ),
        "q25_vision_weight": q25,
        "q75_vision_weight": q75
    }

    return result


def print_context_schema():
    path = Path(
        "data/context/mosi_candidates_v3.json"
    )

    print()
    print(
        "=" * 72
    )

    print(
        "CONTEXT CANDIDATE SCHEMA"
    )

    print(
        "=" * 72
    )

    if not path.exists():
        print(
            "CONTEXT FILE NOT FOUND:",
            path
        )

        return

    with path.open(
        "r"
    ) as f:
        data = json.load(
            f
        )

    print(
        "TOP LEVEL TYPE:",
        type(
            data
        ).__name__
    )

    if isinstance(
        data,
        dict
    ):
        print(
            "TOP LEVEL KEYS:",
            list(
                data.keys()
            )[
                :20
            ]
        )

        if "train" in data:
            train = data[
                "train"
            ]

            print(
                "TRAIN TYPE:",
                type(
                    train
                ).__name__
            )

            if isinstance(
                train,
                list
            ):
                print(
                    "TRAIN LENGTH:",
                    len(
                        train
                    )
                )

                if train:
                    print(
                        "FIRST TRAIN ENTRY:"
                    )

                    print(
                        json.dumps(
                            train[
                                0
                            ],
                            indent=2
                        )[
                            :6000
                        ]
                    )

            elif isinstance(
                train,
                dict
            ):
                print(
                    "TRAIN KEYS SAMPLE:",
                    list(
                        train.keys()
                    )[
                        :10
                    ]
                )

                if train:
                    key = next(
                        iter(
                            train
                        )
                    )

                    print(
                        "FIRST TRAIN KEY:",
                        key
                    )

                    print(
                        "FIRST TRAIN VALUE:"
                    )

                    print(
                        json.dumps(
                            train[
                                key
                            ],
                            indent=2
                        )[
                            :6000
                        ]
                    )

        else:
            first_key = next(
                iter(
                    data
                ),
                None
            )

            if first_key is not None:
                print(
                    "FIRST KEY:",
                    first_key
                )

                print(
                    "FIRST VALUE:"
                )

                print(
                    json.dumps(
                        data[
                            first_key
                        ],
                        indent=2
                    )[
                        :6000
                    ]
                )

    elif isinstance(
        data,
        list
    ):
        print(
            "LENGTH:",
            len(
                data
            )
        )

        if data:
            print(
                "FIRST ENTRY:"
            )

            print(
                json.dumps(
                    data[
                        0
                    ],
                    indent=2
                )[
                    :6000
                ]
            )


device = torch.device(
    "cuda:0"
)


train_dataset = CSEREvidenceDataset(
    "train"
)

valid_dataset = CSEREvidenceDataset(
    "valid"
)


collate = make_collate(
    train_dataset.text_dim,
    train_dataset.audio_dim,
    train_dataset.vision_dim
)


valid_loader = DataLoader(
    valid_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    collate_fn=collate
)


results = {}


print(
    "=" * 72
)

print(
    "VISION CORE MULTI-INITIALIZATION VALIDATION"
)

print(
    "=" * 72
)


for seed in SEEDS:
    args = Args()

    args.seed = seed

    summary = train_mode(
        "vision_reference",
        train_dataset,
        valid_loader,
        collate,
        device,
        args
    )

    validation = summary[
        "validation"
    ]

    gain = (
        validation[
            "base_mae"
        ]
        - validation[
            "mae"
        ]
    )

    results[
        str(
            seed
        )
    ] = {
        "best_epoch": summary[
            "best_epoch"
        ],
        "mae": validation[
            "mae"
        ],
        "base_mae": validation[
            "base_mae"
        ],
        "corr": validation[
            "corr"
        ],
        "acc2": validation[
            "acc2_nonzero"
        ],
        "gain": gain,
        "checkpoint": summary[
            "checkpoint"
        ]
    }

    print()
    print(
        "SEED RESULT:",
        seed,
        "MAE=",
        f"{validation['mae']:.6f}",
        "GAIN=",
        f"{gain:+.6f}",
        "EPOCH=",
        summary[
            "best_epoch"
        ]
    )


gains = np.asarray(
    [
        value[
            "gain"
        ]
        for value in results.values()
    ],
    dtype=float
)


maes = np.asarray(
    [
        value[
            "mae"
        ]
        for value in results.values()
    ],
    dtype=float
)


wins = int(
    np.sum(
        gains > 0
    )
)


meaningful_wins = int(
    np.sum(
        gains >= 0.001
    )
)


mean_gain = float(
    gains.mean()
)


std_gain = float(
    gains.std(
        ddof=1
    )
)


mean_mae = float(
    maes.mean()
)


std_mae = float(
    maes.std(
        ddof=1
    )
)


stable = bool(
    mean_gain >= 0.001
    and wins >= 4
)


seed42_checkpoint = results[
    "42"
][
    "checkpoint"
]


checkpoint = torch.load(
    seed42_checkpoint,
    map_location=device,
    weights_only=False
)


model = make_model(
    train_dataset,
    device
)


model.load_state_dict(
    checkpoint[
        "model"
    ]
)


selector = selector_analysis(
    model,
    valid_loader,
    device
)


final = {
    "protocol": (
        "same_seed42_b0_five_second_stage_initializations"
    ),
    "seeds": SEEDS,
    "results": results,
    "mean_validation_mae": mean_mae,
    "std_validation_mae": std_mae,
    "mean_gain": mean_gain,
    "std_gain": std_gain,
    "wins_vs_b0": wins,
    "meaningful_wins_ge_0_001": (
        meaningful_wins
    ),
    "stable_architecture_candidate": (
        stable
    ),
    "selector_analysis_seed42_validation": (
        selector
    )
}


output_path = Path(
    "outputs/cser_text_conditioned/mosi/vision_reference_stability.json"
)


output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)


with output_path.open(
    "w"
) as f:
    json.dump(
        final,
        f,
        indent=2
    )


print()
print(
    "=" * 72
)

print(
    "VISION CORE STABILITY DECISION"
)

print(
    "=" * 72
)

print(
    "MEAN VAL MAE:",
    f"{mean_mae:.6f}"
)

print(
    "STD VAL MAE:",
    f"{std_mae:.6f}"
)

print(
    "MEAN GAIN:",
    f"{mean_gain:+.6f}"
)

print(
    "STD GAIN:",
    f"{std_gain:.6f}"
)

print(
    "WINS VS B0:",
    f"{wins}/5"
)

print(
    "GAINS >= 0.001:",
    f"{meaningful_wins}/5"
)

print(
    "STABLE CANDIDATE:",
    stable
)


print()
print(
    "SELECTOR UTILITY ANALYSIS"
)


for key, value in selector.items():
    if isinstance(
        value,
        float
    ):
        print(
            key,
            "=",
            f"{value:.6f}"
        )

    else:
        print(
            key,
            "=",
            value
        )


print()
print(
    "OUTPUT:",
    output_path
)


print_context_schema()
