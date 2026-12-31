import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from models.bert_tav_regression import BertTAVRegression


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
INPUT_PATH = "data/evidence/mosi_counterfactual_evidence.pt"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"
B0_PATH = "outputs/baseline_bert/mosi/seed_42/checkpoint.pt"

OUTPUT_PATH = Path(
    "data/evidence/mosi_robust_evidence.pt"
)

AUDIT_PATH = Path(
    "data/evidence/mosi_robust_evidence_audit.json"
)


def load_b0(
    dataset,
    device
):
    model = BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=dataset.audio.shape[-1],
        vision_dim=dataset.vision.shape[-1],
        dropout=0.3
    ).to(
        device
    )

    checkpoint = torch.load(
        B0_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    model.eval()

    return model


def predict_variants(
    model,
    item,
    variants,
    device
):
    count = variants.shape[0]

    audio = item[
        "audio"
    ].unsqueeze(
        0
    ).repeat(
        count,
        1,
        1
    ).to(
        device
    )

    vision = item[
        "vision"
    ].unsqueeze(
        0
    ).repeat(
        count,
        1,
        1
    ).to(
        device
    )

    audio_length = item[
        "audio_length"
    ].reshape(
        1
    ).repeat(
        count
    ).to(
        device
    )

    vision_length = item[
        "vision_length"
    ].reshape(
        1
    ).repeat(
        count
    ).to(
        device
    )

    with torch.no_grad():
        prediction = model(
            variants.to(
                device
            ),
            audio,
            vision,
            audio_length,
            vision_length
        )

    return prediction.detach().cpu()


def reliability_from_effects(
    effects
):
    effects = np.asarray(
        effects,
        dtype=float
    )

    active = np.abs(
        effects
    ) >= 0.01

    coverage = float(
        np.mean(
            active
        )
    )

    if not np.any(
        active
    ):
        return 0.0

    active_effects = effects[
        active
    ]

    signs = np.sign(
        active_effects
    )

    sign_agreement = float(
        abs(
            signs.mean()
        )
    )

    center = float(
        np.median(
            effects
        )
    )

    magnitude = float(
        np.median(
            np.abs(
                effects
            )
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

    reliability = (
        coverage
        * sign_agreement
        * stability
    )

    return float(
        np.clip(
            reliability,
            0.0,
            1.0
        )
    )


def process_split(
    split,
    cached_samples,
    model,
    tokenizer,
    device
):
    dataset = MMSAPickleDataset(
        DATA_PATH,
        split
    )

    output = []

    robust_abs_values = []
    reliability_values = []

    for index, cached in enumerate(
        cached_samples
    ):
        item = dataset[
            index
        ]

        nodes = cached[
            "metadata"
        ]

        stored = item[
            "text_bert"
        ].long()

        variants = []

        for node in nodes:
            token_indices = node[
                "token_indices"
            ]

            unk = stored.clone()

            unk[
                0,
                token_indices
            ] = int(
                tokenizer.unk_token_id
            )

            drop = stored.clone()

            drop[
                0,
                token_indices
            ] = int(
                tokenizer.pad_token_id
            )

            drop[
                1,
                token_indices
            ] = 0

            variants.append(
                unk
            )

            variants.append(
                drop
            )

        if variants:
            variants = torch.stack(
                variants
            )

            predictions = predict_variants(
                model,
                item,
                variants,
                device
            )
        else:
            predictions = torch.empty(
                0
            )

        metadata = []
        scalar_features = []

        for node_index, node in enumerate(
            nodes
        ):
            base_prediction = float(
                node[
                    "base_prediction"
                ]
            )

            mask_prediction = float(
                node[
                    "masked_prediction"
                ]
            )

            unk_prediction = float(
                predictions[
                    node_index * 2
                ]
            )

            drop_prediction = float(
                predictions[
                    node_index * 2 + 1
                ]
            )

            mask_effect = (
                base_prediction
                - mask_prediction
            )

            unk_effect = (
                base_prediction
                - unk_prediction
            )

            drop_effect = (
                base_prediction
                - drop_prediction
            )

            effects = np.asarray(
                [
                    mask_effect,
                    unk_effect,
                    drop_effect
                ],
                dtype=float
            )

            robust_effect = float(
                np.median(
                    effects
                )
            )

            robust_absolute_effect = float(
                np.median(
                    np.abs(
                        effects
                    )
                )
            )

            reliability = (
                reliability_from_effects(
                    effects
                )
            )

            robust_abs_values.append(
                robust_absolute_effect
            )

            reliability_values.append(
                reliability
            )

            new_node = dict(
                node
            )

            new_node[
                "mask_effect"
            ] = float(
                mask_effect
            )

            new_node[
                "unk_effect"
            ] = float(
                unk_effect
            )

            new_node[
                "drop_effect"
            ] = float(
                drop_effect
            )

            new_node[
                "robust_effect"
            ] = robust_effect

            new_node[
                "robust_absolute_effect"
            ] = robust_absolute_effect

            new_node[
                "perturbation_reliability"
            ] = reliability

            metadata.append(
                new_node
            )

            old_scalar = cached[
                "scalar_features"
            ][
                node_index
            ].float()

            support_norm = float(
                old_scalar[
                    2
                ]
            )

            seen_train = float(
                old_scalar[
                    3
                ]
            )

            scalar_features.append(
                [
                    float(
                        mask_effect
                    ),
                    float(
                        unk_effect
                    ),
                    float(
                        drop_effect
                    ),
                    robust_effect,
                    robust_absolute_effect,
                    reliability,
                    support_norm,
                    seen_train
                ]
            )

        if scalar_features:
            scalar_tensor = torch.tensor(
                scalar_features,
                dtype=torch.float32
            )
        else:
            scalar_tensor = torch.empty(
                0,
                8,
                dtype=torch.float32
            )

        output.append(
            {
                "id": cached[
                    "id"
                ],
                "target_embedding": cached[
                    "target_embedding"
                ],
                "span_embeddings": cached[
                    "span_embeddings"
                ],
                "scalar_features": scalar_tensor,
                "type_ids": cached[
                    "type_ids"
                ],
                "metadata": metadata
            }
        )

    robust_abs_values = np.asarray(
        robust_abs_values,
        dtype=float
    )

    reliability_values = np.asarray(
        reliability_values,
        dtype=float
    )

    return (
        output,
        robust_abs_values,
        reliability_values
    )


def add_qvr(
    samples,
    tau
):
    q_values = []
    v_values = []
    r_values = []

    for sample in samples:
        scalars = sample[
            "scalar_features"
        ]

        if scalars.shape[
            0
        ] == 0:
            sample[
                "q"
            ] = torch.empty(
                0,
                dtype=torch.float32
            )

            sample[
                "v"
            ] = torch.empty(
                0,
                dtype=torch.float32
            )

            sample[
                "r"
            ] = torch.empty(
                0,
                dtype=torch.float32
            )

            continue

        robust_effect = scalars[
            :,
            3
        ]

        robust_abs = scalars[
            :,
            4
        ]

        reliability = scalars[
            :,
            5
        ]

        q = (
            1.0
            - torch.exp(
                -robust_abs
                / tau
            )
        )

        v = torch.tanh(
            robust_effect
            / tau
        )

        r = reliability.clamp(
            0.0,
            1.0
        )

        sample[
            "q"
        ] = q

        sample[
            "v"
        ] = v

        sample[
            "r"
        ] = r

        for index, node in enumerate(
            sample[
                "metadata"
            ]
        ):
            node[
                "relevance_q"
            ] = float(
                q[
                    index
                ]
            )

            node[
                "valence_v"
            ] = float(
                v[
                    index
                ]
            )

            node[
                "reliability_r"
            ] = float(
                r[
                    index
                ]
            )

            node[
                "evidence_strength"
            ] = float(
                q[
                    index
                ]
                * r[
                    index
                ]
            )

            node[
                "signed_contribution"
            ] = float(
                q[
                    index
                ]
                * r[
                    index
                ]
                * v[
                    index
                ]
            )

        q_values.extend(
            q.tolist()
        )

        v_values.extend(
            v.tolist()
        )

        r_values.extend(
            r.tolist()
        )

    return {
        "mean_q": float(
            np.mean(
                q_values
            )
            if q_values
            else 0.0
        ),
        "mean_abs_v": float(
            np.mean(
                np.abs(
                    v_values
                )
            )
            if v_values
            else 0.0
        ),
        "mean_r": float(
            np.mean(
                r_values
            )
            if r_values
            else 0.0
        ),
        "median_r": float(
            np.median(
                r_values
            )
            if r_values
            else 0.0
        ),
        "fraction_r_ge_050": float(
            np.mean(
                np.asarray(
                    r_values
                )
                >= 0.50
            )
            if r_values
            else 0.0
        ),
        "fraction_r_ge_075": float(
            np.mean(
                np.asarray(
                    r_values
                )
                >= 0.75
            )
            if r_values
            else 0.0
        )
    }


def make_stats(
    robust_abs,
    reliability,
    qvr
):
    return {
        "nodes": int(
            len(
                robust_abs
            )
        ),
        "mean_robust_absolute_effect": float(
            robust_abs.mean()
            if len(
                robust_abs
            )
            else 0.0
        ),
        "median_robust_absolute_effect": float(
            np.median(
                robust_abs
            )
            if len(
                robust_abs
            )
            else 0.0
        ),
        "mean_perturbation_reliability": float(
            reliability.mean()
            if len(
                reliability
            )
            else 0.0
        ),
        "median_perturbation_reliability": float(
            np.median(
                reliability
            )
            if len(
                reliability
            )
            else 0.0
        ),
        **qvr
    }


def collect_examples(
    samples,
    reverse
):
    rows = []

    for sample in samples:
        for node in sample[
            "metadata"
        ]:
            rows.append(
                {
                    "id": sample[
                        "id"
                    ],
                    **node
                }
            )

    rows = sorted(
        rows,
        key=lambda x: x[
            "reliability_r"
        ],
        reverse=reverse
    )

    return rows[
        :15
    ]


device = torch.device(
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)


cache = torch.load(
    INPUT_PATH,
    map_location="cpu",
    weights_only=False
)


train_dataset = MMSAPickleDataset(
    DATA_PATH,
    "train"
)


model = load_b0(
    train_dataset,
    device
)


from transformers import AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained(
    BERT_PATH,
    local_files_only=True,
    use_fast=True
)


processed = {}
raw_statistics = {}


for split in [
    "train",
    "valid",
    "test"
]:
    (
        processed[
            split
        ],
        robust_abs,
        reliability
    ) = process_split(
        split,
        cache[
            "splits"
        ][
            split
        ],
        model,
        tokenizer,
        device
    )

    raw_statistics[
        split
    ] = {
        "robust_abs": robust_abs,
        "reliability": reliability
    }


train_abs = raw_statistics[
    "train"
][
    "robust_abs"
]


tau = float(
    np.median(
        train_abs
    )
)


tau = max(
    tau,
    0.05
)


stats = {}


for split in [
    "train",
    "valid",
    "test"
]:
    qvr = add_qvr(
        processed[
            split
        ],
        tau
    )

    stats[
        split
    ] = make_stats(
        raw_statistics[
            split
        ][
            "robust_abs"
        ],
        raw_statistics[
            split
        ][
            "reliability"
        ],
        qvr
    )


OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


torch.save(
    {
        "protocol": (
            "three_perturbation_consensus_evidence"
        ),
        "perturbations": [
            "mask",
            "unk",
            "attention_drop"
        ],
        "tau_source": (
            "train_median_robust_absolute_effect"
        ),
        "tau": tau,
        "q_definition": (
            "1-exp(-robust_abs/tau)"
        ),
        "v_definition": (
            "tanh(robust_effect/tau)"
        ),
        "r_definition": (
            "perturbation_sign_magnitude_stability"
        ),
        "scalar_feature_order": [
            "mask_effect",
            "unk_effect",
            "drop_effect",
            "robust_effect",
            "robust_absolute_effect",
            "perturbation_reliability",
            "train_support_norm",
            "seen_in_train"
        ],
        "splits": processed
    },
    OUTPUT_PATH
)


high_reliability = collect_examples(
    processed[
        "train"
    ],
    True
)


low_reliability = collect_examples(
    processed[
        "train"
    ],
    False
)


audit = {
    "tau": tau,
    "stats": stats,
    "high_reliability_examples": (
        high_reliability
    ),
    "low_reliability_examples": (
        low_reliability
    )
}


with AUDIT_PATH.open(
    "w"
) as f:
    json.dump(
        audit,
        f,
        indent=2
    )


print(
    "TRAIN-ONLY TAU:",
    f"{tau:.6f}"
)


print()


print(
    json.dumps(
        stats,
        indent=2
    )
)


print()
print(
    "HIGH RELIABILITY"
)


for node in high_reliability[
    :10
]:
    print(
        node[
            "id"
        ],
        "|",
        node[
            "surface"
        ],
        "->",
        node[
            "canonical"
        ],
        "| mask=",
        f"{node['mask_effect']:.3f}",
        "unk=",
        f"{node['unk_effect']:.3f}",
        "drop=",
        f"{node['drop_effect']:.3f}",
        "| q=",
        f"{node['relevance_q']:.3f}",
        "v=",
        f"{node['valence_v']:.3f}",
        "r=",
        f"{node['reliability_r']:.3f}"
    )


print()
print(
    "LOW RELIABILITY"
)


for node in low_reliability[
    :10
]:
    print(
        node[
            "id"
        ],
        "|",
        node[
            "surface"
        ],
        "->",
        node[
            "canonical"
        ],
        "| mask=",
        f"{node['mask_effect']:.3f}",
        "unk=",
        f"{node['unk_effect']:.3f}",
        "drop=",
        f"{node['drop_effect']:.3f}",
        "| q=",
        f"{node['relevance_q']:.3f}",
        "v=",
        f"{node['valence_v']:.3f}",
        "r=",
        f"{node['reliability_r']:.3f}"
    )


print()
print(
    "OUTPUT:",
    OUTPUT_PATH
)

print(
    "AUDIT:",
    AUDIT_PATH
)
