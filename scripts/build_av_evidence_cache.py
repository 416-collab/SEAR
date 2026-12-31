import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.loaders.mmsa_pickle import MMSAPickleDataset
from models.bert_tav_regression import BertTAVRegression


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"
BERT_PATH = "/home/insuper/CSER_DATA/pretrained/bert-base-uncased"
B0_PATH = "outputs/baseline_bert/mosi/seed_42/checkpoint.pt"

OUT_PATH = Path(
    "data/evidence/mosi_av_evidence.pt"
)

AUDIT_PATH = Path(
    "data/evidence/mosi_av_evidence_audit.json"
)

NUM_SEGMENTS = 4


def load_b0(dataset, device):
    model = BertTAVRegression(
        bert_path=BERT_PATH,
        audio_dim=dataset.audio.shape[-1],
        vision_dim=dataset.vision.shape[-1],
        dropout=0.3
    ).to(device)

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


def encode_text(model, text_bert, device):
    x = text_bert.unsqueeze(0).to(device)

    input_ids = x[:, 0, :].long()
    attention_mask = x[:, 1, :].long()
    token_type_ids = x[:, 2, :].long()

    with torch.no_grad():
        output = model.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        ht = model.text_proj(
            output.last_hidden_state[:, 0, :]
        )

        text_score = model.text_head(
            ht
        ).squeeze(-1)

    return ht, text_score


def encode_audio(model, audio, lengths, device):
    with torch.no_grad():
        return model.audio_encoder(
            audio.to(device),
            lengths.to(device)
        )


def encode_vision(model, vision, lengths, device):
    with torch.no_grad():
        return model.vision_encoder(
            vision.to(device),
            lengths.to(device)
        )


def predict_latent(
    model,
    ht,
    text_score,
    ha,
    hv
):
    n = ha.shape[0]

    ht_batch = ht.expand(
        n,
        -1
    )

    text_batch = text_score.expand(
        n
    )

    with torch.no_grad():
        delta = model.fusion(
            torch.cat(
                [
                    ht_batch,
                    ha,
                    hv
                ],
                dim=-1
            )
        ).squeeze(-1)

        prediction = (
            text_batch
            + model.delta_scale
            * delta
        )

    return prediction


def make_segments(length, k):
    boundaries = np.linspace(
        0,
        length,
        k + 1
    ).astype(int)

    segments = []

    for index in range(k):
        start = int(
            boundaries[index]
        )

        end = int(
            boundaries[index + 1]
        )

        if end <= start:
            continue

        segments.append(
            (
                index,
                start,
                end
            )
        )

    return segments


def neighbor_replacement(
    x,
    length,
    start,
    end
):
    segment_length = (
        end - start
    )

    neighbors = []

    left_start = max(
        0,
        start - segment_length
    )

    if start > left_start:
        neighbors.append(
            x[
                left_start:start
            ]
        )

    right_end = min(
        length,
        end + segment_length
    )

    if right_end > end:
        neighbors.append(
            x[
                end:right_end
            ]
        )

    if neighbors:
        source = torch.cat(
            neighbors,
            dim=0
        )
    else:
        source = x[
            :length
        ]

    return source.mean(
        dim=0
    )


def make_perturbations(
    x,
    length,
    segments
):
    variants = []
    mapping = []

    global_mean = x[
        :length
    ].mean(
        dim=0
    )

    for segment_index, start, end in segments:
        zero = x.clone()

        zero[
            start:end
        ] = 0.0

        variants.append(
            zero
        )

        mapping.append(
            (
                segment_index,
                "zero"
            )
        )

        mean = x.clone()

        mean[
            start:end
        ] = global_mean

        variants.append(
            mean
        )

        mapping.append(
            (
                segment_index,
                "mean"
            )
        )

        neighbor_value = (
            neighbor_replacement(
                x,
                length,
                start,
                end
            )
        )

        neighbor = x.clone()

        neighbor[
            start:end
        ] = neighbor_value

        variants.append(
            neighbor
        )

        mapping.append(
            (
                segment_index,
                "neighbor"
            )
        )

    return (
        torch.stack(
            variants
        ),
        mapping
    )


def encode_segments(
    encoder,
    x,
    segments,
    device
):
    pieces = []

    lengths = []

    for _, start, end in segments:
        piece = x[
            start:end
        ]

        pieces.append(
            piece
        )

        lengths.append(
            end - start
        )

    padded = pad_sequence(
        pieces,
        batch_first=True
    )

    length_tensor = torch.tensor(
        lengths,
        dtype=torch.long
    )

    with torch.no_grad():
        encoded = encoder(
            padded.to(device),
            length_tensor.to(device)
        )

    return encoded.detach().cpu()


def reliability(effects):
    x = np.asarray(
        effects,
        dtype=float
    )

    active = np.abs(
        x
    ) >= 0.005

    coverage = float(
        np.mean(
            active
        )
    )

    if not np.any(
        active
    ):
        return 0.0

    active_values = x[
        active
    ]

    signs = np.sign(
        active_values
    )

    sign_agreement = float(
        abs(
            signs.mean()
        )
    )

    center = float(
        np.median(
            x
        )
    )

    magnitude = float(
        np.median(
            np.abs(
                x
            )
        )
    )

    dispersion = float(
        np.median(
            np.abs(
                x - center
            )
        )
    )

    stability = math.exp(
        -dispersion
        / (
            magnitude
            + 0.02
        )
    )

    score = (
        coverage
        * sign_agreement
        * stability
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0
        )
    )


def build_nodes(
    modality,
    segments,
    embeddings,
    effects
):
    nodes = []

    for position, (
        segment_index,
        start,
        end
    ) in enumerate(
        segments
    ):
        values = effects[
            segment_index
        ]

        perturbation_effects = [
            values[
                "zero"
            ],
            values[
                "mean"
            ],
            values[
                "neighbor"
            ]
        ]

        robust_effect = float(
            np.median(
                perturbation_effects
            )
        )

        robust_abs = float(
            np.median(
                np.abs(
                    perturbation_effects
                )
            )
        )

        r = reliability(
            perturbation_effects
        )

        nodes.append(
            {
                "modality": modality,
                "segment_index": int(
                    segment_index
                ),
                "start": int(
                    start
                ),
                "end": int(
                    end
                ),
                "zero_effect": float(
                    values[
                        "zero"
                    ]
                ),
                "mean_effect": float(
                    values[
                        "mean"
                    ]
                ),
                "neighbor_effect": float(
                    values[
                        "neighbor"
                    ]
                ),
                "robust_effect": (
                    robust_effect
                ),
                "robust_absolute_effect": (
                    robust_abs
                ),
                "reliability": r,
                "embedding": embeddings[
                    position
                ].to(
                    torch.float16
                )
            }
        )

    return nodes


def process_split(
    split,
    model,
    device
):
    dataset = MMSAPickleDataset(
        DATA_PATH,
        split
    )

    samples = []

    for index in range(
        len(
            dataset
        )
    ):
        item = dataset[
            index
        ]

        audio = item[
            "audio"
        ].float()

        vision = item[
            "vision"
        ].float()

        audio_length = int(
            item[
                "audio_length"
            ]
        )

        vision_length = int(
            item[
                "vision_length"
            ]
        )

        ht, text_score = encode_text(
            model,
            item[
                "text_bert"
            ],
            device
        )

        ha = encode_audio(
            model,
            audio.unsqueeze(
                0
            ),
            torch.tensor(
                [
                    audio_length
                ]
            ),
            device
        )

        hv = encode_vision(
            model,
            vision.unsqueeze(
                0
            ),
            torch.tensor(
                [
                    vision_length
                ]
            ),
            device
        )

        base_prediction = float(
            predict_latent(
                model,
                ht,
                text_score,
                ha,
                hv
            )[0].cpu()
        )

        audio_segments = make_segments(
            audio_length,
            NUM_SEGMENTS
        )

        vision_segments = make_segments(
            vision_length,
            NUM_SEGMENTS
        )

        audio_variants, audio_mapping = (
            make_perturbations(
                audio,
                audio_length,
                audio_segments
            )
        )

        vision_variants, vision_mapping = (
            make_perturbations(
                vision,
                vision_length,
                vision_segments
            )
        )

        audio_lengths = torch.full(
            (
                audio_variants.shape[0],
            ),
            audio_length,
            dtype=torch.long
        )

        vision_lengths = torch.full(
            (
                vision_variants.shape[0],
            ),
            vision_length,
            dtype=torch.long
        )

        audio_latents = encode_audio(
            model,
            audio_variants,
            audio_lengths,
            device
        )

        vision_latents = encode_vision(
            model,
            vision_variants,
            vision_lengths,
            device
        )

        hv_audio = hv.expand(
            audio_latents.shape[0],
            -1
        )

        ha_vision = ha.expand(
            vision_latents.shape[0],
            -1
        )

        audio_predictions = predict_latent(
            model,
            ht,
            text_score,
            audio_latents,
            hv_audio
        ).cpu()

        vision_predictions = predict_latent(
            model,
            ht,
            text_score,
            ha_vision,
            vision_latents
        ).cpu()

        audio_effects = {
            segment_index: {}
            for segment_index, _, _
            in audio_segments
        }

        for prediction, mapping in zip(
            audio_predictions,
            audio_mapping
        ):
            segment_index, name = mapping

            audio_effects[
                segment_index
            ][
                name
            ] = (
                base_prediction
                - float(
                    prediction
                )
            )

        vision_effects = {
            segment_index: {}
            for segment_index, _, _
            in vision_segments
        }

        for prediction, mapping in zip(
            vision_predictions,
            vision_mapping
        ):
            segment_index, name = mapping

            vision_effects[
                segment_index
            ][
                name
            ] = (
                base_prediction
                - float(
                    prediction
                )
            )

        audio_embeddings = encode_segments(
            model.audio_encoder,
            audio,
            audio_segments,
            device
        )

        vision_embeddings = encode_segments(
            model.vision_encoder,
            vision,
            vision_segments,
            device
        )

        audio_nodes = build_nodes(
            "audio",
            audio_segments,
            audio_embeddings,
            audio_effects
        )

        vision_nodes = build_nodes(
            "vision",
            vision_segments,
            vision_embeddings,
            vision_effects
        )

        for node in audio_nodes:
            node[
                "start_fraction"
            ] = (
                node[
                    "start"
                ]
                / audio_length
            )

            node[
                "end_fraction"
            ] = (
                node[
                    "end"
                ]
                / audio_length
            )

        for node in vision_nodes:
            node[
                "start_fraction"
            ] = (
                node[
                    "start"
                ]
                / vision_length
            )

            node[
                "end_fraction"
            ] = (
                node[
                    "end"
                ]
                / vision_length
            )

        samples.append(
            {
                "id": item[
                    "id"
                ],
                "base_prediction": (
                    base_prediction
                ),
                "audio_nodes": (
                    audio_nodes
                ),
                "vision_nodes": (
                    vision_nodes
                )
            }
        )

    return samples


def collect_modality(
    samples,
    modality
):
    key = (
        modality
        + "_nodes"
    )

    return [
        node
        for sample in samples
        for node in sample[
            key
        ]
    ]


def train_tau(
    samples,
    modality
):
    nodes = collect_modality(
        samples,
        modality
    )

    values = np.asarray(
        [
            node[
                "robust_absolute_effect"
            ]
            for node in nodes
        ],
        dtype=float
    )

    tau = float(
        np.median(
            values
        )
    )

    return max(
        tau,
        0.005
    )


def add_qvr(
    samples,
    modality,
    tau
):
    key = (
        modality
        + "_nodes"
    )

    for sample in samples:
        for node in sample[
            key
        ]:
            robust_abs = node[
                "robust_absolute_effect"
            ]

            robust_effect = node[
                "robust_effect"
            ]

            q = (
                1.0
                - math.exp(
                    -robust_abs
                    / tau
                )
            )

            v = math.tanh(
                robust_effect
                / tau
            )

            r = node[
                "reliability"
            ]

            node[
                "q"
            ] = float(
                q
            )

            node[
                "v"
            ] = float(
                v
            )

            node[
                "r"
            ] = float(
                r
            )

            node[
                "evidence_strength"
            ] = float(
                q * r
            )

            node[
                "signed_contribution"
            ] = float(
                q
                * r
                * v
            )


def modality_stats(
    samples,
    modality
):
    nodes = collect_modality(
        samples,
        modality
    )

    robust_abs = np.asarray(
        [
            node[
                "robust_absolute_effect"
            ]
            for node in nodes
        ],
        dtype=float
    )

    reliability_values = np.asarray(
        [
            node[
                "r"
            ]
            for node in nodes
        ],
        dtype=float
    )

    q_values = np.asarray(
        [
            node[
                "q"
            ]
            for node in nodes
        ],
        dtype=float
    )

    v_values = np.asarray(
        [
            node[
                "v"
            ]
            for node in nodes
        ],
        dtype=float
    )

    return {
        "nodes": int(
            len(
                nodes
            )
        ),
        "mean_robust_absolute_effect": float(
            robust_abs.mean()
        ),
        "median_robust_absolute_effect": float(
            np.median(
                robust_abs
            )
        ),
        "mean_r": float(
            reliability_values.mean()
        ),
        "median_r": float(
            np.median(
                reliability_values
            )
        ),
        "fraction_r_ge_050": float(
            np.mean(
                reliability_values
                >= 0.50
            )
        ),
        "fraction_r_ge_075": float(
            np.mean(
                reliability_values
                >= 0.75
            )
        ),
        "mean_q": float(
            q_values.mean()
        ),
        "mean_abs_v": float(
            np.abs(
                v_values
            ).mean()
        )
    }


def serializable_node(node):
    result = dict(
        node
    )

    result.pop(
        "embedding",
        None
    )

    return result


def strongest_examples(
    samples,
    modality,
    n=10
):
    key = (
        modality
        + "_nodes"
    )

    rows = []

    for sample in samples:
        for node in sample[
            key
        ]:
            rows.append(
                {
                    "id": sample[
                        "id"
                    ],
                    **serializable_node(
                        node
                    )
                }
            )

    rows = sorted(
        rows,
        key=lambda item: (
            item[
                "evidence_strength"
            ]
        ),
        reverse=True
    )

    return rows[
        :n
    ]


device = torch.device(
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)


train_dataset = MMSAPickleDataset(
    DATA_PATH,
    "train"
)


model = load_b0(
    train_dataset,
    device
)


splits = {}


for split in [
    "train",
    "valid",
    "test"
]:
    print(
        "PROCESSING:",
        split
    )

    splits[
        split
    ] = process_split(
        split,
        model,
        device
    )


audio_tau = train_tau(
    splits[
        "train"
    ],
    "audio"
)


vision_tau = train_tau(
    splits[
        "train"
    ],
    "vision"
)


for split in [
    "train",
    "valid",
    "test"
]:
    add_qvr(
        splits[
            split
        ],
        "audio",
        audio_tau
    )

    add_qvr(
        splits[
            split
        ],
        "vision",
        vision_tau
    )


stats = {}


for split in [
    "train",
    "valid",
    "test"
]:
    stats[
        split
    ] = {
        "audio": modality_stats(
            splits[
                split
            ],
            "audio"
        ),
        "vision": modality_stats(
            splits[
                split
            ],
            "vision"
        )
    }


OUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


torch.save(
    {
        "protocol": (
            "four_quartile_av_segments_three_perturbation_consensus"
        ),
        "num_segments": NUM_SEGMENTS,
        "perturbations": [
            "zero",
            "utterance_mean",
            "neighbor_mean"
        ],
        "audio_tau": (
            audio_tau
        ),
        "vision_tau": (
            vision_tau
        ),
        "splits": splits
    },
    OUT_PATH
)


audit = {
    "audio_tau": audio_tau,
    "vision_tau": vision_tau,
    "stats": stats,
    "strongest_audio_examples": (
        strongest_examples(
            splits[
                "train"
            ],
            "audio"
        )
    ),
    "strongest_vision_examples": (
        strongest_examples(
            splits[
                "train"
            ],
            "vision"
        )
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


print()
print(
    "TRAIN AUDIO TAU:",
    f"{audio_tau:.6f}"
)

print(
    "TRAIN VISION TAU:",
    f"{vision_tau:.6f}"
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
    "STRONGEST AUDIO"
)

for row in audit[
    "strongest_audio_examples"
]:
    print(
        row[
            "id"
        ],
        "| segment=",
        row[
            "segment_index"
        ],
        "| effect=",
        f"{row['robust_effect']:.4f}",
        "| q=",
        f"{row['q']:.3f}",
        "v=",
        f"{row['v']:.3f}",
        "r=",
        f"{row['r']:.3f}"
    )

print()
print(
    "STRONGEST VISION"
)

for row in audit[
    "strongest_vision_examples"
]:
    print(
        row[
            "id"
        ],
        "| segment=",
        row[
            "segment_index"
        ],
        "| effect=",
        f"{row['robust_effect']:.4f}",
        "| q=",
        f"{row['q']:.3f}",
        "v=",
        f"{row['v']:.3f}",
        "r=",
        f"{row['r']:.3f}"
    )

print()
print(
    "OUTPUT:",
    OUT_PATH
)

print(
    "AUDIT:",
    AUDIT_PATH
)
