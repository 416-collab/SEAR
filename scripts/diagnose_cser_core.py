import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cser_core import CSERCore
from scripts.train_cser_core import (
    CSEREvidenceDataset,
    make_collate,
    move_batch,
    metrics
)


CHECKPOINT = "outputs/cser_core/mosi/seed_42/checkpoint.pt"


def evaluate(
    model,
    loader,
    device,
    mode
):
    model.eval()

    predictions = []
    labels = []
    bases = []

    raw_corrections = []
    effective_corrections = []

    text_gates = []
    audio_gates = []
    vision_gates = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch(
                batch,
                device
            )

            text_mask = batch[
                "text_mask"
            ].clone()

            audio_mask = batch[
                "audio_mask"
            ].clone()

            vision_mask = batch[
                "vision_mask"
            ].clone()

            if mode == "text_only":
                audio_mask[:] = False
                vision_mask[:] = False

            elif mode == "av_only":
                text_mask[:] = False

            elif mode == "audio_only":
                text_mask[:] = False
                vision_mask[:] = False

            elif mode == "vision_only":
                text_mask[:] = False
                audio_mask[:] = False

            elif mode == "no_evidence":
                text_mask[:] = False
                audio_mask[:] = False
                vision_mask[:] = False

            output = model(
                base_prediction=batch[
                    "base_prediction"
                ],
                target_embedding=batch[
                    "target_embedding"
                ],
                text_embeddings=batch[
                    "text_embeddings"
                ],
                text_qvr=batch[
                    "text_qvr"
                ],
                text_type_ids=batch[
                    "text_type_ids"
                ],
                text_mask=text_mask,
                audio_embeddings=batch[
                    "audio_embeddings"
                ],
                audio_positions=batch[
                    "audio_positions"
                ],
                audio_mask=audio_mask,
                vision_embeddings=batch[
                    "vision_embeddings"
                ],
                vision_positions=batch[
                    "vision_positions"
                ],
                vision_mask=vision_mask
            )

            predictions.extend(
                output[
                    "prediction"
                ].cpu().tolist()
            )

            labels.extend(
                batch[
                    "label"
                ].cpu().tolist()
            )

            bases.extend(
                batch[
                    "base_prediction"
                ].cpu().tolist()
            )

            raw = output[
                "correction"
            ].cpu()

            scale = float(
                output[
                    "correction_scale"
                ].detach().cpu()
            )

            raw_corrections.extend(
                raw.abs().tolist()
            )

            effective_corrections.extend(
                (
                    raw.abs()
                    * abs(
                        scale
                    )
                ).tolist()
            )

            final_layer = output[
                "layers"
            ][-1]

            text_gates.extend(
                final_layer[
                    "text_gate"
                ].cpu().tolist()
            )

            audio_gates.extend(
                final_layer[
                    "audio_gate"
                ].cpu().tolist()
            )

            vision_gates.extend(
                final_layer[
                    "vision_gate"
                ].cpu().tolist()
            )

    result = metrics(
        predictions,
        labels
    )

    base_result = metrics(
        bases,
        labels
    )

    result[
        "base_mae"
    ] = base_result[
        "mae"
    ]

    result[
        "base_corr"
    ] = base_result[
        "corr"
    ]

    result[
        "base_acc2_nonzero"
    ] = base_result[
        "acc2_nonzero"
    ]

    result[
        "mean_abs_raw_correction"
    ] = float(
        np.mean(
            raw_corrections
        )
    )

    result[
        "mean_abs_effective_correction"
    ] = float(
        np.mean(
            effective_corrections
        )
    )

    result[
        "mean_text_gate"
    ] = float(
        np.mean(
            text_gates
        )
    )

    result[
        "mean_audio_gate"
    ] = float(
        np.mean(
            audio_gates
        )
    )

    result[
        "mean_vision_gate"
    ] = float(
        np.mean(
            vision_gates
        )
    )

    return result


device = torch.device(
    "cuda:0"
)


train_dataset = CSEREvidenceDataset(
    "train"
)

valid_dataset = CSEREvidenceDataset(
    "valid"
)

test_dataset = CSEREvidenceDataset(
    "test"
)


collate = make_collate(
    train_dataset.text_dim,
    train_dataset.audio_dim,
    train_dataset.vision_dim
)


loaders = {
    "train": DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    ),
    "valid": DataLoader(
        valid_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    ),
    "test": DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )
}


model = CSERCore(
    text_dim=train_dataset.text_dim,
    audio_dim=train_dataset.audio_dim,
    vision_dim=train_dataset.vision_dim,
    hidden_dim=256,
    dropout=0.2
).to(
    device
)


checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False
)


model.load_state_dict(
    checkpoint[
        "model"
    ]
)


modes = [
    "full",
    "text_only",
    "av_only",
    "audio_only",
    "vision_only",
    "no_evidence"
]


results = {}


for split in [
    "train",
    "valid",
    "test"
]:
    results[
        split
    ] = {}

    print()
    print(
        "SPLIT:",
        split
    )

    for mode in modes:
        result = evaluate(
            model,
            loaders[
                split
            ],
            device,
            mode
        )

        results[
            split
        ][
            mode
        ] = result

        print(
            f"{mode:12s} "
            f"MAE={result['mae']:.6f} "
            f"Corr={result['corr']:.6f} "
            f"Acc2={result['acc2_nonzero']:.6f} "
            f"Base={result['base_mae']:.6f} "
            f"EffCorr={result['mean_abs_effective_correction']:.6f} "
            f"TG={result['mean_text_gate']:.4f} "
            f"AG={result['mean_audio_gate']:.4f} "
            f"VG={result['mean_vision_gate']:.4f}"
        )


output_path = Path(
    "outputs/cser_core/mosi/seed_42/diagnostic_ablation.json"
)


with output_path.open(
    "w"
) as f:
    json.dump(
        results,
        f,
        indent=2
    )


print()
print(
    "OUTPUT:",
    output_path
)
