import argparse
import json
import math
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cser_core import CSERCore


DATA_PATH = "/home/insuper/CSER_DATA/processed/MOSI/unaligned_50.pkl"

TEXT_CACHE = (
    "data/evidence/mosi_robust_evidence.pt"
)

AV_CACHE = (
    "data/evidence/mosi_av_evidence.pt"
)


def seed_everything(seed):
    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    torch.cuda.manual_seed_all(
        seed
    )


class CSEREvidenceDataset(Dataset):
    def __init__(
        self,
        split
    ):
        super().__init__()

        self.split = split

        with open(
            DATA_PATH,
            "rb"
        ) as f:
            raw = pickle.load(
                f
            )[
                split
            ]

        text_cache = torch.load(
            TEXT_CACHE,
            map_location="cpu",
            weights_only=False
        )[
            "splits"
        ][
            split
        ]

        av_cache = torch.load(
            AV_CACHE,
            map_location="cpu",
            weights_only=False
        )[
            "splits"
        ][
            split
        ]

        if not (
            len(
                raw[
                    "id"
                ]
            )
            == len(
                text_cache
            )
            == len(
                av_cache
            )
        ):
            raise RuntimeError(
                "Split length mismatch"
            )

        self.labels = np.asarray(
            raw[
                "regression_labels"
            ]
        ).reshape(
            -1
        ).astype(
            np.float32
        )

        self.text = text_cache
        self.av = av_cache

        for index in range(
            len(
                self.labels
            )
        ):
            text_id = str(
                self.text[
                    index
                ][
                    "id"
                ]
            )

            av_id = str(
                self.av[
                    index
                ][
                    "id"
                ]
            )

            raw_id = str(
                raw[
                    "id"
                ][
                    index
                ]
            )

            if not (
                text_id
                == av_id
                == raw_id
            ):
                raise RuntimeError(
                    f"ID mismatch at {split} {index}: "
                    f"{raw_id} {text_id} {av_id}"
                )

        self.text_dim = int(
            self.text[
                0
            ][
                "target_embedding"
            ].shape[
                -1
            ]
        )

        self.audio_dim = None
        self.vision_dim = None

        for sample in self.av:
            if (
                self.audio_dim is None
                and sample[
                    "audio_nodes"
                ]
            ):
                self.audio_dim = int(
                    sample[
                        "audio_nodes"
                    ][0][
                        "embedding"
                    ].shape[
                        -1
                    ]
                )

            if (
                self.vision_dim is None
                and sample[
                    "vision_nodes"
                ]
            ):
                self.vision_dim = int(
                    sample[
                        "vision_nodes"
                    ][0][
                        "embedding"
                    ].shape[
                        -1
                    ]
                )

            if (
                self.audio_dim
                is not None
                and self.vision_dim
                is not None
            ):
                break

        if (
            self.audio_dim is None
            or self.vision_dim is None
        ):
            raise RuntimeError(
                "Unable to infer A/V dimensions"
            )

    def __len__(self):
        return len(
            self.labels
        )

    def __getitem__(
        self,
        index
    ):
        text = self.text[
            index
        ]

        av = self.av[
            index
        ]

        q = text[
            "q"
        ].float()

        v = text[
            "v"
        ].float()

        r = text[
            "r"
        ].float()

        if q.numel() > 0:
            qvr = torch.stack(
                [
                    q,
                    v,
                    r
                ],
                dim=-1
            )
        else:
            qvr = torch.empty(
                0,
                3,
                dtype=torch.float32
            )

        audio_embeddings = []

        audio_positions = []

        for node in av[
            "audio_nodes"
        ]:
            audio_embeddings.append(
                node[
                    "embedding"
                ].float()
            )

            audio_positions.append(
                [
                    float(
                        node[
                            "start_fraction"
                        ]
                    ),
                    float(
                        node[
                            "end_fraction"
                        ]
                    )
                ]
            )

        vision_embeddings = []

        vision_positions = []

        for node in av[
            "vision_nodes"
        ]:
            vision_embeddings.append(
                node[
                    "embedding"
                ].float()
            )

            vision_positions.append(
                [
                    float(
                        node[
                            "start_fraction"
                        ]
                    ),
                    float(
                        node[
                            "end_fraction"
                        ]
                    )
                ]
            )

        return {
            "id": text[
                "id"
            ],
            "label": torch.tensor(
                self.labels[
                    index
                ],
                dtype=torch.float32
            ),
            "base_prediction": torch.tensor(
                float(
                    av[
                        "base_prediction"
                    ]
                ),
                dtype=torch.float32
            ),
            "target_embedding": text[
                "target_embedding"
            ].float(),
            "text_embeddings": text[
                "span_embeddings"
            ].float(),
            "text_qvr": qvr,
            "text_type_ids": text[
                "type_ids"
            ].long(),
            "audio_embeddings": (
                torch.stack(
                    audio_embeddings
                )
                if audio_embeddings
                else torch.empty(
                    0,
                    self.audio_dim
                )
            ),
            "audio_positions": (
                torch.tensor(
                    audio_positions,
                    dtype=torch.float32
                )
                if audio_positions
                else torch.empty(
                    0,
                    2,
                    dtype=torch.float32
                )
            ),
            "vision_embeddings": (
                torch.stack(
                    vision_embeddings
                )
                if vision_embeddings
                else torch.empty(
                    0,
                    self.vision_dim
                )
            ),
            "vision_positions": (
                torch.tensor(
                    vision_positions,
                    dtype=torch.float32
                )
                if vision_positions
                else torch.empty(
                    0,
                    2,
                    dtype=torch.float32
                )
            )
        }


def pad_tensor_list(
    tensors,
    feature_dim,
    dtype
):
    batch_size = len(
        tensors
    )

    max_nodes = max(
        [
            tensor.shape[0]
            for tensor in tensors
        ]
        + [
            1
        ]
    )

    output = torch.zeros(
        batch_size,
        max_nodes,
        feature_dim,
        dtype=dtype
    )

    mask = torch.zeros(
        batch_size,
        max_nodes,
        dtype=torch.bool
    )

    for index, tensor in enumerate(
        tensors
    ):
        count = tensor.shape[
            0
        ]

        if count == 0:
            continue

        output[
            index,
            :count
        ] = tensor.to(
            dtype
        )

        mask[
            index,
            :count
        ] = True

    return output, mask


def make_collate(
    text_dim,
    audio_dim,
    vision_dim
):
    def collate(
        batch
    ):
        target_embedding = torch.stack(
            [
                item[
                    "target_embedding"
                ]
                for item in batch
            ]
        )

        labels = torch.stack(
            [
                item[
                    "label"
                ]
                for item in batch
            ]
        )

        base_prediction = torch.stack(
            [
                item[
                    "base_prediction"
                ]
                for item in batch
            ]
        )

        (
            text_embeddings,
            text_mask
        ) = pad_tensor_list(
            [
                item[
                    "text_embeddings"
                ]
                for item in batch
            ],
            text_dim,
            torch.float32
        )

        text_qvr, _ = (
            pad_tensor_list(
                [
                    item[
                        "text_qvr"
                    ]
                    for item in batch
                ],
                3,
                torch.float32
            )
        )

        max_text = text_embeddings.shape[
            1
        ]

        text_type_ids = torch.zeros(
            len(
                batch
            ),
            max_text,
            dtype=torch.long
        )

        for index, item in enumerate(
            batch
        ):
            count = item[
                "text_type_ids"
            ].shape[
                0
            ]

            if count > 0:
                text_type_ids[
                    index,
                    :count
                ] = item[
                    "text_type_ids"
                ]

        (
            audio_embeddings,
            audio_mask
        ) = pad_tensor_list(
            [
                item[
                    "audio_embeddings"
                ]
                for item in batch
            ],
            audio_dim,
            torch.float32
        )

        audio_positions, _ = (
            pad_tensor_list(
                [
                    item[
                        "audio_positions"
                    ]
                    for item in batch
                ],
                2,
                torch.float32
            )
        )

        (
            vision_embeddings,
            vision_mask
        ) = pad_tensor_list(
            [
                item[
                    "vision_embeddings"
                ]
                for item in batch
            ],
            vision_dim,
            torch.float32
        )

        vision_positions, _ = (
            pad_tensor_list(
                [
                    item[
                        "vision_positions"
                    ]
                    for item in batch
                ],
                2,
                torch.float32
            )
        )

        return {
            "ids": [
                item[
                    "id"
                ]
                for item in batch
            ],
            "label": labels,
            "base_prediction": (
                base_prediction
            ),
            "target_embedding": (
                target_embedding
            ),
            "text_embeddings": (
                text_embeddings
            ),
            "text_qvr": (
                text_qvr
            ),
            "text_type_ids": (
                text_type_ids
            ),
            "text_mask": (
                text_mask
            ),
            "audio_embeddings": (
                audio_embeddings
            ),
            "audio_positions": (
                audio_positions
            ),
            "audio_mask": (
                audio_mask
            ),
            "vision_embeddings": (
                vision_embeddings
            ),
            "vision_positions": (
                vision_positions
            ),
            "vision_mask": (
                vision_mask
            )
        }

    return collate


def move_batch(
    batch,
    device
):
    return {
        key: (
            value.to(
                device
            )
            if torch.is_tensor(
                value
            )
            else value
        )
        for key, value
        in batch.items()
    }


def metrics(
    prediction,
    label
):
    prediction = np.asarray(
        prediction
    )

    label = np.asarray(
        label
    )

    mae = float(
        np.mean(
            np.abs(
                prediction
                - label
            )
        )
    )

    if (
        np.std(
            prediction
        ) > 0
        and np.std(
            label
        ) > 0
    ):
        corr = float(
            np.corrcoef(
                prediction,
                label
            )[0, 1]
        )
    else:
        corr = 0.0

    nonzero = (
        label != 0
    )

    if np.any(
        nonzero
    ):
        acc2 = float(
            np.mean(
                (
                    prediction[
                        nonzero
                    ]
                    > 0
                )
                == (
                    label[
                        nonzero
                    ]
                    > 0
                )
            )
        )
    else:
        acc2 = 0.0

    return {
        "mae": mae,
        "corr": corr,
        "acc2_nonzero": acc2
    }


def run_epoch(
    model,
    loader,
    device,
    optimizer=None
):
    training = (
        optimizer is not None
    )

    if training:
        model.train()
    else:
        model.eval()

    predictions = []
    labels = []
    bases = []

    total_loss = 0.0
    total_count = 0

    audio_gates = []
    vision_gates = []
    text_gates = []
    corrections = []

    criterion = nn.SmoothL1Loss(
        reduction="mean"
    )

    for batch in loader:
        batch = move_batch(
            batch,
            device
        )

        if training:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(
            training
        ):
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
                text_mask=batch[
                    "text_mask"
                ],
                audio_embeddings=batch[
                    "audio_embeddings"
                ],
                audio_positions=batch[
                    "audio_positions"
                ],
                audio_mask=batch[
                    "audio_mask"
                ],
                vision_embeddings=batch[
                    "vision_embeddings"
                ],
                vision_positions=batch[
                    "vision_positions"
                ],
                vision_mask=batch[
                    "vision_mask"
                ]
            )

            loss = criterion(
                output[
                    "prediction"
                ],
                batch[
                    "label"
                ]
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

        batch_size = batch[
            "label"
        ].shape[
            0
        ]

        total_loss += float(
            loss
        ) * batch_size

        total_count += batch_size

        predictions.extend(
            output[
                "prediction"
            ].detach().cpu().tolist()
        )

        labels.extend(
            batch[
                "label"
            ].detach().cpu().tolist()
        )

        bases.extend(
            batch[
                "base_prediction"
            ].detach().cpu().tolist()
        )

        corrections.extend(
            output[
                "correction"
            ].detach().abs().cpu().tolist()
        )

        final_layer = output[
            "layers"
        ][
            -1
        ]

        audio_gates.extend(
            final_layer[
                "audio_gate"
            ].detach().cpu().tolist()
        )

        vision_gates.extend(
            final_layer[
                "vision_gate"
            ].detach().cpu().tolist()
        )

        text_gates.extend(
            final_layer[
                "text_gate"
            ].detach().cpu().tolist()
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
        "loss"
    ] = (
        total_loss
        / total_count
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
            corrections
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


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=40
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=8
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    seed_everything(
        args.seed
    )

    device = torch.device(
        f"cuda:{args.gpu}"
    )

    train_dataset = (
        CSEREvidenceDataset(
            "train"
        )
    )

    valid_dataset = (
        CSEREvidenceDataset(
            "valid"
        )
    )

    test_dataset = (
        CSEREvidenceDataset(
            "test"
        )
    )

    print(
        "DIMS:",
        "text=",
        train_dataset.text_dim,
        "audio=",
        train_dataset.audio_dim,
        "vision=",
        train_dataset.vision_dim
    )

    collate = make_collate(
        train_dataset.text_dim,
        train_dataset.audio_dim,
        train_dataset.vision_dim
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    model = CSERCore(
        text_dim=train_dataset.text_dim,
        audio_dim=train_dataset.audio_dim,
        vision_dim=train_dataset.vision_dim,
        hidden_dim=256,
        dropout=0.2
    ).to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    output_dir = Path(
        "outputs/cser_core/mosi/seed_42"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_mae = math.inf
    best_epoch = 0
    patience_count = 0

    for epoch in range(
        1,
        args.epochs + 1
    ):
        train_result = run_epoch(
            model,
            train_loader,
            device,
            optimizer
        )

        with torch.no_grad():
            valid_result = run_epoch(
                model,
                valid_loader,
                device
            )

        print(
            f"epoch={epoch:02d} "
            f"train_loss={train_result['loss']:.6f} "
            f"val_mae={valid_result['mae']:.6f} "
            f"base_mae={valid_result['base_mae']:.6f} "
            f"corr={valid_result['corr']:.6f} "
            f"acc2={valid_result['acc2_nonzero']:.6f} "
            f"tg={valid_result['mean_text_gate']:.4f} "
            f"ag={valid_result['mean_audio_gate']:.4f} "
            f"vg={valid_result['mean_vision_gate']:.4f} "
            f"scale={float(model.correction_scale.detach()):.5f}"
        )

        if (
            valid_result[
                "mae"
            ]
            < best_mae
        ):
            best_mae = valid_result[
                "mae"
            ]

            best_epoch = epoch
            patience_count = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation": valid_result
                },
                output_dir
                / "checkpoint.pt"
            )
        else:
            patience_count += 1

        if (
            patience_count
            >= args.patience
        ):
            break

    checkpoint = torch.load(
        output_dir
        / "checkpoint.pt",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model"
        ]
    )

    with torch.no_grad():
        validation = run_epoch(
            model,
            valid_loader,
            device
        )

        test = run_epoch(
            model,
            test_loader,
            device
        )

    summary = {
        "best_epoch": best_epoch,
        "validation": validation,
        "test": test,
        "correction_scale": float(
            model.correction_scale.detach()
        )
    }

    with (
        output_dir
        / "summary.json"
    ).open(
        "w"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2
        )

    print()
    print(
        json.dumps(
            summary,
            indent=2
        )
    )


if __name__ == "__main__":
    main()
