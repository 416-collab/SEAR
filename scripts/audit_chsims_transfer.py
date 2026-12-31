import importlib.util
import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/insuper/CSER-Net")

DATA_PATH = Path(
    "/home/insuper/CSER_DATA/processed/CHSIMS/unaligned_39.pkl"
)

PRETRAINED_ROOT = Path(
    "/home/insuper/CSER_DATA/pretrained"
)

MMSA_ROOT = Path(
    "/home/insuper/CSER_DATA/authoritative/MMSA"
)

OUT_PATH = (
    ROOT
    / "outputs/chsims_transfer/language_audit.json"
)


def clean_text(value):
    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="ignore"
        )
    return str(value)


def shape_info(value):
    try:
        arr = np.asarray(value)

        return {
            "shape": list(
                arr.shape
            ),
            "dtype": str(
                arr.dtype
            )
        }

    except Exception as exc:
        return {
            "type": str(
                type(value)
            ),
            "error": str(
                exc
            )
        }


def chinese_fraction(text):
    chinese = len(
        re.findall(
            r"[\u3400-\u4dbf\u4e00-\u9fff]",
            text
        )
    )

    alpha = sum(
        char.isalpha()
        for char in text
    )

    denominator = max(
        alpha,
        1
    )

    return (
        chinese
        / denominator
    )


def text_statistics(texts):
    lengths = np.asarray(
        [
            len(text)
            for text in texts
        ],
        dtype=float
    )

    chinese_fractions = np.asarray(
        [
            chinese_fraction(
                text
            )
            for text in texts
        ],
        dtype=float
    )

    spaces = np.asarray(
        [
            text.count(" ")
            for text in texts
        ],
        dtype=float
    )

    return {
        "samples": len(
            texts
        ),
        "mean_characters": float(
            lengths.mean()
        ),
        "median_characters": float(
            np.median(
                lengths
            )
        ),
        "max_characters": int(
            lengths.max()
        ),
        "mean_spaces": float(
            spaces.mean()
        ),
        "median_spaces": float(
            np.median(
                spaces
            )
        ),
        "mean_chinese_fraction": float(
            chinese_fractions.mean()
        ),
        "fraction_predominantly_chinese": float(
            np.mean(
                chinese_fractions
                >= 0.80
            )
        )
    }


def inspect_text_bert(array):
    arr = np.asarray(
        array
    )

    result = {
        "shape": list(
            arr.shape
        ),
        "dtype": str(
            arr.dtype
        )
    }

    if (
        arr.ndim == 3
        and arr.shape[1] >= 2
    ):
        ids = arr[
            :,
            0,
            :
        ]

        mask = arr[
            :,
            1,
            :
        ]

        result.update(
            {
                "input_id_min": int(
                    ids.min()
                ),
                "input_id_max": int(
                    ids.max()
                ),
                "attention_mask_values": sorted(
                    [
                        int(x)
                        for x in np.unique(
                            mask
                        )
                    ]
                ),
                "mean_token_length": float(
                    mask.sum(
                        axis=1
                    ).mean()
                ),
                "median_token_length": float(
                    np.median(
                        mask.sum(
                            axis=1
                        )
                    )
                ),
                "max_token_length": int(
                    mask.sum(
                        axis=1
                    ).max()
                )
            }
        )

        if arr.shape[1] >= 3:
            result[
                "token_type_values"
            ] = sorted(
                [
                    int(x)
                    for x in np.unique(
                        arr[
                            :,
                            2,
                            :
                        ]
                    )
                ]
            )

    return result


def local_model_dirs():
    candidates = []

    if not PRETRAINED_ROOT.exists():
        return candidates

    for config in PRETRAINED_ROOT.rglob(
        "config.json"
    ):
        directory = config.parent

        try:
            cfg = json.loads(
                config.read_text(
                    encoding="utf-8"
                )
            )
        except Exception:
            cfg = {}

        candidates.append(
            {
                "path": str(
                    directory
                ),
                "model_type": cfg.get(
                    "model_type"
                ),
                "vocab_size": cfg.get(
                    "vocab_size"
                ),
                "architectures": cfg.get(
                    "architectures"
                )
            }
        )

    return candidates


def tokenizer_matches(
    model_dirs,
    raw_texts,
    stored_text_bert,
    max_samples=100
):
    try:
        from transformers import (
            AutoTokenizer
        )
    except Exception as exc:
        return [
            {
                "error": (
                    "transformers tokenizer "
                    f"unavailable: {exc}"
                )
            }
        ]

    stored = torch.as_tensor(
        stored_text_bert
    ).long()

    sequence_length = int(
        stored.shape[-1]
    )

    count = min(
        max_samples,
        stored.shape[0],
        len(raw_texts)
    )

    results = []

    for item in model_dirs:
        path = item[
            "path"
        ]

        try:
            tokenizer = (
                AutoTokenizer.from_pretrained(
                    path,
                    local_files_only=True,
                    use_fast=True
                )
            )
        except Exception as exc:
            results.append(
                {
                    "path": path,
                    "loaded": False,
                    "error": str(
                        exc
                    )[:300]
                }
            )

            continue

        exact = 0
        ids_match = 0
        mask_match = 0

        for index in range(
            count
        ):
            encoded = tokenizer(
                raw_texts[
                    index
                ],
                padding="max_length",
                truncation=True,
                max_length=sequence_length,
                return_tensors="pt"
            )

            token_type_ids = (
                encoded.get(
                    "token_type_ids"
                )
            )

            if token_type_ids is None:
                token_type_ids = (
                    torch.zeros_like(
                        encoded[
                            "input_ids"
                        ]
                    )
                )

            local = torch.stack(
                [
                    encoded[
                        "input_ids"
                    ][0],
                    encoded[
                        "attention_mask"
                    ][0],
                    token_type_ids[
                        0
                    ]
                ],
                dim=0
            ).long()

            target = stored[
                index
            ]

            if torch.equal(
                local[
                    0
                ],
                target[
                    0
                ]
            ):
                ids_match += 1

            if torch.equal(
                local[
                    1
                ],
                target[
                    1
                ]
            ):
                mask_match += 1

            if (
                local.shape
                == target.shape
                and torch.equal(
                    local,
                    target
                )
            ):
                exact += 1

        results.append(
            {
                "path": path,
                "loaded": True,
                "tested_samples": (
                    count
                ),
                "exact_match_fraction": float(
                    exact
                    / max(
                        count,
                        1
                    )
                ),
                "input_ids_match_fraction": float(
                    ids_match
                    / max(
                        count,
                        1
                    )
                ),
                "attention_mask_match_fraction": float(
                    mask_match
                    / max(
                        count,
                        1
                    )
                ),
                "tokenizer_class": (
                    tokenizer.__class__.__name__
                ),
                "vocab_size": int(
                    len(
                        tokenizer
                    )
                )
            }
        )

    return results


def available_chinese_tools():
    packages = [
        "jieba",
        "pkuseg",
        "stanza",
        "hanlp",
        "thulac",
        "spacy"
    ]

    result = {}

    for package in packages:
        result[
            package
        ] = bool(
            importlib.util.find_spec(
                package
            )
        )

    if result.get(
        "spacy"
    ):
        try:
            import spacy

            result[
                "spacy_models"
            ] = list(
                spacy.util.get_installed_models()
            )
        except Exception as exc:
            result[
                "spacy_models_error"
            ] = str(
                exc
            )

    return result


def search_mmsa_configuration():
    if not MMSA_ROOT.exists():
        return []

    extensions = {
        ".py",
        ".json",
        ".yaml",
        ".yml",
        ".md",
        ".txt"
    }

    hits = []

    patterns = [
        "ch-sims",
        "chsims",
        "sims",
        "bert"
    ]

    for path in MMSA_ROOT.rglob(
        "*"
    ):
        if (
            not path.is_file()
            or path.suffix.lower()
            not in extensions
        ):
            continue

        try:
            text = path.read_text(
                encoding="utf-8",
                errors="ignore"
            )
        except Exception:
            continue

        lines = text.splitlines()

        for number, line in enumerate(
            lines,
            start=1
        ):
            low = line.lower()

            has_sims = (
                "ch-sims" in low
                or "chsims" in low
                or (
                    "sims" in low
                    and "dataset" in low
                )
            )

            has_bert = (
                "bert" in low
            )

            if (
                has_sims
                or (
                    has_bert
                    and (
                        "sims"
                        in text.lower()
                    )
                )
            ):
                hits.append(
                    {
                        "file": str(
                            path
                        ),
                        "line": number,
                        "text": line.strip()[
                            :500
                        ]
                    }
                )

            if len(
                hits
            ) >= 80:
                return hits

    return hits


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            DATA_PATH
        )

    with DATA_PATH.open(
        "rb"
    ) as f:
        data = pickle.load(
            f
        )

    report = {
        "dataset_path": str(
            DATA_PATH
        ),
        "top_level_type": str(
            type(
                data
            )
        ),
        "top_level_keys": (
            list(
                data.keys()
            )
            if isinstance(
                data,
                dict
            )
            else None
        ),
        "splits": {},
        "local_pretrained_models": [],
        "tokenizer_compatibility": [],
        "available_chinese_tools": {},
        "mmsa_configuration_hits": []
    }

    for split in [
        "train",
        "valid",
        "test"
    ]:
        if split not in data:
            continue

        d = data[
            split
        ]

        split_report = {
            "keys": list(
                d.keys()
            ),
            "fields": {}
        }

        for key, value in d.items():
            split_report[
                "fields"
            ][
                key
            ] = shape_info(
                value
            )

        raw_texts = [
            clean_text(
                value
            )
            for value in d.get(
                "raw_text",
                []
            )
        ]

        if raw_texts:
            split_report[
                "raw_text_statistics"
            ] = text_statistics(
                raw_texts
            )

            split_report[
                "raw_text_examples"
            ] = raw_texts[
                :12
            ]

        if "regression_labels" in d:
            labels = np.asarray(
                d[
                    "regression_labels"
                ],
                dtype=float
            ).reshape(
                -1
            )

            split_report[
                "label_statistics"
            ] = {
                "min": float(
                    labels.min()
                ),
                "max": float(
                    labels.max()
                ),
                "mean": float(
                    labels.mean()
                ),
                "std": float(
                    labels.std()
                ),
                "unique_count": int(
                    len(
                        np.unique(
                            labels
                        )
                    )
                ),
                "first_20_unique": [
                    float(x)
                    for x in np.unique(
                        labels
                    )[
                        :20
                    ]
                ]
            }

        if "text_bert" in d:
            split_report[
                "text_bert_audit"
            ] = inspect_text_bert(
                d[
                    "text_bert"
                ]
            )

        report[
            "splits"
        ][
            split
        ] = split_report

    models = local_model_dirs()

    report[
        "local_pretrained_models"
    ] = models

    report[
        "available_chinese_tools"
    ] = available_chinese_tools()

    report[
        "mmsa_configuration_hits"
    ] = search_mmsa_configuration()

    train = data.get(
        "train",
        {}
    )

    if (
        "raw_text" in train
        and "text_bert" in train
        and np.asarray(
            train[
                "text_bert"
            ]
        ).ndim == 3
        and np.asarray(
            train[
                "text_bert"
            ]
        ).shape[
            1
        ] >= 3
    ):
        raw_texts = [
            clean_text(
                value
            )
            for value in train[
                "raw_text"
            ]
        ]

        report[
            "tokenizer_compatibility"
        ] = tokenizer_matches(
            models,
            raw_texts,
            train[
                "text_bert"
            ],
            max_samples=100
        )

    OUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        "=" * 76
    )

    print(
        "CH-SIMS TRANSFER AUDIT"
    )

    print(
        "=" * 76
    )

    for split, result in report[
        "splits"
    ].items():
        print()
        print(
            f"[{split.upper()}]"
        )

        print(
            "KEYS:",
            result[
                "keys"
            ]
        )

        for key in [
            "text",
            "text_bert",
            "audio",
            "vision",
            "regression_labels",
            "raw_text",
            "id"
        ]:
            if key in result[
                "fields"
            ]:
                print(
                    key,
                    "=",
                    result[
                        "fields"
                    ][
                        key
                    ]
                )

        if (
            "raw_text_statistics"
            in result
        ):
            print(
                "RAW TEXT:",
                json.dumps(
                    result[
                        "raw_text_statistics"
                    ],
                    ensure_ascii=False
                )
            )

        if (
            "label_statistics"
            in result
        ):
            print(
                "LABELS:",
                json.dumps(
                    result[
                        "label_statistics"
                    ],
                    ensure_ascii=False
                )
            )

        if (
            "text_bert_audit"
            in result
        ):
            print(
                "TEXT_BERT:",
                json.dumps(
                    result[
                        "text_bert_audit"
                    ],
                    ensure_ascii=False
                )
            )

        print(
            "EXAMPLES:"
        )

        for text in result.get(
            "raw_text_examples",
            []
        )[
            :5
        ]:
            print(
                " ",
                repr(
                    text
                )
            )

    print()
    print(
        "=" * 76
    )

    print(
        "LOCAL PRETRAINED MODELS"
    )

    print(
        "=" * 76
    )

    for model in models:
        print(
            json.dumps(
                model,
                ensure_ascii=False
            )
        )

    print()
    print(
        "=" * 76
    )

    print(
        "TOKENIZER COMPATIBILITY"
    )

    print(
        "=" * 76
    )

    for result in report[
        "tokenizer_compatibility"
    ]:
        print(
            json.dumps(
                result,
                ensure_ascii=False
            )
        )

    print()
    print(
        "=" * 76
    )

    print(
        "CHINESE NLP TOOLS"
    )

    print(
        "=" * 76
    )

    print(
        json.dumps(
            report[
                "available_chinese_tools"
            ],
            indent=2,
            ensure_ascii=False
        )
    )

    print()
    print(
        "=" * 76
    )

    print(
        "MMSA CONFIG HITS"
    )

    print(
        "=" * 76
    )

    for row in report[
        "mmsa_configuration_hits"
    ][
        :40
    ]:
        print(
            f"{row['file']}:{row['line']} | "
            f"{row['text']}"
        )

    print()
    print(
        "OUTPUT:",
        OUT_PATH
    )


if __name__ == "__main__":
    main()
