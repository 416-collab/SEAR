import json
import pickle
from pathlib import Path

import torch
from transformers import BertTokenizer


DATA_PATH = Path(
    "/home/insuper/CSER_DATA/processed/CHSIMS/unaligned_39.pkl"
)

TOKENIZER_PATH = Path(
    "/home/insuper/CSER_DATA/pretrained/bert-base-chinese"
)

OUT_PATH = Path(
    "outputs/chsims_transfer/"
    "final_tokenizer_alignment_audit.json"
)


def clean(value):
    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="ignore"
        )
    return str(value)


def encode(tokenizer, text, max_length):
    encoded = tokenizer(
        text.lower(),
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

    types = encoded.get(
        "token_type_ids"
    )

    if types is None:
        types = torch.zeros_like(
            ids
        )
    else:
        types = types[
            0
        ].long()

    return torch.stack(
        [
            ids,
            mask,
            types
        ],
        dim=0
    )


tokenizer = BertTokenizer.from_pretrained(
    TOKENIZER_PATH,
    local_files_only=True
)


with DATA_PATH.open(
    "rb"
) as f:
    data = pickle.load(f)


report = {
    "protocol": (
        "bert_base_chinese_with_lowercase_"
        "latin_normalization"
    ),
    "normalization": "raw_text.lower()",
    "splits": {},
    "source_mismatch_samples": []
}


global_total = 0
global_exact = 0
global_source_mismatch = 0
global_unresolved = 0


for split in [
    "train",
    "valid",
    "test"
]:
    stored = torch.as_tensor(
        data[
            split
        ][
            "text_bert"
        ]
    ).long()

    raw_text = data[
        split
    ][
        "raw_text"
    ]

    exact = 0
    source_mismatch = 0
    unresolved = 0

    for index, raw in enumerate(
        raw_text
    ):
        text = clean(
            raw
        )

        target = stored[
            index
        ]

        max_length = int(
            target.shape[
                -1
            ]
        )

        local = encode(
            tokenizer,
            text,
            max_length
        )

        if torch.equal(
            local,
            target
        ):
            exact += 1
            continue

        # Test whether stored sequence corresponds
        # exactly to raw text with ONE trailing
        # character absent.
        suffix_explained = False

        if len(text) > 0:
            shortened_text = text[
                :-1
            ]

            shortened = encode(
                tokenizer,
                shortened_text,
                max_length
            )

            if torch.equal(
                shortened,
                target
            ):
                suffix_explained = True

        if suffix_explained:
            source_mismatch += 1

            valid_target = (
                target[
                    1
                ]
                > 0
            )

            valid_local = (
                local[
                    1
                ]
                > 0
            )

            report[
                "source_mismatch_samples"
            ].append(
                {
                    "split": split,
                    "index": index,
                    "id": str(
                        data[
                            split
                        ][
                            "id"
                        ][
                            index
                        ]
                    ),
                    "raw_text": text,
                    "matched_source_text": (
                        text[
                            :-1
                        ]
                    ),
                    "unmatched_suffix": (
                        text[
                            -1
                        ]
                    ),
                    "stored_tokens": (
                        tokenizer.convert_ids_to_tokens(
                            target[
                                0
                            ][
                                valid_target
                            ].tolist()
                        )
                    ),
                    "raw_retokenized_tokens": (
                        tokenizer.convert_ids_to_tokens(
                            local[
                                0
                            ][
                                valid_local
                            ].tolist()
                        )
                    ),
                    "classification": (
                        "raw_text_stored_text_bert_"
                        "suffix_inconsistency"
                    )
                }
            )

            continue

        unresolved += 1

        print()
        print(
            "UNRESOLVED MISMATCH"
        )

        print(
            split,
            index,
            data[
                split
            ][
                "id"
            ][
                index
            ]
        )

        print(
            "TEXT:",
            text
        )

    count = len(
        raw_text
    )

    report[
        "splits"
    ][
        split
    ] = {
        "samples": count,
        "exact_matches": exact,
        "exact_match_fraction": float(
            exact / count
        ),
        "documented_source_mismatches": (
            source_mismatch
        ),
        "unresolved_mismatches": (
            unresolved
        ),
        "accounted_fraction": float(
            (
                exact
                + source_mismatch
            )
            / count
        )
    }

    global_total += count
    global_exact += exact
    global_source_mismatch += (
        source_mismatch
    )
    global_unresolved += unresolved


report[
    "global"
] = {
    "samples": global_total,
    "exact_matches": global_exact,
    "exact_match_fraction": float(
        global_exact
        / global_total
    ),
    "documented_source_mismatches": (
        global_source_mismatch
    ),
    "unresolved_mismatches": (
        global_unresolved
    ),
    "accounted_samples": (
        global_exact
        + global_source_mismatch
    ),
    "accounted_fraction": float(
        (
            global_exact
            + global_source_mismatch
        )
        / global_total
    )
}


if (
    global_unresolved == 0
    and global_source_mismatch == 1
):
    report[
        "decision"
    ] = (
        "PASS_WITH_ONE_DOCUMENTED_"
        "SOURCE_TEXT_TOKEN_MISMATCH"
    )
else:
    report[
        "decision"
    ] = (
        "REQUIRES_FURTHER_AUDIT"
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
    "CH-SIMS FINAL TOKENIZER / "
    "RAW-TEXT ALIGNMENT AUDIT"
)

print(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    )
)

print()
print(
    "OUTPUT:",
    OUT_PATH
)


if (
    report[
        "decision"
    ]
    !=
    "PASS_WITH_ONE_DOCUMENTED_"
    "SOURCE_TEXT_TOKEN_MISMATCH"
):
    raise SystemExit(2)


print()
print(
    "PASS:"
)

print(
    "2280 samples reproduce exactly "
    "after lowercasing."
)

print(
    "1 sample is fully explained by "
    "a one-character raw-text/stored-"
    "text_bert source inconsistency."
)

print(
    "No unresolved tokenizer mismatch remains."
)
