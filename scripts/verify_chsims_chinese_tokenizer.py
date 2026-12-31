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
    "outputs/chsims_transfer/tokenizer_verification.json"
)


def clean_text(value):
    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="ignore"
        )
    return str(value)


tokenizer = BertTokenizer.from_pretrained(
    TOKENIZER_PATH,
    local_files_only=True
)


with DATA_PATH.open("rb") as f:
    data = pickle.load(f)


report = {}

global_total = 0
global_exact = 0


for split in [
    "train",
    "valid",
    "test"
]:
    stored = torch.as_tensor(
        data[split]["text_bert"]
    ).long()

    texts = [
        clean_text(x)
        for x in data[split]["raw_text"]
    ]

    max_length = int(
        stored.shape[-1]
    )

    exact = 0
    ids_match = 0
    mask_match = 0
    type_match = 0

    mismatches = []

    for index, text in enumerate(texts):
        encoded = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        input_ids = encoded[
            "input_ids"
        ][0].long()

        attention_mask = encoded[
            "attention_mask"
        ][0].long()

        token_type_ids = encoded.get(
            "token_type_ids"
        )

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(
                input_ids
            )
        else:
            token_type_ids = (
                token_type_ids[0].long()
            )

        local = torch.stack(
            [
                input_ids,
                attention_mask,
                token_type_ids
            ],
            dim=0
        )

        target = stored[index]

        same_ids = torch.equal(
            local[0],
            target[0]
        )

        same_mask = torch.equal(
            local[1],
            target[1]
        )

        same_types = torch.equal(
            local[2],
            target[2]
        )

        same_all = torch.equal(
            local,
            target
        )

        ids_match += int(
            same_ids
        )

        mask_match += int(
            same_mask
        )

        type_match += int(
            same_types
        )

        exact += int(
            same_all
        )

        if (
            not same_all
            and len(mismatches) < 5
        ):
            target_valid = (
                target[1] > 0
            )

            local_valid = (
                local[1] > 0
            )

            mismatches.append(
                {
                    "index": index,
                    "id": str(
                        data[split][
                            "id"
                        ][index]
                    ),
                    "text": text,
                    "stored_ids": (
                        target[0][
                            target_valid
                        ].tolist()
                    ),
                    "local_ids": (
                        local[0][
                            local_valid
                        ].tolist()
                    ),
                    "stored_tokens": (
                        tokenizer.convert_ids_to_tokens(
                            target[0][
                                target_valid
                            ].tolist()
                        )
                    ),
                    "local_tokens": (
                        tokenizer.convert_ids_to_tokens(
                            local[0][
                                local_valid
                            ].tolist()
                        )
                    )
                }
            )

    count = len(texts)

    report[split] = {
        "samples": count,
        "exact_matches": exact,
        "exact_match_fraction": float(
            exact / count
        ),
        "input_ids_match_fraction": float(
            ids_match / count
        ),
        "attention_mask_match_fraction": float(
            mask_match / count
        ),
        "token_type_match_fraction": float(
            type_match / count
        ),
        "mismatch_examples": mismatches
    }

    global_total += count
    global_exact += exact


report["global"] = {
    "samples": global_total,
    "exact_matches": global_exact,
    "exact_match_fraction": float(
        global_exact / global_total
    )
}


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
    "CH-SIMS CHINESE TOKENIZER VERIFICATION"
)

for split in [
    "train",
    "valid",
    "test"
]:
    r = report[split]

    print()
    print(split.upper())
    print(
        "samples:",
        r["samples"]
    )
    print(
        "exact:",
        r["exact_match_fraction"]
    )
    print(
        "input_ids:",
        r[
            "input_ids_match_fraction"
        ]
    )
    print(
        "attention_mask:",
        r[
            "attention_mask_match_fraction"
        ]
    )
    print(
        "token_type:",
        r[
            "token_type_match_fraction"
        ]
    )

    if r[
        "mismatch_examples"
    ]:
        print(
            "FIRST MISMATCH:"
        )
        print(
            json.dumps(
                r[
                    "mismatch_examples"
                ][0],
                indent=2,
                ensure_ascii=False
            )
        )


print()
print(
    "GLOBAL EXACT MATCH:",
    report[
        "global"
    ][
        "exact_match_fraction"
    ]
)

print(
    "OUTPUT:",
    OUT_PATH
)


if (
    global_exact
    == global_total
):
    print()
    print(
        "PASS: ALL CH-SIMS text_bert "
        "SEQUENCES REPRODUCED EXACTLY"
    )
else:
    print()
    print(
        "STOP: TOKENIZER IS NOT AN "
        "EXACT MATCH"
    )
    raise SystemExit(2)
