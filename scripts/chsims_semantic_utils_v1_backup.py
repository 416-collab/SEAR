import re

import torch
import jieba.posseg as pseg


NEGATIONS = {
    "不", "没", "没有", "无", "未",
    "别", "非", "莫", "勿", "甭"
}

INTENSIFIERS = {
    "很", "非常", "太", "真", "真的",
    "特别", "十分", "挺", "更", "最",
    "有点", "有些", "这么", "那么",
    "超级", "极其", "相当", "比较"
}

EVALUATIVE_VERBS = {
    "喜欢", "爱", "讨厌", "恨",
    "满意", "失望", "感谢", "佩服",
    "支持", "反对", "相信", "怀疑",
    "害怕", "担心", "开心", "高兴",
    "难过", "生气", "羡慕", "后悔",
    "希望", "值得", "讨厌"
}

GENERIC_WORDS = {
    "是", "有", "在", "了", "的",
    "地", "得", "着", "过",
    "就", "都", "也", "又", "还",
    "一个", "这个", "那个",
    "什么", "怎么", "这样", "那样"
}

CONTENT_POS_PREFIXES = (
    "n",
    "v",
    "a"
)

CONTENT_POS_EXACT = {
    "i",
    "l",
    "eng"
}


def normalize_text(text):
    return str(text).lower()


def encode_with_offsets(
    tokenizer,
    text,
    max_length
):
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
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

    matrix = torch.stack(
        [
            ids,
            mask,
            token_type
        ],
        dim=0
    )

    offsets = [
        (
            int(a),
            int(b)
        )
        for a, b
        in encoded[
            "offset_mapping"
        ][0].tolist()
    ]

    return (
        matrix,
        offsets
    )


def align_to_stored(
    raw_text,
    stored,
    tokenizer
):
    text = normalize_text(
        raw_text
    )

    max_length = int(
        stored.shape[-1]
    )

    local, offsets = (
        encode_with_offsets(
            tokenizer,
            text,
            max_length
        )
    )

    if torch.equal(
        local,
        stored
    ):
        return {
            "status": "exact",
            "model_text": text,
            "offsets": offsets,
            "encoded": local,
            "removed_suffix": ""
        }

    # Known distributed CH-SIMS anomaly:
    # test whether removing ONE trailing raw
    # character reproduces stored text_bert.
    if len(text) > 0:
        shorter = text[
            :-1
        ]

        short_local, short_offsets = (
            encode_with_offsets(
                tokenizer,
                shorter,
                max_length
            )
        )

        if torch.equal(
            short_local,
            stored
        ):
            return {
                "status": (
                    "documented_source_suffix_mismatch"
                ),
                "model_text": shorter,
                "offsets": short_offsets,
                "encoded": short_local,
                "removed_suffix": text[
                    -1
                ]
            }

    return {
        "status": "unresolved",
        "model_text": text,
        "offsets": offsets,
        "encoded": local,
        "removed_suffix": ""
    }


def segmented_pieces(text):
    pieces = []

    cursor = 0

    for pair in pseg.cut(
        text
    ):
        word = str(
            pair.word
        )

        flag = str(
            pair.flag
        )

        if not word:
            continue

        start = text.find(
            word,
            cursor
        )

        if start < 0:
            start = text.find(
                word
            )

        if start < 0:
            continue

        end = (
            start
            + len(
                word
            )
        )

        pieces.append(
            {
                "word": word,
                "pos": flag,
                "start": start,
                "end": end
            }
        )

        cursor = end

    return pieces


def is_semantic_piece(piece):
    word = piece[
        "word"
    ]

    pos = piece[
        "pos"
    ]

    if not word.strip():
        return False

    if word in GENERIC_WORDS:
        return False

    if word in NEGATIONS:
        return False

    if word in INTENSIFIERS:
        return False

    if re.fullmatch(
        r"[\W_]+",
        word,
        flags=re.UNICODE
    ):
        return False

    if pos in CONTENT_POS_EXACT:
        return True

    if pos.startswith(
        CONTENT_POS_PREFIXES
    ):
        return True

    return False


def base_type(piece):
    word = piece[
        "word"
    ]

    pos = piece[
        "pos"
    ]

    if (
        word in EVALUATIVE_VERBS
        or pos.startswith(
            "a"
        )
    ):
        return "appraisal"

    return "content"


def extract_candidates(text):
    pieces = segmented_pieces(
        text
    )

    candidates = []

    for i, piece in enumerate(
        pieces
    ):
        if not is_semantic_piece(
            piece
        ):
            continue

        start = piece[
            "start"
        ]

        end = piece[
            "end"
        ]

        node_type = base_type(
            piece
        )

        modifiers = []

        j = i - 1

        # Chinese modifiers/negations directly
        # adjacent to semantic word.
        while (
            j >= 0
            and pieces[
                j
            ][
                "end"
            ] == start
            and len(
                modifiers
            ) < 2
        ):
            previous = pieces[
                j
            ][
                "word"
            ]

            if previous in NEGATIONS:
                start = pieces[
                    j
                ][
                    "start"
                ]

                modifiers.insert(
                    0,
                    previous
                )

                node_type = (
                    "appraisal"
                )

                j -= 1
                continue

            if (
                previous
                in INTENSIFIERS
                and node_type
                == "appraisal"
            ):
                start = pieces[
                    j
                ][
                    "start"
                ]

                modifiers.insert(
                    0,
                    previous
                )

                j -= 1
                continue

            break

        surface = text[
            start:end
        ]

        canonical = (
            surface.lower()
        )

        candidates.append(
            {
                "type": node_type,
                "canonical": canonical,
                "surface": surface,
                "start": int(
                    start
                ),
                "end": int(
                    end
                ),
                "head_word": piece[
                    "word"
                ],
                "pos": piece[
                    "pos"
                ],
                "modifiers": modifiers
            }
        )

    # Exact-span deduplication.
    unique = {}

    for node in candidates:
        key = (
            node[
                "start"
            ],
            node[
                "end"
            ],
            node[
                "type"
            ]
        )

        unique[
            key
        ] = node

    return sorted(
        unique.values(),
        key=lambda x: (
            x[
                "start"
            ],
            x[
                "end"
            ],
            x[
                "type"
            ]
        )
    )


def attach_token_indices(
    candidates,
    offsets,
    stored
):
    usable = []
    unaligned = 0

    for node in candidates:
        indices = []

        for token_index, (
            token_start,
            token_end
        ) in enumerate(
            offsets
        ):
            if token_start == token_end:
                continue

            if (
                token_index
                >= stored.shape[
                    1
                ]
            ):
                continue

            if (
                stored[
                    1,
                    token_index
                ].item()
                <= 0
            ):
                continue

            # overlap between char span
            # and BERT token span
            if (
                token_end
                <= node[
                    "start"
                ]
                or token_start
                >= node[
                    "end"
                ]
            ):
                continue

            indices.append(
                int(
                    token_index
                )
            )

        if not indices:
            unaligned += 1
            continue

        row = dict(
            node
        )

        row[
            "token_indices"
        ] = indices

        usable.append(
            row
        )

    return (
        usable,
        unaligned
    )
