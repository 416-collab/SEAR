import re

import jieba.posseg as pseg
import torch


# =========================================================
# LANGUAGE RULES
# =========================================================

NEGATIONS = {
    "不", "没", "没有", "无", "未",
    "别", "非", "莫", "勿", "甭"
}


INTENSIFIERS = {
    "很", "非常", "太", "真", "真的",
    "特别", "十分", "挺", "更", "最",
    "有点", "有些", "这么", "那么",
    "超级", "极其", "相当", "比较",
    "实在", "绝对", "完全"
}


# Explicitly evaluative / affective verbs.
EVALUATIVE_VERBS = {
    "喜欢", "爱", "讨厌", "恨",
    "满意", "失望", "感谢", "佩服",
    "支持", "反对", "相信", "怀疑",
    "害怕", "担心", "放心",
    "开心", "高兴", "难过", "生气",
    "羡慕", "后悔", "希望",
    "失望", "感动", "讨厌",
    "嫌弃", "欣赏", "原谅",
    "求", "求求"
}


# Phrase-level appraisal concepts.
# These are linguistic rules, not label-derived terms.
APPRAISAL_PHRASES = {
    "不放心",
    "放心",
    "没有办法",
    "没办法",
    "生不如死",
    "好意思",
    "不好意思",
    "奇怪",
    "太奇怪",
    "很奇怪",
    "有意思",
    "没意思",
    "值得",
    "不值得",
    "受不了",
    "忍不了",
    "忍无可忍",
    "没想到",
    "不可能",
    "可惜",
    "遗憾",
    "幸运",
    "倒霉",
    "厉害",
    "糟糕",
    "可怕",
    "严重",
    "幸福",
    "痛苦"
}


# One-character adjective POS tags are noisy in Chinese
# segmentation, especially for names/colors.
# Only clear evaluative cases are retained.
ONE_CHAR_APPRAISAL = {
    "好", "坏", "棒", "差",
    "美", "丑", "惨",
    "难", "易",
    "贵", "穷", "富",
    "强", "弱",
    "累", "烦",
    "痛", "爽",
    "凶", "傻"
}


STRUCTURAL_ADJECTIVES = {
    "大", "小", "新", "旧",
    "多", "少", "高", "低",
    "长", "短",
    "第一", "最后",
    "一样", "不同"
}


GENERIC_NOUNS = {
    "人", "时候", "东西",
    "事情", "事",
    "地方", "方面",
    "情况", "问题",
    "一个", "这个", "那个",
    "大家", "别人"
}


GENERIC_WORDS = {
    "是", "有", "在", "了", "的",
    "地", "得", "着", "过",
    "就", "都", "也", "又", "还",
    "什么", "怎么",
    "这样", "那样",
    "来", "去",
    "会", "能",
    "说", "想",
    "到", "叫"
}



# =========================================================
# GENERIC CONTENT-PURITY FILTERS
# These correct recurrent Chinese POS tagging errors.
# They are linguistic rules only; no sentiment labels/test
# results were used to define them.
# =========================================================

CONTENT_REJECT_EXACT = {
    "明白", "知道", "觉得", "认为", "以为",
    "看", "听", "说", "想",
    "会", "能", "叫",
    "来", "去", "到",
    "跟", "让", "把", "被",
    "带到"
}

STRUCTURAL_SINGLETON_CONTENT = {
    "大", "小",
    "上", "下",
    "前", "后",
    "中", "内", "外",
    "左", "右",
    "东", "西", "南", "北"
}

PRONOUN_CONTAMINATION_CHARS = {
    "我", "你", "他", "她", "它",
    "咱", "您", "谁"
}

FUNCTION_LIKE_PREFIXES = (
    "别跟",
    "跟我", "跟你", "跟他", "跟她", "跟它",
    "让我", "让你", "让他", "让她",
    "把我", "把你", "把他", "把她"
)


NOUN_POS_PREFIXES = (
    "n",
)


NOUN_POS_EXACT = {
    "vn",
    "eng"
}


# =========================================================
# TOKENIZATION / ALIGNMENT
# =========================================================

def normalize_text(text):
    return str(
        text
    ).lower()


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
        token_type = (
            torch.zeros_like(
                ids
            )
        )
    else:
        token_type = (
            token_type[
                0
            ].long()
        )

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
            int(
                start
            ),
            int(
                end
            )
        )
        for start, end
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
        stored.shape[
            -1
        ]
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

    # One documented distributed CH-SIMS
    # raw_text/text_bert suffix discrepancy.
    if len(
        text
    ) > 0:
        shorter = text[
            :-1
        ]

        (
            short_local,
            short_offsets
        ) = encode_with_offsets(
            tokenizer,
            shorter,
            max_length
        )

        if torch.equal(
            short_local,
            stored
        ):
            return {
                "status": (
                    "documented_source_"
                    "suffix_mismatch"
                ),
                "model_text": shorter,
                "offsets": (
                    short_offsets
                ),
                "encoded": (
                    short_local
                ),
                "removed_suffix": (
                    text[
                        -1
                    ]
                )
            }

    return {
        "status": "unresolved",
        "model_text": text,
        "offsets": offsets,
        "encoded": local,
        "removed_suffix": ""
    }


# =========================================================
# JIEBA SEGMENTATION
# =========================================================

def segmented_pieces(
    text
):
    pieces = []

    cursor = 0

    for pair in pseg.cut(
        text
    ):
        word = str(
            pair.word
        )

        pos = str(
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
                "pos": pos,
                "start": int(
                    start
                ),
                "end": int(
                    end
                )
            }
        )

        cursor = end

    return pieces


def is_punctuation(
    word
):
    return bool(
        re.fullmatch(
            r"[\W_]+",
            word,
            flags=re.UNICODE
        )
    )


# =========================================================
# APPRAISAL EXTRACTION
# =========================================================

def adjective_is_appraisal(
    word
):
    if word in (
        STRUCTURAL_ADJECTIVES
    ):
        return False

    if len(
        word
    ) == 1:
        return (
            word
            in ONE_CHAR_APPRAISAL
        )

    return True


def piece_is_appraisal(
    piece
):
    word = piece[
        "word"
    ]

    pos = piece[
        "pos"
    ]

    if (
        word
        in EVALUATIVE_VERBS
    ):
        return True

    if (
        word
        in APPRAISAL_PHRASES
    ):
        return True

    if pos.startswith(
        "a"
    ):
        return adjective_is_appraisal(
            word
        )

    return False


def phrase_appraisals(
    text
):
    nodes = []

    for phrase in sorted(
        APPRAISAL_PHRASES,
        key=len,
        reverse=True
    ):
        start = 0

        while True:
            index = text.find(
                phrase,
                start
            )

            if index < 0:
                break

            end = (
                index
                + len(
                    phrase
                )
            )

            nodes.append(
                {
                    "type": (
                        "appraisal"
                    ),
                    "canonical": (
                        phrase.lower()
                    ),
                    "surface": (
                        text[
                            index:end
                        ]
                    ),
                    "start": int(
                        index
                    ),
                    "end": int(
                        end
                    ),
                    "head_word": (
                        phrase
                    ),
                    "pos": (
                        "phrase"
                    ),
                    "modifiers": []
                }
            )

            start = (
                index
                + 1
            )

    return nodes


def piece_appraisals(
    text,
    pieces
):
    nodes = []

    for index, piece in enumerate(
        pieces
    ):
        if not piece_is_appraisal(
            piece
        ):
            continue

        start = piece[
            "start"
        ]

        end = piece[
            "end"
        ]

        modifiers = []

        j = (
            index
            - 1
        )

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

            if (
                previous
                in NEGATIONS
                or previous
                in INTENSIFIERS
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

        nodes.append(
            {
                "type": (
                    "appraisal"
                ),
                "canonical": (
                    surface.lower()
                ),
                "surface": (
                    surface
                ),
                "start": int(
                    start
                ),
                "end": int(
                    end
                ),
                "head_word": (
                    piece[
                        "word"
                    ]
                ),
                "pos": (
                    piece[
                        "pos"
                    ]
                ),
                "modifiers": (
                    modifiers
                )
            }
        )

    return nodes


# =========================================================
# CONTENT EXTRACTION
# =========================================================

def noun_like(
    piece
):
    word = piece[
        "word"
    ]

    pos = piece[
        "pos"
    ]

    if (
        not word.strip()
        or is_punctuation(
            word
        )
    ):
        return False

    if word in GENERIC_WORDS:
        return False

    if word in CONTENT_REJECT_EXACT:
        return False

    if (
        len(word) == 1
        and word
        in STRUCTURAL_SINGLETON_CONTENT
    ):
        return False

    # Jieba occasionally tags a one-character
    # fragment of a person's name as nr.
    if (
        pos.startswith("nr")
        and len(word) == 1
    ):
        return False

    # Reject pronoun/function phrases that Jieba
    # incorrectly labels as proper nouns.
    if (
        pos.startswith("nr")
        and any(
            char in word
            for char
            in PRONOUN_CONTAMINATION_CHARS
        )
    ):
        return False

    if any(
        word.startswith(prefix)
        for prefix
        in FUNCTION_LIKE_PREFIXES
    ):
        return False

    if (
        pos
        in NOUN_POS_EXACT
    ):
        return True

    if pos.startswith(
        NOUN_POS_PREFIXES
    ):
        return True

    return False


def content_noun_phrases(
    text,
    pieces
):
    nodes = []

    index = 0

    while index < len(
        pieces
    ):
        piece = pieces[
            index
        ]

        if not noun_like(
            piece
        ):
            index += 1
            continue

        group = [
            piece
        ]

        j = (
            index
            + 1
        )

        while (
            j < len(
                pieces
            )
            and noun_like(
                pieces[
                    j
                ]
            )
            and pieces[
                j - 1
            ][
                "end"
            ]
            == pieces[
                j
            ][
                "start"
            ]
        ):
            group.append(
                pieces[
                    j
                ]
            )

            j += 1

        start = group[
            0
        ][
            "start"
        ]

        end = group[
            -1
        ][
            "end"
        ]

        surface = text[
            start:end
        ]

        # Skip generic one-word nouns,
        # but allow them when part of a
        # meaningful multi-word noun phrase.
        if not (
            len(
                group
            ) == 1
            and group[
                0
            ][
                "word"
            ]
            in GENERIC_NOUNS
        ):
            nodes.append(
                {
                    "type": (
                        "content"
                    ),
                    "canonical": (
                        surface.lower()
                    ),
                    "surface": (
                        surface
                    ),
                    "start": int(
                        start
                    ),
                    "end": int(
                        end
                    ),
                    "head_word": (
                        group[
                            -1
                        ][
                            "word"
                        ]
                    ),
                    "pos": "+".join(
                        x[
                            "pos"
                        ]
                        for x in group
                    ),
                    "modifiers": []
                }
            )

        index = j

    return nodes


# =========================================================
# DEDUPLICATION
# =========================================================

def overlaps(
    left,
    right
):
    return not (
        left[
            "end"
        ]
        <= right[
            "start"
        ]
        or right[
            "end"
        ]
        <= left[
            "start"
        ]
    )


def deduplicate_appraisals(
    nodes
):
    # Prefer longer appraisal phrases.
    ordered = sorted(
        nodes,
        key=lambda x: (
            -(
                x[
                    "end"
                ]
                - x[
                    "start"
                ]
            ),
            x[
                "start"
            ]
        )
    )

    kept = []

    for node in ordered:
        if any(
            overlaps(
                node,
                other
            )
            for other in kept
        ):
            continue

        kept.append(
            node
        )

    return sorted(
        kept,
        key=lambda x: (
            x[
                "start"
            ],
            x[
                "end"
            ]
        )
    )


def extract_candidates(
    text
):
    pieces = segmented_pieces(
        text
    )

    appraisal = (
        phrase_appraisals(
            text
        )
        + piece_appraisals(
            text,
            pieces
        )
    )

    appraisal = (
        deduplicate_appraisals(
            appraisal
        )
    )

    content = (
        content_noun_phrases(
            text,
            pieces
        )
    )

    # Appraisal gets priority when a
    # content noun span overlaps it.
    filtered_content = []

    for node in content:
        if any(
            overlaps(
                node,
                appraisal_node
            )
            for appraisal_node
            in appraisal
        ):
            continue

        filtered_content.append(
            node
        )

    output = (
        filtered_content
        + appraisal
    )

    unique = {}

    for node in output:
        key = (
            node[
                "type"
            ],
            node[
                "start"
            ],
            node[
                "end"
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


# =========================================================
# BERT TOKEN ALIGNMENT
# =========================================================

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
            if (
                token_start
                == token_end
            ):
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
