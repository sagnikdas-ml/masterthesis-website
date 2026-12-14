from __future__ import annotations

import pandas as pd

from .text import (
    MATH_RE, bengali_chars, duplicate_options, has_meta_leak, has_placeholder, normalize, numbers,
    option_labels, repeat_ratio, sentence_chrf,
)

SOURCE_FEATURES = ["src_chars", "src_words", "src_numbers", "src_options", "src_math_symbols"]
TRANSLATION_FEATURES = [
    "len_ratio_chars", "len_ratio_words", "num_missing", "num_extra", "option_missing",
    "bn_residue_chars", "meta_leak", "placeholder_leak", "repeat_ratio", "option_collapse",
]
BACKTRANSLATION_FEATURES = ["bt_chrf", "bt_num_missing", "bt_num_extra", "bt_option_missing", "bt_bn_residue"]


def source_signals(source_bn: str) -> dict:
    return {
        "src_chars": len(source_bn),
        "src_words": len(normalize(source_bn).split()),
        "src_numbers": sum(numbers(source_bn).values()),
        "src_options": len(option_labels(source_bn)),
        "src_math_symbols": len(MATH_RE.findall(source_bn)),
    }


def translation_signals(source_bn: str, en_text: str) -> dict:
    src_nums, en_nums = numbers(source_bn), numbers(en_text)
    src_len = max(len(source_bn), 1)
    src_words = max(len(normalize(source_bn).split()), 1)
    return {
        "len_ratio_chars": len(en_text) / src_len,
        "len_ratio_words": len(normalize(en_text).split()) / src_words,
        "num_missing": sum((src_nums - en_nums).values()),
        "num_extra": sum((en_nums - src_nums).values()),
        "option_missing": len(option_labels(source_bn) - option_labels(en_text)),
        "bn_residue_chars": bengali_chars(en_text),
        "meta_leak": has_meta_leak(en_text),
        "placeholder_leak": has_placeholder(en_text),
        "repeat_ratio": repeat_ratio(en_text),
        "option_collapse": duplicate_options(en_text),
    }


def backtranslation_signals(source_bn: str, bt_text: str) -> dict:
    src_nums, bt_nums = numbers(source_bn), numbers(bt_text)
    return {
        "bt_chrf": sentence_chrf(source_bn, bt_text),
        "bt_num_missing": sum((src_nums - bt_nums).values()),
        "bt_num_extra": sum((bt_nums - src_nums).values()),
        "bt_option_missing": len(option_labels(source_bn) - option_labels(bt_text)),
        "bt_bn_residue": bengali_chars(bt_text),
    }


def build_features(frame: pd.DataFrame, with_source: bool = True) -> pd.DataFrame:
    rows = []
    for source, en in zip(frame["source_bn"].fillna(""), frame["en_text"].fillna("")):
        row = {}
        if with_source:
            row.update(source_signals(source))
        row.update(translation_signals(source, en))
        rows.append(row)
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
