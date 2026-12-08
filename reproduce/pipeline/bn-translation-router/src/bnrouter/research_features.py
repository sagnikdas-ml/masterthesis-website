from __future__ import annotations

import re
from difflib import SequenceMatcher
from itertools import combinations

import numpy as np

from .text import bengali_chars, light, normalise, numbers, repeat_ratio

OPTION = re.compile(r"(?m)^\s*\(?([A-D])[.)]\s*")
INSTRUCTION = re.compile(
    r"(?im)^\s*(?:Return only one option label|শুধু একটি অপশন লেবেল দিন)[^\n]*$"
)
META = re.compile(
    r"(?i)\b(?:here['’]?s? (?:is )?(?:the |a |my )?translation|english translation|"
    r"the translation (?:of|is)|translated (?:text|version|sentence)|translator['’]?s? note)\b"
)
PLACEHOLDER = re.compile(r"__(?:[A-Z]+_KEEP_\d+|MT_KEEP_\d+)__")
MATH = re.compile(r"[=+\-−×÷^*/<>≤≥√∑∫≈%π]")
EQUATION = re.compile(r"[A-Za-z0-9().]+\s*[=+−×÷^*/≤≥<>]\s*[A-Za-z0-9().]+")
HTML = re.compile(r"</?[A-Za-z][^>]*>")
LATIN = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{1,}\b")
BN_NEG = re.compile(r"(?<![ঀ-৿])(?:না|নয়|নয়|নেই|ব্যতীত|অসত্য|ভুল)(?![ঀ-৿])")
EN_NEG = re.compile(r"(?i)\b(?:not|no|never|except|incorrect|false|neither|without)\b")
LANGUAGE_TASK = re.compile(r"বানান|উচ্চারণ|সমার্থ|বিপরীতার্থ|বাগধারা|সন্ধি|সমাস|প্রত্যয়|ব্যাকরণ|ধ্বনি|বর্ণ")

GROUPS = {
    "length": ["s_log_chars", "s_log_words", "s_log_lines", "s_option_fraction",
               "x_log_char_ratio", "x_log_word_ratio"],
    "numbers_equations": ["s_numbers", "s_math", "s_equations", "x_num_missing",
                          "x_num_extra", "x_num_recall", "x_math_missing", "x_equation_missing"],
    "artifacts": ["s_html", "x_html", "x_meta", "x_placeholder", "x_repetition", "x_bn_fraction"],
    "options": ["s_option_count", "s_option_similarity", "s_option_duplicate",
                "x_option_missing", "x_new_option_collapse", "x_option_similarity_change"],
    "language": ["s_language_task", "s_negation", "s_latin_fraction", "s_lexical_diversity",
                 "x_negation_missing", "x_latin_anchor_missing"],
}


def body(text: str) -> str:
    return INSTRUCTION.sub("", str(text)).strip()


def question_options(text: str) -> tuple[str, dict[str, str]]:
    text = body(text)
    matches = list(OPTION.finditer(text))
    options = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        options[match.group(1)] = text[match.end():end].strip()
    return text[:matches[0].start()].strip() if matches else text, options


def option_similarity(options: dict[str, str]) -> float:
    values = [normalise(x).casefold() for x in options.values()]
    return max((SequenceMatcher(None, a, b, autojunk=False).ratio()
                for a, b in combinations(values, 2)), default=0.0)


def duplicate(options: dict[str, str]) -> bool:
    values = [normalise(x).casefold() for x in options.values()]
    return len(values) != len(set(values))


def pair_features(source: str, translation: str) -> dict[str, float]:
    source, translation = body(source), body(translation)
    src, en = light(source), light(translation)
    sw, ew = normalise(src).split(), normalise(en).split()
    _, so = question_options(src)
    _, eo = question_options(en)
    sn, tn = numbers(src), numbers(en)
    sm, tm = __import__("collections").Counter(MATH.findall(src)), __import__("collections").Counter(MATH.findall(en))
    eq = {re.sub(r"\s+", "", x) for x in EQUATION.findall(src)}
    en_compact = re.sub(r"\s+", "", en)
    anchors = set(LATIN.findall(src))
    en_anchors = set(LATIN.findall(en))
    return {
        "s_log_chars": np.log1p(len(src)), "s_log_words": np.log1p(len(sw)),
        "s_log_lines": np.log1p(len(src.splitlines())),
        "s_option_fraction": sum(map(len, so.values())) / max(len(src), 1),
        "s_numbers": sum(sn.values()), "s_math": sum(sm.values()), "s_equations": len(eq),
        "s_html": bool(HTML.search(src)), "s_option_count": len(so),
        "s_option_similarity": option_similarity(so), "s_option_duplicate": duplicate(so),
        "s_language_task": bool(LANGUAGE_TASK.search(src)), "s_negation": bool(BN_NEG.search(src)),
        "s_latin_fraction": sum(c.isascii() and c.isalpha() for c in src) / max(len(src), 1),
        "s_lexical_diversity": len(set(sw)) / max(len(sw), 1),
        "x_log_char_ratio": np.log((len(en) + 1) / (len(src) + 1)),
        "x_log_word_ratio": np.log((len(ew) + 1) / (len(sw) + 1)),
        "x_num_missing": sum((sn - tn).values()), "x_num_extra": sum((tn - sn).values()),
        "x_num_recall": sum((sn & tn).values()) / max(sum(sn.values()), 1) if sn else 1.0,
        "x_math_missing": sum((sm - tm).values()),
        "x_equation_missing": sum(x not in en_compact for x in eq),
        "x_html": bool(HTML.search(en)), "x_meta": bool(META.search(en)),
        "x_placeholder": bool(PLACEHOLDER.search(en)), "x_repetition": repeat_ratio(en),
        "x_bn_fraction": bengali_chars(en) / max(len(en), 1),
        "x_option_missing": len(set(so) - set(eo)),
        "x_new_option_collapse": duplicate(eo) and not duplicate(so),
        "x_option_similarity_change": option_similarity(eo) - option_similarity(so),
        "x_negation_missing": bool(BN_NEG.search(src)) and not bool(EN_NEG.search(en)),
        "x_latin_anchor_missing": len(anchors - en_anchors) / max(len(anchors), 1),
    }
