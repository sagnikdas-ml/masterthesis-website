from __future__ import annotations

import re
import unicodedata
from collections import Counter

BN_TO_ASCII = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BENGALI_RE = re.compile(r"[ঀ-৿]")
PLACEHOLDER_RE = re.compile(r"__[A-Z]+_KEEP_\d+__")
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
OPTION_RE = re.compile(r"(?m)^\s*\(?([A-Da-d])[.)]\s")
MATH_RE = re.compile(r"[=+×÷^*/<>≤≥√]")
META_RE = re.compile(
    r"\b(?:the translation (?:of|is)|english translation|here is (?:the|a|my) translation|"
    r"translation of the (?:given|following)|translated (?:text|version|sentence)|"
    r"this translates|translates to)\b",
    re.IGNORECASE,
)
SPACE_RE = re.compile(r"\s+")


def light(text: object) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).translate(BN_TO_ASCII)


def normalize(text: object) -> str:
    return SPACE_RE.sub(" ", light(text)).strip()


def _canonical_number(token: str) -> str:
    if "." in token:
        whole, frac = token.split(".", 1)
        frac = frac.rstrip("0")
        whole = whole.lstrip("0") or "0"
        return whole + ("." + frac if frac else "")
    return token.lstrip("0") or "0"


def numbers(text: object) -> Counter:
    value = THOUSANDS_RE.sub("", PLACEHOLDER_RE.sub(" ", light(text)))
    return Counter(_canonical_number(tok) for tok in NUMBER_RE.findall(value))


def option_labels(text: object) -> frozenset[str]:
    return frozenset(m.upper() for m in OPTION_RE.findall(light(text)))


OPTION_TEXT_RE = re.compile(r"(?m)^\s*\(?([A-Da-d])[.)]\s*(.+?)\s*$")


def duplicate_options(text: object) -> bool:
    options = {k.upper(): " ".join(v.lower().split()) for k, v in OPTION_TEXT_RE.findall(light(text))}
    return len(options) >= 2 and len(set(options.values())) < len(options)


def bengali_chars(text: object) -> int:
    return len(BENGALI_RE.findall(str(text or "")))


def has_meta_leak(text: object) -> bool:
    return bool(META_RE.search(str(text or "")))


def has_placeholder(text: object) -> bool:
    return bool(PLACEHOLDER_RE.search(str(text or "")))


def repeat_ratio(text: object, n: int = 4) -> float:
    words = normalize(text).lower().split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    if len(grams) < 4:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def sentence_chrf(reference: str, hypothesis: str) -> float:
    from sacrebleu.metrics import CHRF

    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref or not hyp:
        return 0.0
    return CHRF(char_order=6, word_order=0).sentence_score(hyp, [ref]).score / 100.0
