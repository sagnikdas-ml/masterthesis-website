from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = re.compile(r"</?[A-Za-z][^<>]*>")
BENCHMARKS = ("belebele", "bennumeval", "bluck", "bnmmlu")
EXPECTED_ROWS = {"belebele": 900, "bennumeval": 3255,
                 "bluck": 2364, "bnmmlu": 119308}


def remove_artifacts(value: object) -> str:
    return ARTIFACT.sub("", str(value))


def _mcq_module():
    path = ROOT / "model-trials/bnmmlu-mt-combined"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import run_bnmmlu_experiment
    return run_bnmmlu_experiment


def _bennum_module():
    path = ROOT / "model-trials/bennumeval-mt-combined"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import run_bennumeval_experiment
    return run_bennumeval_experiment


def load(benchmark: str) -> tuple[pd.DataFrame, Path]:
    if benchmark == "bnmmlu":
        path = ROOT / "benchmarks/BnMMLU/data/full/bnmmlu-full.parquet"
        frame = pd.read_parquet(path)
        required = {"Unique_Serial", "question", "options", "correct_answer"}
        if missing := required - set(frame):
            raise ValueError(f"BnMMLU missing {sorted(missing)}")
        hard_path = ROOT / "benchmarks/BnMMLU/data/hard/bnmmlu-hard.parquet"
        hard_ids = pd.read_parquet(hard_path, columns=["Unique_Serial"])
        if hard_ids.Unique_Serial.duplicated().any():
            raise ValueError("BnMMLU hard IDs are not unique")
        frame = frame.loc[~frame.Unique_Serial.isin(hard_ids.Unique_Serial)].copy()
        frame["sample_id"] = frame.Unique_Serial.map(lambda x: f"bnmmlu-full-{int(x):05d}")
        frame["gold_answer"] = frame.correct_answer.astype(str).str.strip().str.upper()
        frame["options"] = frame.options.map(lambda values: json.dumps(
            [remove_artifacts(value) for value in values], ensure_ascii=False))
        frame["question"] = frame.question.map(remove_artifacts)
    elif benchmark in {"belebele", "bluck"}:
        path = ROOT / ("benchmarks/Belebele/data/belebele_ben_Beng_test.csv" if benchmark == "belebele"
                       else "benchmarks/BLUCK/data/bluck_bn_mcq.csv")
        frame = pd.read_csv(path, keep_default_na=False)
        if missing := {"sample_id", "question", "options", "gold_answer"} - set(frame):
            raise ValueError(f"{benchmark} missing {sorted(missing)}")
        frame["question"] = frame.question.map(remove_artifacts)
        frame["options"] = frame.options.map(lambda value: json.dumps(
            [remove_artifacts(item) for item in json.loads(value)], ensure_ascii=False))
    elif benchmark == "bennumeval":
        module = _bennum_module()
        path = ROOT / "benchmarks/BenNumEval"
        frame = module._read_benchmark(path)
        for field in ("question", "premise", "hypothesis", "option_a", "option_b"):
            frame[field] = frame[field].map(remove_artifacts)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    frame = frame.reset_index(drop=True)
    if len(frame) != EXPECTED_ROWS[benchmark]:
        raise ValueError(f"{benchmark}: expected {EXPECTED_ROWS[benchmark]} source rows, found {len(frame)}")
    if frame.sample_id.duplicated().any():
        raise ValueError(f"{benchmark} has duplicate sample IDs")
    return frame, path


def segments(row: pd.Series, benchmark: str) -> list[str]:
    if benchmark == "bennumeval":
        module = _bennum_module()
        return [str(text) for _, text in module._translation_segments(row)]
    return [str(row.question), *[str(item) for item in json.loads(str(row.options))]]


def direct_prompt(row: pd.Series, benchmark: str) -> str:
    if benchmark == "bennumeval":
        return _bennum_module().format_prompt(row, "bn")
    return _mcq_module().format_mcq(row.question, row.options, "bn")


def mt_prompt(row: pd.Series, benchmark: str, translated: list[str]) -> str:
    if benchmark == "bennumeval":
        module = _bennum_module()
        fields = [key for key, _ in module._translation_segments(row)]
        translated_row = row.copy()
        for field, text in zip(fields, translated):
            translated_row[field] = text
        return module.format_prompt(translated_row, "en")
    return _mcq_module().format_mcq(translated[0], translated[1:], "en")


def system_prompt(benchmark: str, language: str) -> str:
    if benchmark == "bennumeval":
        return ("Follow the requested output format exactly. Return only the answer and no explanation."
                if language == "en" else
                "চাওয়া আউটপুট ফরম্যাটটি ঠিকভাবে অনুসরণ করুন। শুধু উত্তর লিখুন, কোনো ব্যাখ্যা নয়।")
    return ("Answer the multiple-choice question. Return only A, B, C, or D; do not explain."
            if language == "en" else
            "বহুনির্বাচনী প্রশ্নের উত্তর দিন। শুধু A, B, C, অথবা D লিখুন; ব্যাখ্যা নয়।")


def max_tokens(benchmark: str) -> int:
    return 16 if benchmark == "bennumeval" else 8


def score(row: pd.Series, benchmark: str, raw: str) -> tuple[str, bool | None]:
    if benchmark == "bennumeval":
        module = _bennum_module()
        kind = str(row.answer_kind)
        prediction = module.normalize_prediction(raw, kind)
        valid = kind != "numeric" or module.canonical_number(row.gold_answer) is not None
        return prediction, bool(valid and module.answers_equivalent(
            row.gold_answer, prediction, kind, direct_prompt(row, benchmark)))
    module = _mcq_module()
    prediction = module.normalize_prediction(raw)
    return prediction, bool(prediction == str(row.gold_answer).strip().upper())
