#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd


HERE = Path(__file__).resolve().parent
CLAUDE_DIR = HERE.parent
sys.path.insert(0, str(CLAUDE_DIR))

from common import (
    MODEL_ID,
    ClaudeRequest,
    atomic_json,
    conservative_cost,
    digest_rows,
    request_metadata,
    run_realtime,
    utc_now,
)
from sarvam import MODEL_ID as TRANSLATION_MODEL_ID
from sarvam import SarvamTranslator, valid_english


REPO_ROOT = CLAUDE_DIR.parents[2]
BENCHMARK_DIR = REPO_ROOT / "benchmarks/BenNumEval"
RUNS_DIR = HERE / "runs"
PROGRESS = RUNS_DIR / "responses.jsonl"
TASK_SPECS = (
    ("CA", "Task1(CA).csv", "Commonsense + Arithmetic", "numeric"),
    ("DS", "Task2(DS).csv", "Domain-Specific", "numeric"),
    ("CQ", "Task3(CQ).csv", "Commonsense + Quantitative", "binary_choice"),
    ("FiB", "Task4(FiB).csv", "Fill-in-the-Blanks", "numeric"),
    ("QNLI", "Task5(QNLI).csv", "Quantitative NLI", "nli"),
    ("AWP", "Task6(AWP).csv", "Arithmetic Word Problems", "numeric"),
)
BN_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
LABEL_PATTERN = re.compile(r"(?<![A-Z])(?:OPTION|ANSWER|ANS|উত্তর)?\s*[:.)-]*\s*([AB])(?![A-Z])", re.I)
NLI_PATTERN = re.compile(r"\b(entailment|contradiction|neutral)\b", re.I)
NUMBER_PATTERN = re.compile(
    r"(?<![\w<])[-+]?[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?"
    r"(?:\s*/\s*[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?)?(?![\w>])"
)
TRANSLATION_SYSTEM = (
    "Translate this Bengali text into English. Return only English text. Preserve numerals, equations, "
    "symbols, units, and named entities, but do not leave Bengali characters."
)
TRANSLATION_RETRY_SYSTEM = (
    "Translate every Bengali word below into English. Return only English text with no Bengali characters. "
    "Preserve numerals, equations, symbols, units, and named entities."
)
DIRECT_SYSTEM = "চাওয়া আউটপুট ফরম্যাটটি ঠিকভাবে অনুসরণ করুন। শুধু উত্তর লিখুন, কোনো ব্যাখ্যা নয়।"
ENGLISH_SYSTEM = "Follow the requested output format exactly. Return only the answer and no explanation."


def normal_text(value: object) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", str(value or ""))
        .translate(BN_TO_ASCII_DIGITS)
        .strip()
        .split()
    )


def normalize_numeric(value: object) -> str:
    text = normal_text(value).replace(" ", "")
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        return f"{normalize_numeric(numerator)}/{normalize_numeric(denominator)}"
    percent = text.endswith("%")
    if percent:
        text = text[:-1]
    if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", text):
        sign = "-" if text.startswith("-") else ""
        text = text.lstrip("+-").replace(",", ".")
        if "." in text:
            integer, decimal = text.split(".", 1)
            text = f"{integer.lstrip('0') or '0'}.{decimal.rstrip('0') or '0'}"
        else:
            text = text.lstrip("0") or "0"
        return sign + text + ("%" if percent else "")
    return normal_text(value).casefold()


def normalize_gold(answer: object, kind: str) -> str:
    if kind == "binary_choice":
        match = re.search(r"([12])", normal_text(answer))
        if not match:
            raise ValueError(f"Unexpected CQ answer: {answer!r}")
        return "A" if match.group(1) == "1" else "B"
    if kind == "nli":
        answer_text = normal_text(answer).casefold()
        if answer_text not in {"entailment", "contradiction", "neutral"}:
            raise ValueError(f"Unexpected QNLI answer: {answer!r}")
        return answer_text
    return normalize_numeric(answer)


def normalize_prediction(raw: object, kind: str) -> str:
    text = str(raw or "").strip()
    if kind == "binary_choice":
        matches = LABEL_PATTERN.findall(text.upper())
        return matches[-1].upper() if matches else ""
    if kind == "nli":
        matches = NLI_PATTERN.findall(text)
        return matches[-1].casefold() if matches else ""
    matches = NUMBER_PATTERN.findall(text)
    return normalize_numeric(matches[-1]) if matches else ""


def read_benchmark() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for task_type, filename, description, kind in TASK_SPECS:
        source = pd.read_csv(BENCHMARK_DIR / filename, keep_default_na=False)
        missing = {"Q No.", "Answer"}.difference(source.columns)
        if missing:
            raise KeyError(f"{filename} is missing {sorted(missing)}")
        for _, item in source.iterrows():
            number = normal_text(item["Q No."])
            rows.append({
                "sample_id": f"{task_type}-{number}",
                "source_csv": filename,
                "task_type": task_type,
                "task_description": description,
                "answer_kind": kind,
                "question_no": number,
                "gold_answer_raw": normal_text(item["Answer"]),
                "gold_answer": normalize_gold(item["Answer"], kind),
                "domain": normal_text(item.get("Domain", "")),
                "sub_domain": normal_text(item.get("Sub-Domain", "")),
                "question": normal_text(item.get("Question", "")),
                "premise": normal_text(item.get("Premise", "")),
                "hypothesis": normal_text(item.get("Hypothesis", "")),
                "option_a": normal_text(item.get("option1", "")),
                "option_b": normal_text(item.get("option2", "")),
            })
    frame = pd.DataFrame(rows)
    if len(frame) != 3_255 or frame.sample_id.duplicated().any():
        raise ValueError("BenNumEval must contain 3,255 rows with unique sample IDs")
    return frame


def format_prompt(row: pd.Series | dict[str, object], language: str, *, instruction: bool = True) -> str:
    kind = str(row["answer_kind"])
    if kind == "binary_choice":
        body = f"{row['question']}\n\nA. {row['option_a']}\nB. {row['option_b']}"
        suffix = "সঠিক বিকল্পটি বেছে নিন। কেবল A অথবা B লিখুন।" if language == "bn" else "Choose the correct option. Return only A or B."
    elif kind == "nli":
        body = f"Premise: {row['premise']}\n\nHypothesis: {row['hypothesis']}"
        suffix = (
            "প্রিমাইসের ভিত্তিতে হাইপোথিসিসটি entailment, contradiction, নাকি neutral তা নির্ধারণ করুন। "
            "কেবল entailment, contradiction, অথবা neutral লিখুন।"
            if language == "bn"
            else "Classify the hypothesis against the premise as entailment, contradiction, or neutral. "
            "Return only entailment, contradiction, or neutral."
        )
    else:
        body = str(row["question"])
        suffix = (
            "সমস্যাটি সমাধান করুন। কেবল চূড়ান্ত সংখ্যাগত উত্তরটি লিখুন; কোনো ব্যাখ্যা নয়।"
            if language == "bn"
            else "Solve the problem. Return only the final numerical answer; do not explain."
        )
    return body + (f"\n\n{suffix}" if instruction else "")


def translation_fields(row: pd.Series) -> list[tuple[str, str]]:
    if row.answer_kind == "binary_choice":
        return [("question", row.question), ("option_a", row.option_a), ("option_b", row.option_b)]
    if row.answer_kind == "nli":
        return [("premise", row.premise), ("hypothesis", row.hypothesis)]
    return [("question", row.question)]


def output_path(task_type: str) -> Path:
    filename = next(filename for code, filename, _, _ in TASK_SPECS if code == task_type)
    return RUNS_DIR / f"{Path(filename).stem}_results.csv"


def source_digest(frame: pd.DataFrame) -> str:
    return digest_rows(
        zip(
            frame.sample_id, frame.question, frame.premise, frame.hypothesis,
            frame.option_a, frame.option_b, frame.gold_answer,
        )
    )


def checkpoint(frame: pd.DataFrame, path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")
    atomic_json(path.with_suffix(".metadata.json"), metadata)


def resume(frame: pd.DataFrame, path: Path, digest: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.exists():
        return frame, {}
    old = pd.read_csv(path, keep_default_na=False)
    if old.get("sample_id", pd.Series(dtype=object)).tolist() != frame.sample_id.tolist():
        raise RuntimeError(f"Existing output has different rows: {path}")
    metadata_path = path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    if metadata.get("source_sha256") and metadata["source_sha256"] != digest:
        raise RuntimeError(f"Existing output digest differs: {path}")
    for column in old:
        if column not in frame:
            frame[column] = old[column].tolist()
    return frame, metadata


def apply_results(
    frame: pd.DataFrame,
    requests: list[ClaudeRequest],
    results: dict[str, dict[str, Any]],
    prefix: str,
    indexes: list[int],
) -> None:
    columns = (f"{prefix}_raw_response", f"{prefix}_prediction", f"{prefix}_error", f"{prefix}_generation_seconds")
    for column in columns:
        if column not in frame:
            frame[column] = ""
    for index, request in zip(indexes, requests):
        item = results.get(request.custom_id, {"response": "", "error": "not completed", "seconds": ""})
        raw = str(item.get("response", ""))
        frame.at[index, columns[0]] = raw
        frame.at[index, columns[1]] = normalize_prediction(raw, str(frame.at[index, "answer_kind"]))
        frame.at[index, columns[2]] = str(item.get("error", ""))
        frame.at[index, columns[3]] = item.get("seconds", "")


def translate_task(frame: pd.DataFrame) -> None:
    for column in ("translated_prompt_en", "translation_error", "translation_seconds"):
        if column not in frame:
            frame[column] = ""
    pending = [
        index for index in frame.index
        if not valid_english(frame.at[index, "translated_prompt_en"])
        and not str(frame.at[index, "translation_error"]).strip()
    ]
    if not pending:
        print("Stage 2/3: Sarvam translations already checkpointed", flush=True)
        return
    texts: list[str] = []
    owners: list[int] = []
    fields: list[str] = []
    for index in pending:
        for field, value in translation_fields(frame.loc[index]):
            texts.append(str(value))
            owners.append(index)
            fields.append(field)
    print(
        f"Stage 2/3: fresh Sarvam translation ({len(pending)} questions, {len(texts)} components)",
        flush=True,
    )
    translator = SarvamTranslator(batch_size=8, max_new_tokens=512)
    try:
        translated = translator.translate(
            texts,
            system=TRANSLATION_SYSTEM,
            retry_system=TRANSLATION_RETRY_SYSTEM,
            prefix="BENNUM",
        )
    finally:
        translator.close()
    by_row: dict[int, dict[str, Any]] = {
        index: {"values": {}, "errors": [], "seconds": 0.0} for index in pending
    }
    for owner, field, item in zip(owners, fields, translated):
        by_row[owner]["values"][field] = item.text
        if item.error:
            by_row[owner]["errors"].append(item.error)
        by_row[owner]["seconds"] += item.seconds or 0.0
    for index in pending:
        item = by_row[index]
        if item["errors"]:
            frame.at[index, "translation_error"] = "; ".join(item["errors"])
            continue
        translated_row = frame.loc[index].copy()
        for field, value in item["values"].items():
            translated_row[field] = value
        prompt = format_prompt(translated_row, "en")
        if valid_english(prompt):
            frame.at[index, "translated_prompt_en"] = prompt
            frame.at[index, "translation_seconds"] = item["seconds"]
        else:
            frame.at[index, "translation_error"] = (
                "Translation validation failed after prompt assembly: Bengali script remains."
            )


def run_task(frame: pd.DataFrame, concurrency: int) -> tuple[Path, dict[str, Any]]:
    task_type = str(frame.task_type.iloc[0])
    path = output_path(task_type)
    digest = source_digest(frame)
    frame, old_metadata = resume(frame, path, digest)
    if old_metadata.get("status") == "complete" and old_metadata.get("model") == MODEL_ID:
        print(f"Complete output already exists: {path}")
        return path, old_metadata
    frame["prompt_content_bn"] = [format_prompt(row, "bn", instruction=False) for _, row in frame.iterrows()]
    frame["direct_prompt_bn"] = [format_prompt(row, "bn") for _, row in frame.iterrows()]
    base = {
        "benchmark": "bennumeval",
        "task_type": task_type,
        "model": MODEL_ID,
        "translation_model": TRANSLATION_MODEL_ID,
        "translation_validation_version": 1,
        "api_mode": "realtime_messages",
        "comparison": "direct_bengali_vs_fresh_sarvam_english",
        "source_sha256": digest,
        "rows": len(frame),
        "request_concurrency": concurrency,
    }
    direct_requests = [
        ClaudeRequest(f"direct_{task_type}_{index:06d}", DIRECT_SYSTEM, str(row.direct_prompt_bn), 16)
        for index, row in frame.iterrows()
    ]
    print(f"Stage 1/3: direct Bengali Claude generation ({len(frame)} rows)", flush=True)
    direct_results = run_realtime(direct_requests, PROGRESS, concurrency=concurrency)
    apply_results(frame, direct_requests, direct_results, "direct", list(frame.index))
    checkpoint(frame, path, {
        **base,
        "status": "direct_complete",
        "direct_api": request_metadata(direct_requests, direct_results),
        "updated_at": utc_now(),
    })

    translate_task(frame)
    valid = frame.translated_prompt_en.map(valid_english) & frame.translation_error.astype(str).str.strip().eq("")
    checkpoint(frame, path, {
        **base,
        "status": "translation_complete",
        "translation_valid_rows": int(valid.sum()),
        "translation_rejected_rows": int((~valid).sum()),
        "updated_at": utc_now(),
    })
    valid_rows = frame.index[valid]
    mt_requests = [
        ClaudeRequest(
            f"sarvam_{task_type}_{index:06d}", ENGLISH_SYSTEM,
            str(frame.at[index, "translated_prompt_en"]), 16,
        )
        for index in valid_rows
    ]
    print(f"Stage 3/3: Claude generation from fresh Sarvam English ({len(mt_requests)} rows)", flush=True)
    mt_results = run_realtime(mt_requests, PROGRESS, concurrency=concurrency)
    apply_results(frame, mt_requests, mt_results, "sarvam", list(valid_rows))
    for column in ("sarvam_raw_response", "sarvam_prediction", "sarvam_error", "sarvam_generation_seconds"):
        if column not in frame:
            frame[column] = ""
    frame.loc[~valid, "sarvam_error"] = frame.loc[~valid, "translation_error"]
    frame["direct_correct"] = frame.direct_prediction.eq(frame.gold_answer)
    frame["sarvam_correct"] = frame.sarvam_prediction.eq(frame.gold_answer)
    frame["comparison_outcome"] = [
        "both_correct" if direct and translated else "direct_only" if direct else "mt_only" if translated else "neither_correct"
        for direct, translated in zip(frame.direct_correct, frame.sarvam_correct)
    ]
    direct_api = request_metadata(direct_requests, direct_results)
    mt_api = request_metadata(mt_requests, mt_results)
    failures = direct_api["failed_requests"] + mt_api["failed_requests"]
    metadata = {
        **base,
        "status": "complete" if failures == 0 else "partial",
        "translation_valid_rows": int(valid.sum()),
        "translation_rejected_rows": int((~valid).sum()),
        "direct_accuracy_all_rows": float(frame.direct_correct.mean()),
        "direct_accuracy_paired_rows": float(frame.loc[valid, "direct_correct"].mean()),
        "sarvam_accuracy_paired_rows": float(frame.loc[valid, "sarvam_correct"].mean()),
        "comparison_outcomes_paired_rows": frame.loc[valid, "comparison_outcome"].value_counts().to_dict(),
        "direct_api": direct_api,
        "sarvam_api": mt_api,
        "actual_cost_usd": round(direct_api["estimated_cost_usd"] + mt_api["estimated_cost_usd"], 6),
        "updated_at": utc_now(),
    }
    checkpoint(frame, path, metadata)
    if failures:
        raise RuntimeError(f"{task_type} is partial: {failures} Claude requests failed")
    print(f"Saved complete {task_type} results: {path}", flush=True)
    return path, metadata


def run(concurrency: int, max_cost_usd: float) -> list[Path]:
    full = read_benchmark()
    all_direct = [
        ClaudeRequest(f"estimate_{index:06d}", DIRECT_SYSTEM, format_prompt(row, "bn"), 16)
        for index, (_, row) in enumerate(full.iterrows())
    ]
    estimate = conservative_cost(all_direct + [
        ClaudeRequest(f"estimate_mt_{index:06d}", ENGLISH_SYSTEM, item.prompt, 16)
        for index, item in enumerate(all_direct)
    ])
    print(
        f"benchmark=bennumeval rows={len(full)} realtime_requests_at_most={len(all_direct) * 2} "
        f"conservative_max_cost_usd={estimate:.2f}",
        flush=True,
    )
    if estimate > max_cost_usd:
        raise RuntimeError(
            f"Refusing paid run: ${estimate:.2f} estimate exceeds ${max_cost_usd:.2f} ceiling"
        )
    outputs: list[Path] = []
    summaries: dict[str, Any] = {}
    for task_type, _, description, _ in TASK_SPECS:
        task = full.loc[full.task_type.eq(task_type)].copy().reset_index(drop=True)
        print(f"=== {task_type}: {description} ({len(task)} questions) ===", flush=True)
        path, metadata = run_task(task, concurrency)
        outputs.append(path)
        summaries[task_type] = metadata
    atomic_json(RUNS_DIR / "run.metadata.json", {
        "benchmark": "bennumeval",
        "model": MODEL_ID,
        "translation_model": TRANSLATION_MODEL_ID,
        "api_mode": "realtime_messages",
        "status": "complete",
        "rows": len(full),
        "tasks": summaries,
        "updated_at": utc_now(),
    })
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--max-cost-usd", type=float, default=10.0)
    arguments = parser.parse_args()
    run(arguments.concurrency, arguments.max_cost_usd)
