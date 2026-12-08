from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from common import (
    MODEL_ID,
    ClaudeRequest,
    atomic_json,
    config_dict,
    conservative_cost,
    digest_rows,
    request_metadata,
    run_realtime,
    utc_now,
)
from sarvam import MODEL_ID as TRANSLATION_MODEL_ID
from sarvam import SarvamTranslator, Translation, valid_english


LABELS = ("A", "B", "C", "D")
LABEL_PATTERN = re.compile(
    r"(?<![A-Z])(?:OPTION|ANSWER|ANS|উত্তর)?\s*[:.)-]*\s*([A-D])(?![A-Z])",
    re.IGNORECASE,
)
BN_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
TRANSLATION_VALIDATION_VERSION = 2
TRANSLATION_SYSTEM = (
    "Translate this Bengali text into English. Return only English text. Preserve numerals, equations, "
    "symbols, and named entities, but do not leave Bengali characters."
)
TRANSLATION_RETRY_SYSTEM = (
    "Translate every Bengali word below into English. Return only English text with no Bengali characters. "
    "Preserve numerals, equations, symbols, and named entities."
)
DIRECT_SYSTEM = "বহুনির্বাচনী প্রশ্নের উত্তর দিন। শুধু A, B, C, অথবা D লিখুন; ব্যাখ্যা নয়।"
ENGLISH_SYSTEM = "Answer the multiple-choice question. Return only A, B, C, or D; do not explain."


@dataclass(frozen=True)
class MCQConfig:
    benchmark: str
    input_csv: Path
    output_csv: Path
    expected_rows: int
    translation_max_new_tokens: int = 128
    translation_batch_size: int = 8
    translation_checkpoint_rows: int = 512
    request_concurrency: int = 5
    max_cost_usd: float = 30.0


def format_mcq(question: object, options: object, language: str, *, include_instruction: bool = True) -> str:
    choices = json.loads(str(options)) if isinstance(options, str) else list(options)
    instruction = (
        "Return only one option label: A, B, C, or D."
        if language == "en"
        else "শুধু একটি অপশন লেবেল দিন: A, B, C, অথবা D।"
    )
    prompt = f"{question}\n\n" + "\n".join(
        f"{label}. {choice}" for label, choice in zip(LABELS, choices)
    )
    return prompt + (f"\n\n{instruction}" if include_instruction else "")


def normalize_prediction(raw: object) -> str:
    matches = LABEL_PATTERN.findall(str(raw or "").translate(BN_TO_ASCII_DIGITS).upper())
    return matches[-1].upper() if matches else ""


def _load_source(config: MCQConfig) -> pd.DataFrame:
    frame = pd.read_csv(config.input_csv, keep_default_na=False)
    required = {"sample_id", "question", "options", "gold_answer"}
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"{config.input_csv} is missing columns: {sorted(missing)}")
    if len(frame) != config.expected_rows:
        raise ValueError(f"{config.benchmark}: expected {config.expected_rows} rows, found {len(frame)}")
    if frame["sample_id"].duplicated().any():
        raise ValueError(f"{config.benchmark}: sample IDs are not unique")
    generated = {
        "mcq_content_bn", "mcq_prompt_bn", "translated_prompt_en", "translation_error",
        "translation_seconds", "direct_raw_response", "direct_prediction", "direct_error",
        "direct_generation_seconds", "sarvam_raw_response", "sarvam_prediction",
        "sarvam_error", "sarvam_generation_seconds", "direct_correct", "sarvam_correct",
        "comparison_outcome",
    }
    frame = frame.drop(columns=[column for column in frame if column in generated], errors="ignore").copy()
    frame["mcq_content_bn"] = [
        format_mcq(question, options, "bn", include_instruction=False)
        for question, options in zip(frame.question, frame.options)
    ]
    frame["mcq_prompt_bn"] = [
        format_mcq(question, options, "bn") for question, options in zip(frame.question, frame.options)
    ]
    return frame


def _resume(frame: pd.DataFrame, config: MCQConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not config.output_csv.exists():
        return frame, {}
    old = pd.read_csv(config.output_csv, keep_default_na=False)
    if old.get("sample_id", pd.Series(dtype=object)).tolist() != frame.sample_id.tolist():
        raise RuntimeError(f"Existing output has different inputs: {config.output_csv}")
    metadata_path = config.output_csv.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    if metadata.get("source_sha256") and metadata["source_sha256"] != _source_digest(frame):
        raise RuntimeError(f"Existing output digest does not match source: {config.output_csv}")
    for column in old.columns:
        if column not in frame.columns:
            frame[column] = old[column].tolist()
    return frame, metadata


def _source_digest(frame: pd.DataFrame) -> str:
    return digest_rows(zip(frame.sample_id, frame.question, frame.options, frame.gold_answer))


def _checkpoint(frame: pd.DataFrame, config: MCQConfig, metadata: dict[str, Any]) -> None:
    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.output_csv, index=False, encoding="utf-8")
    atomic_json(config.output_csv.with_suffix(".metadata.json"), metadata)


def _direct_requests(frame: pd.DataFrame) -> list[ClaudeRequest]:
    return [
        ClaudeRequest(f"direct_{index:06d}", DIRECT_SYSTEM, str(row.mcq_prompt_bn), 8)
        for index, row in frame.iterrows()
    ]


def _mt_requests(frame: pd.DataFrame, valid_rows: pd.Index) -> list[ClaudeRequest]:
    return [
        ClaudeRequest(f"sarvam_{index:06d}", ENGLISH_SYSTEM, str(frame.at[index, "translated_prompt_en"]), 8)
        for index in valid_rows
    ]


def _apply_api_results(
    frame: pd.DataFrame,
    requests: list[ClaudeRequest],
    results: dict[str, dict[str, Any]],
    prefix: str,
    indexes: list[int],
) -> None:
    columns = [f"{prefix}_raw_response", f"{prefix}_prediction", f"{prefix}_error", f"{prefix}_generation_seconds"]
    for column in columns:
        if column not in frame:
            frame[column] = ""
    for index, request in zip(indexes, requests):
        result = results.get(request.custom_id, {"response": "", "error": "not completed", "seconds": ""})
        raw = str(result.get("response", ""))
        frame.at[index, columns[0]] = raw
        frame.at[index, columns[1]] = normalize_prediction(raw)
        frame.at[index, columns[2]] = str(result.get("error", ""))
        frame.at[index, columns[3]] = result.get("seconds", "")


def _translate(frame: pd.DataFrame, config: MCQConfig, base_metadata: dict[str, Any]) -> None:
    for column in ("translated_prompt_en", "translation_error", "translation_seconds"):
        if column not in frame:
            frame[column] = ""
    complete = [
        valid_english(text) or bool(str(error).strip())
        for text, error in zip(frame.translated_prompt_en, frame.translation_error)
    ]
    pending_rows = [index for index, done in enumerate(complete) if not done]
    print(
        f"Stage 2/3: fresh Sarvam Bengali-to-English translation "
        f"({len(frame) - len(pending_rows)}/{len(frame)} rows checkpointed)",
        flush=True,
    )
    if not pending_rows:
        return
    translator = SarvamTranslator(config.translation_batch_size, config.translation_max_new_tokens)
    completed_since_checkpoint = 0
    try:
        for chunk_start in range(0, len(pending_rows), config.translation_checkpoint_rows):
            row_chunk = pending_rows[chunk_start:chunk_start + config.translation_checkpoint_rows]
            texts: list[str] = []
            owners: list[int] = []
            for index in row_chunk:
                row = frame.iloc[index]
                parts = [str(row.question), *[str(item) for item in json.loads(str(row.options))]]
                texts.extend(parts)
                owners.extend([index] * len(parts))
            translated = translator.translate(
                texts,
                system=TRANSLATION_SYSTEM,
                retry_system=TRANSLATION_RETRY_SYSTEM,
                prefix=config.benchmark.upper(),
            )
            by_row: dict[int, list[Translation]] = {index: [] for index in row_chunk}
            for owner, result in zip(owners, translated):
                by_row[owner].append(result)
            for index in row_chunk:
                results = by_row[index]
                errors = [item.error for item in results if item.error]
                if errors:
                    frame.at[index, "translated_prompt_en"] = ""
                    frame.at[index, "translation_error"] = "; ".join(errors)
                    frame.at[index, "translation_seconds"] = ""
                else:
                    question_en, *options_en = [item.text for item in results]
                    candidate = format_mcq(question_en, options_en, "en")
                    if valid_english(candidate):
                        frame.at[index, "translated_prompt_en"] = candidate
                        frame.at[index, "translation_error"] = ""
                        frame.at[index, "translation_seconds"] = sum(item.seconds or 0.0 for item in results)
                    else:
                        frame.at[index, "translated_prompt_en"] = ""
                        frame.at[index, "translation_error"] = (
                            "Translation validation failed after prompt assembly: Bengali script remains."
                        )
                        frame.at[index, "translation_seconds"] = ""
                completed_since_checkpoint += 1
            _checkpoint(
                frame,
                config,
                {
                    **base_metadata,
                    "status": "translation_in_progress",
                    "translated_rows": len(frame) - len(pending_rows) + completed_since_checkpoint,
                    "updated_at": utc_now(),
                },
            )
            print(
                f"Checkpointed Sarvam translation: "
                f"{len(frame) - len(pending_rows) + completed_since_checkpoint}/{len(frame)} rows",
                flush=True,
            )
    finally:
        translator.close()


def run(config: MCQConfig) -> Path:
    source = _load_source(config)
    source_sha = _source_digest(source)
    frame, previous_metadata = _resume(source, config)
    if previous_metadata.get("status") == "complete" and previous_metadata.get("model") == MODEL_ID:
        print(f"Complete output already exists: {config.output_csv}")
        return config.output_csv
    base_metadata = {
        "benchmark": config.benchmark,
        "model": MODEL_ID,
        "translation_model": TRANSLATION_MODEL_ID,
        "translation_validation_version": TRANSLATION_VALIDATION_VERSION,
        "api_mode": "realtime_messages",
        "comparison": "direct_bengali_vs_fresh_sarvam_english",
        "source_csv": str(config.input_csv),
        "source_sha256": source_sha,
        "rows": len(frame),
        "config": config_dict(config),
    }
    progress_path = config.output_csv.parent / "responses.jsonl"
    direct_requests = _direct_requests(frame)
    worst_case = direct_requests + [
        ClaudeRequest(f"estimate_{item.custom_id}", ENGLISH_SYSTEM, item.prompt, 8)
        for item in direct_requests
    ]
    estimate = conservative_cost(worst_case)
    print(
        f"benchmark={config.benchmark} rows={len(frame)} realtime_requests_at_most={len(worst_case)} "
        f"conservative_max_cost_usd={estimate:.2f}",
        flush=True,
    )
    if estimate > config.max_cost_usd:
        raise RuntimeError(
            f"Refusing paid run: ${estimate:.2f} estimate exceeds ${config.max_cost_usd:.2f} ceiling"
        )

    print(f"Stage 1/3: direct Bengali Claude generation ({len(frame)} rows)", flush=True)
    direct_results = run_realtime(
        direct_requests, progress_path, concurrency=config.request_concurrency
    )
    _apply_api_results(frame, direct_requests, direct_results, "direct", list(frame.index))
    _checkpoint(
        frame,
        config,
        {
            **base_metadata,
            "status": "direct_complete",
            "direct_api": request_metadata(direct_requests, direct_results),
            "updated_at": utc_now(),
        },
    )

    _translate(frame, config, base_metadata)
    valid = frame.translated_prompt_en.map(valid_english) & frame.translation_error.astype(str).str.strip().eq("")
    valid_rows = frame.index[valid]
    rejected = int((~valid).sum())
    _checkpoint(
        frame,
        config,
        {
            **base_metadata,
            "status": "translation_complete",
            "translation_valid_rows": int(valid.sum()),
            "translation_rejected_rows": rejected,
            "updated_at": utc_now(),
        },
    )
    print(
        f"Translation gate accepted {int(valid.sum())}/{len(frame)} rows; rejected={rejected}", flush=True
    )

    mt_requests = _mt_requests(frame, valid_rows)
    print(f"Stage 3/3: Claude generation from fresh Sarvam English ({len(mt_requests)} rows)", flush=True)
    mt_results = run_realtime(mt_requests, progress_path, concurrency=config.request_concurrency)
    _apply_api_results(frame, mt_requests, mt_results, "sarvam", list(valid_rows))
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
    failed = request_metadata(direct_requests, direct_results)["failed_requests"] + request_metadata(mt_requests, mt_results)["failed_requests"]
    metadata = {
        **base_metadata,
        "status": "complete" if failed == 0 else "partial",
        "translation_valid_rows": int(valid.sum()),
        "translation_rejected_rows": rejected,
        "direct_accuracy_all_rows": float(frame.direct_correct.mean()),
        "direct_accuracy_paired_rows": float(frame.loc[valid, "direct_correct"].mean()),
        "sarvam_accuracy_paired_rows": float(frame.loc[valid, "sarvam_correct"].mean()),
        "comparison_outcomes_paired_rows": frame.loc[valid, "comparison_outcome"].value_counts().to_dict(),
        "direct_api": request_metadata(direct_requests, direct_results),
        "sarvam_api": request_metadata(mt_requests, mt_results),
        "actual_cost_usd": round(
            request_metadata(direct_requests, direct_results)["estimated_cost_usd"]
            + request_metadata(mt_requests, mt_results)["estimated_cost_usd"],
            6,
        ),
        "updated_at": utc_now(),
    }
    _checkpoint(frame, config, metadata)
    if failed:
        raise RuntimeError(f"Run is partial: {failed} Claude requests failed; rerun to retry them")
    print(f"Saved complete results: {config.output_csv}", flush=True)
    return config.output_csv


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--max-cost-usd", type=float, default=30.0)
    return parser.parse_args()
