#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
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
INPUT_CSV = REPO_ROOT / "model-trials/BanglaMATH-mt-combined/data/banglamath_sarvam_validated_sample_50.csv"
OUTPUT_CSV = HERE / "runs/claude_haiku_4_5_banglamath_results.csv"
PROGRESS = HERE / "runs/responses.jsonl"
SYSTEM = (
    "You are a helpful mathematics assistant. Solve the problem accurately. "
    "Reply concisely in Bengali only, even when the question is written in English."
)
TRANSLATION_SYSTEM = (
    "Translate this Bengali mathematics question into English. Return only the English translation. "
    "Preserve numbers, equations, symbols, units, and named entities. Do not leave Bengali characters."
)
TRANSLATION_RETRY_SYSTEM = (
    "Translate every Bengali word in this mathematics question into English. Return only English text, "
    "with no Bengali characters. Preserve numbers, equations, symbols, units, and named entities."
)


def source_frame() -> pd.DataFrame:
    frame = pd.read_csv(INPUT_CSV, keep_default_na=False)
    required = {"sample_id", "Question", "Answer", "Explanation", "Steps", "Digit", "Grade"}
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"BanglaMATH input is missing: {sorted(missing)}")
    if len(frame) != 50 or frame.sample_id.duplicated().any():
        raise ValueError("BanglaMATH must contain the fixed 50 rows with unique sample IDs")
    generated = {
        "translated_prompt_en", "translation_error", "translation_seconds",
        "direct_mode_result", "direct_mode_error", "direct_mode_generation_seconds",
        "mt_mode_result", "mt_mode_error", "mt_mode_generation_seconds",
    }
    return frame.drop(columns=[column for column in frame if column in generated], errors="ignore").copy()


def source_digest(frame: pd.DataFrame) -> str:
    return digest_rows(zip(frame.sample_id, frame.Question))


def checkpoint(frame: pd.DataFrame, metadata: dict[str, Any]) -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    atomic_json(OUTPUT_CSV.with_suffix(".metadata.json"), metadata)


def resume(frame: pd.DataFrame, digest: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not OUTPUT_CSV.exists():
        return frame, {}
    old = pd.read_csv(OUTPUT_CSV, keep_default_na=False)
    if old.get("sample_id", pd.Series(dtype=object)).tolist() != frame.sample_id.tolist():
        raise RuntimeError("Existing BanglaMATH output belongs to different rows")
    metadata_path = OUTPUT_CSV.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    if metadata.get("source_sha256") and metadata["source_sha256"] != digest:
        raise RuntimeError("Existing BanglaMATH output has a different source digest")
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
    columns = (f"{prefix}_result", f"{prefix}_error", f"{prefix}_generation_seconds")
    for column in columns:
        if column not in frame:
            frame[column] = ""
    for index, request in zip(indexes, requests):
        item = results.get(request.custom_id, {"response": "", "error": "not completed", "seconds": ""})
        frame.at[index, columns[0]] = str(item.get("response", ""))
        frame.at[index, columns[1]] = str(item.get("error", ""))
        frame.at[index, columns[2]] = item.get("seconds", "")


def run(concurrency: int, max_cost_usd: float) -> Path:
    fresh = source_frame()
    digest = source_digest(fresh)
    frame, old_metadata = resume(fresh, digest)
    if old_metadata.get("status") == "complete" and old_metadata.get("model") == MODEL_ID:
        print(f"Complete output already exists: {OUTPUT_CSV}")
        return OUTPUT_CSV
    base = {
        "benchmark": "banglamath",
        "model": MODEL_ID,
        "translation_model": TRANSLATION_MODEL_ID,
        "translation_validation_version": 1,
        "api_mode": "realtime_messages",
        "comparison": "direct_bengali_vs_fresh_sarvam_english",
        "source_csv": str(INPUT_CSV),
        "source_sha256": digest,
        "rows": len(frame),
        "request_concurrency": concurrency,
    }
    direct_requests = [
        ClaudeRequest(f"direct_{index:06d}", SYSTEM, str(row.Question), 512)
        for index, row in frame.iterrows()
    ]
    estimate = conservative_cost(direct_requests + [
        ClaudeRequest(f"estimate_{item.custom_id}", SYSTEM, item.prompt, 512) for item in direct_requests
    ])
    print(
        f"benchmark=banglamath rows=50 realtime_requests_at_most=100 "
        f"conservative_max_cost_usd={estimate:.2f}",
        flush=True,
    )
    if estimate > max_cost_usd:
        raise RuntimeError(
            f"Refusing paid run: ${estimate:.2f} estimate exceeds ${max_cost_usd:.2f} ceiling"
        )

    print("Stage 1/3: direct Bengali Claude generation (50 rows)", flush=True)
    direct_results = run_realtime(direct_requests, PROGRESS, concurrency=concurrency)
    apply_results(frame, direct_requests, direct_results, "direct_mode", list(frame.index))
    checkpoint(frame, {
        **base,
        "status": "direct_complete",
        "direct_api": request_metadata(direct_requests, direct_results),
        "updated_at": utc_now(),
    })

    if "translated_prompt_en" not in frame:
        frame["translated_prompt_en"] = ""
        frame["translation_error"] = ""
        frame["translation_seconds"] = ""
    complete = [
        valid_english(text) or bool(str(error).strip())
        for text, error in zip(frame.translated_prompt_en, frame.translation_error)
    ]
    pending = [index for index, done in enumerate(complete) if not done]
    print(
        f"Stage 2/3: fresh Sarvam Bengali-to-English translation ({len(pending)} pending)", flush=True
    )
    if pending:
        translator = SarvamTranslator(batch_size=8, max_new_tokens=512)
        try:
            translations = translator.translate(
                [str(frame.at[index, "Question"]) for index in pending],
                system=TRANSLATION_SYSTEM,
                retry_system=TRANSLATION_RETRY_SYSTEM,
                prefix="BANGLAMATH",
                protect_literals=False,
                progress_label="Sarvam BanglaMATH translation",
            )
        finally:
            translator.close()
        for index, item in zip(pending, translations):
            frame.at[index, "translated_prompt_en"] = item.text
            frame.at[index, "translation_error"] = item.error
            frame.at[index, "translation_seconds"] = item.seconds if item.seconds is not None else ""
        checkpoint(frame, {**base, "status": "translation_complete", "updated_at": utc_now()})

    valid = frame.translated_prompt_en.map(valid_english) & frame.translation_error.astype(str).str.strip().eq("")
    valid_rows = frame.index[valid]
    mt_requests = [
        ClaudeRequest(f"sarvam_{index:06d}", SYSTEM, str(frame.at[index, "translated_prompt_en"]), 512)
        for index in valid_rows
    ]
    print(
        f"Stage 3/3: Claude generation from fresh Sarvam English ({len(mt_requests)} rows)", flush=True
    )
    mt_results = run_realtime(mt_requests, PROGRESS, concurrency=concurrency)
    apply_results(frame, mt_requests, mt_results, "mt_mode", list(valid_rows))
    for column in ("mt_mode_result", "mt_mode_error", "mt_mode_generation_seconds"):
        if column not in frame:
            frame[column] = ""
    frame.loc[~valid, "mt_mode_error"] = frame.loc[~valid, "translation_error"]
    direct_api = request_metadata(direct_requests, direct_results)
    mt_api = request_metadata(mt_requests, mt_results)
    failed = direct_api["failed_requests"] + mt_api["failed_requests"]
    metadata = {
        **base,
        "status": "complete" if failed == 0 else "partial",
        "translation_valid_rows": int(valid.sum()),
        "translation_rejected_rows": int((~valid).sum()),
        "direct_api": direct_api,
        "sarvam_api": mt_api,
        "actual_cost_usd": round(direct_api["estimated_cost_usd"] + mt_api["estimated_cost_usd"], 6),
        "updated_at": utc_now(),
    }
    checkpoint(frame, metadata)
    if failed:
        raise RuntimeError(f"Run is partial: {failed} Claude requests failed; rerun to retry them")
    print(f"Saved complete reviewer-ready results: {OUTPUT_CSV}", flush=True)
    return OUTPUT_CSV


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--max-cost-usd", type=float, default=2.0)
    arguments = parser.parse_args()
    run(arguments.concurrency, arguments.max_cost_usd)
