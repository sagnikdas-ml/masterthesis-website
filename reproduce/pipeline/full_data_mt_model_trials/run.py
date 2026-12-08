from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from benchmarks import (BENCHMARKS, ROOT, direct_prompt, load, max_tokens, mt_prompt,
                        score, segments, system_prompt)


HERE = Path(__file__).resolve().parent
MODELS = {
    "claude": "claude-haiku-4-5-20251001",
    "gemma": "google/gemma-4-12B-it",
    "qwen": "Qwen/Qwen3-8B",
    "tiny-aya-fire": "CohereLabs/tiny-aya-fire",
}
TRANSLATOR_ID = "sagnikdas-ml/sarvam-translate"
TRANSLATION_SYSTEM = (
    "Translate this Bengali text into English. Return only English text. "
    "Preserve numerals, equations, symbols, and named entities."
)
PROTOCOL_VERSION = 1


def _append(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _read(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    item = json.loads(line)
                    result[str(item["sample_id"])] = item
                except (KeyError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Invalid checkpoint {path}:{line_number}") from exc
    return result


def _manifest(frame: pd.DataFrame, source: Path, model: str, benchmark: str, run_dir: Path):
    digest = hashlib.sha256()
    sources = sorted(source.glob("Task*.csv")) if source.is_dir() else [source]
    if benchmark == "bnmmlu":
        sources.append(ROOT / "benchmarks/BnMMLU/data/hard/bnmmlu-hard.parquet")
    for path in sources:
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    value = {"protocol_version": PROTOCOL_VERSION, "model": model,
             "model_id": MODELS[model], "benchmark": benchmark,
             "translation_model_id": TRANSLATOR_ID,
             "source": str(source), "rows": len(frame), "source_sha256": digest.hexdigest(),
             "cleanup": "remove <...> artifacts from source text only; never validate translation language"}
    path = run_dir / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
        raise RuntimeError(f"Run manifest changed; use a new output directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return value


def _local_model(model_key: str, benchmark: str):
    directory = ROOT / "model-trials/bnmmlu-mt-combined"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    import run_bnmmlu_experiment as legacy
    config = legacy.ExperimentConfig(model_key, MODELS[model_key], Path("unused"), Path("unused"))
    model, tokenizer, device = legacy._load_model(MODELS[model_key], config)
    return legacy, model, tokenizer, device


def _local_answers(frame: pd.DataFrame, model_key: str, benchmark: str,
                   prompts: dict[str, str], path: Path, stage: str, batch_size: int):
    done = _read(path)
    pending = [(sample_id, prompt) for sample_id, prompt in prompts.items() if sample_id not in done]
    print(f"[{stage}] resumed={len(done)} pending={len(pending)}", flush=True)
    if not pending:
        return done
    legacy, model, tokenizer, device = _local_model(model_key, benchmark)
    system = system_prompt(benchmark, "bn" if stage == "direct" else "en")
    try:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start:start + batch_size]
            rendered = [legacy._chat_prompt(tokenizer, system, prompt, enable_thinking=False)
                        for _, prompt in chunk]
            try:
                replies, elapsed = legacy._generate(model, tokenizer, device, rendered,
                                                     max_tokens(benchmark))
                records = [{"sample_id": sample_id, "raw": reply.strip(), "error": "",
                            "seconds": elapsed / len(chunk)}
                           for (sample_id, _), reply in zip(chunk, replies)]
            except Exception as exc:
                records = []
                for (sample_id, _), prompt in zip(chunk, rendered):
                    try:
                        replies, elapsed = legacy._generate(model, tokenizer, device,
                                                             [prompt], max_tokens(benchmark))
                        records.append({"sample_id": sample_id, "raw": replies[0].strip(),
                                        "error": "", "seconds": elapsed})
                    except Exception as single_exc:
                        records.append({"sample_id": sample_id, "raw": "",
                                        "error": f"{type(single_exc).__name__}: {single_exc}",
                                        "seconds": None})
            _append(path, records)
            done.update((row["sample_id"], row) for row in records)
            if start == 0 or (start // batch_size) % 100 == 0:
                print(f"[{stage}] {len(done)}/{len(prompts)}", flush=True)
    finally:
        legacy._release(model)
    return done


def _claude_answers(prompts: dict[str, str], benchmark: str, path: Path,
                    stage: str, concurrency: int, max_cost: float):
    directory = ROOT / "model-trials/online-models/claude"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    from common import ClaudeRequest, conservative_cost, run_realtime
    requests = [ClaudeRequest(f"{stage}_{index:06d}",
                              system_prompt(benchmark, "bn" if stage == "direct" else "en"),
                              prompt, max_tokens(benchmark))
                for index, prompt in enumerate(prompts.values())]
    estimate = conservative_cost(requests)
    if estimate > max_cost:
        raise RuntimeError(f"Claude {stage} cost ceiling ${max_cost:.2f} is below "
                           f"conservative estimate ${estimate:.2f}")
    results = run_realtime(requests, path, concurrency=concurrency)
    records = {sample_id: {"sample_id": sample_id,
                           "raw": str(results.get(request.custom_id, {}).get("response", "")),
                           "error": str(results.get(request.custom_id, {}).get("error", "missing")),
                           "seconds": results.get(request.custom_id, {}).get("seconds")}
               for sample_id, request in zip(prompts, requests)}
    failures = [record["error"] for record in records.values() if record["error"]]
    if failures:
        raise RuntimeError(
            f"Claude {stage} stage has {len(failures)}/{len(records)} failed requests; "
            f"rerun after correcting the API failure. First error: {failures[0]}"
        )
    return records


def _check_claude_budget(prompts: dict[str, str], benchmark: str, ceiling: float) -> None:
    directory = ROOT / "model-trials/online-models/claude"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    from common import ClaudeRequest, conservative_cost
    requests = [ClaudeRequest(f"estimate_{index}", system_prompt(benchmark, "bn"),
                              prompt, max_tokens(benchmark))
                for index, prompt in enumerate(prompts.values())]
    estimate = 3 * conservative_cost(requests)
    print(f"Claude full-pair conservative cost ceiling estimate: ${estimate:.2f}", flush=True)
    if estimate > ceiling:
        raise RuntimeError(f"Claude full-pair estimate ${estimate:.2f} exceeds "
                           f"--max-cost-usd ${ceiling:.2f}")


def _translate(frame: pd.DataFrame, benchmark: str, path: Path, batch_size: int,
               row_chunk: int = 128):
    done = _read(path)
    pending = [row for _, row in frame.iterrows() if str(row.sample_id) not in done]
    print(f"[translation] resumed={len(done)} pending={len(pending)}", flush=True)
    if not pending:
        return done
    directory = ROOT / "model-trials/online-models/claude"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    from sarvam import BN_TO_ASCII_DIGITS, SarvamTranslator, protect
    translator = SarvamTranslator(batch_size=batch_size,
                                  max_new_tokens=512 if benchmark == "belebele" else 128)
    try:
        for start in range(0, len(pending), row_chunk):
            rows = pending[start:start + row_chunk]
            pieces = [segments(row, benchmark) for row in rows]
            flat = [piece for row_pieces in pieces for piece in row_pieces]
            protected, mappings = [], []
            for text in flat:
                candidate, mapping = protect(text, "FULLMT")
                protected.append(candidate)
                mappings.append(mapping)
            replies: list[dict[str, Any]] = []
            for batch_start in range(0, len(protected), batch_size):
                batch = protected[batch_start:batch_start + batch_size]
                prompts = [translator._prompt(TRANSLATION_SYSTEM, text) for text in batch]
                try:
                    output, elapsed = translator._generate(prompts)
                    for offset, raw in enumerate(output):
                        index = batch_start + offset
                        for token, original in mappings[index].items():
                            raw = raw.replace(token, original.translate(BN_TO_ASCII_DIGITS))
                        replies.append({"text": raw.strip(), "error": "",
                                        "seconds": elapsed / len(output)})
                except Exception:
                    for offset, prompt in enumerate(prompts):
                        index = batch_start + offset
                        try:
                            output, elapsed = translator._generate([prompt])
                            raw = output[0]
                            for token, original in mappings[index].items():
                                raw = raw.replace(token, original.translate(BN_TO_ASCII_DIGITS))
                            replies.append({"text": raw.strip(), "error": "", "seconds": elapsed})
                        except Exception as exc:
                            replies.append({"text": "", "error": f"{type(exc).__name__}: {exc}",
                                            "seconds": None})
            records = []
            cursor = 0
            for row, row_pieces in zip(rows, pieces):
                part_results = replies[cursor:cursor + len(row_pieces)]
                cursor += len(row_pieces)
                translated = [item["text"] for item in part_results]
                errors = [item["error"] for item in part_results if item["error"]]
                records.append({"sample_id": str(row.sample_id), "segments": translated,
                                "translation_error": "; ".join(errors),
                                "seconds": sum(item["seconds"] or 0 for item in part_results)})
            _append(path, records)
            done.update((row["sample_id"], row) for row in records)
            print(f"[translation] {len(done)}/{len(frame)} rows", flush=True)
    finally:
        translator.close()
    return done


def _checkpoint(frame: pd.DataFrame, run_dir: Path, metadata: dict[str, Any]) -> None:
    output = run_dir / "results.csv"
    temp = output.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8")
    temp.replace(output)
    path = run_dir / "metadata.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(model_key: str, benchmark: str, *, batch_size: int = 4,
        translation_batch_size: int = 8, concurrency: int = 5,
        max_cost_usd: float | None = None, dry_run: bool = False) -> Path:
    frame, source = load(benchmark)
    run_dir = HERE / "runs" / model_key / benchmark
    print(f"model={model_key} benchmark={benchmark} source_rows={len(frame)} source={source}", flush=True)
    if dry_run:
        return run_dir
    if model_key == "claude" and max_cost_usd is None:
        raise ValueError("Claude jobs require an explicit --max-cost-usd ceiling")
    manifest = _manifest(frame, source, model_key, benchmark, run_dir)
    ids = frame.sample_id.astype(str).tolist()
    direct_prompts = dict(zip(ids, [direct_prompt(row, benchmark) for _, row in frame.iterrows()]))
    if model_key == "claude":
        _check_claude_budget(direct_prompts, benchmark, max_cost_usd)
        direct = _claude_answers(direct_prompts, benchmark, run_dir / "direct_api.jsonl",
                                 "direct", concurrency, max_cost_usd)
    else:
        direct = _local_answers(frame, model_key, benchmark, direct_prompts,
                                run_dir / "direct.jsonl", "direct", batch_size)
    translated = _translate(frame, benchmark, run_dir / "translation.jsonl",
                            translation_batch_size)
    mt_prompts = {}
    for _, row in frame.iterrows():
        item = translated[str(row.sample_id)]
        translated_text = mt_prompt(row, benchmark, item["segments"])
        if translated_text.strip():
            mt_prompts[str(row.sample_id)] = translated_text
    if model_key == "claude":
        mt = _claude_answers(mt_prompts, benchmark, run_dir / "mt_api.jsonl",
                             "mt", concurrency, max_cost_usd)
    else:
        mt = _local_answers(frame, model_key, benchmark, mt_prompts,
                            run_dir / "mt.jsonl", "mt", batch_size)
    frame["direct_prompt_bn"] = [direct_prompts[id_] for id_ in ids]
    frame["translated_prompt_en"] = [mt_prompt(row, benchmark, translated[str(row.sample_id)]["segments"])
                                      for _, row in frame.iterrows()]
    frame["translated_segments_json"] = [json.dumps(translated[id_]["segments"], ensure_ascii=False) for id_ in ids]
    frame["translation_error"] = [translated[id_]["translation_error"] for id_ in ids]
    frame["translation_seconds"] = [translated[id_]["seconds"] for id_ in ids]
    for prefix, records in (("direct", direct), ("sarvam", mt)):
        frame[f"{prefix}_raw_response"] = [records.get(id_, {}).get("raw", "") for id_ in ids]
        frame[f"{prefix}_error"] = [records.get(id_, {}).get("error", "empty translation" if prefix == "sarvam" else "missing") for id_ in ids]
        frame[f"{prefix}_generation_seconds"] = [records.get(id_, {}).get("seconds") for id_ in ids]
        scored = [score(row, benchmark, raw) for (_, row), raw in zip(frame.iterrows(), frame[f"{prefix}_raw_response"])]
        frame[f"{prefix}_prediction"] = [item[0] for item in scored]
        frame[f"{prefix}_correct"] = [item[1] for item in scored]
    if benchmark == "bennumeval":
        directory = ROOT / "model-trials/bennumeval-mt-combined"
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        import run_bennumeval_experiment as bennum
        frame["evaluation_valid"] = [kind != "numeric" or bennum.canonical_number(gold) is not None
                                      for kind, gold in zip(frame.answer_kind, frame.gold_answer)]
    frame["comparison_outcome"] = [
        "both_correct" if direct_ok and mt_ok else
        "direct_only" if direct_ok else "mt_only" if mt_ok else "neither_correct"
        for direct_ok, mt_ok in zip(frame.direct_correct, frame.sarvam_correct)
    ]
    metadata = {**manifest, "status": "complete",
                "direct_errors": int(frame.direct_error.astype(str).ne("").sum()),
                "translation_errors": int(frame.translation_error.astype(str).ne("").sum()),
                "mt_errors": int(frame.sarvam_error.astype(str).ne("").sum()),
                "translation_contains_bengali_rows": int(frame.translated_prompt_en.astype(str).str.contains(
                    r"[\u0980-\u09ff]", regex=True).sum()),
                "translation_blank_rows": int(frame.translated_prompt_en.astype(str).str.strip().eq("").sum())}
    _checkpoint(frame, run_dir, metadata)
    print(f"Saved {len(frame)} rows: {run_dir / 'results.csv'}", flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--translation-batch-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.translation_batch_size, args.concurrency) < 1:
        parser.error("Batch sizes and concurrency must be positive")
    if args.max_cost_usd is not None and args.max_cost_usd <= 0:
        parser.error("Cost ceiling must be positive")
    run(args.model, args.benchmark, batch_size=args.batch_size,
        translation_batch_size=args.translation_batch_size,
        concurrency=args.concurrency, max_cost_usd=args.max_cost_usd,
        dry_run=args.dry_run)


if __name__ == "__main__":
    main()
