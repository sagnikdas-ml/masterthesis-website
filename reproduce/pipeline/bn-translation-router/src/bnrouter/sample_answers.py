from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from .config import MODELS

DIRECT_SYSTEM = "বহুনির্বাচনী প্রশ্নের উত্তর দিন। শুধু A, B, C, অথবা D লিখুন; ব্যাখ্যা নয়।"
MT_SYSTEM = "Answer the multiple-choice question. Return only A, B, C, or D; do not explain."
LETTER = re.compile(r"\b([A-D])\b")
MODEL_ID = "google/gemma-4-12B-it"


def parse_letter(raw: str) -> str:
    match = LETTER.search(raw.upper())
    return match.group(1) if match else ""


def done_keys(output: Path) -> set[tuple[str, str, int]]:
    if not output.exists():
        return set()
    with output.open(encoding="utf-8") as stream:
        return {(r["item_key"], r["condition"], r["sample"]) for r in map(json.loads, filter(str.strip, stream))}


def run(input_csv: Path, output: Path, *, samples: int, temperature: float, batch_size: int,
        max_new_tokens: int, device_map: str = "balanced") -> None:
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    frame = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    finished = done_keys(output)
    jobs = [(row.item_key, cond, s) for row in frame.itertuples() for cond in ("direct", "mt") for s in range(samples)]
    pending = [j for j in jobs if j not in finished]
    print(f"items={len(frame)} jobs={len(jobs)} done={len(finished)} pending={len(pending)}", flush=True)
    if not pending:
        return

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    kwargs = {"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        kwargs["device_map"] = device_map
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs).eval()
    device = next(model.parameters()).device
    by_key = {r.item_key: r for r in frame.itertuples()}

    def render(system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as stream:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start:start + batch_size]
            prompts = []
            for key, cond, _ in chunk:
                row = by_key[key]
                prompts.append(render(DIRECT_SYSTEM, row.direct_prompt) if cond == "direct"
                               else render(MT_SYSTEM, row.mt_prompt))
            batch = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
            started = time.perf_counter()
            with torch.inference_mode():
                ids = model.generate(**batch, do_sample=True, temperature=temperature, top_p=0.95,
                                     max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            elapsed = time.perf_counter() - started
            replies = tokenizer.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            for (key, cond, sample), raw in zip(chunk, replies):
                pred = parse_letter(raw)
                gold = by_key[key].gold.strip().upper()
                stream.write(json.dumps({"item_key": key, "condition": cond, "sample": sample, "raw": raw,
                                         "pred": pred, "correct": pred == gold, "seconds": elapsed / len(chunk)},
                                        ensure_ascii=False) + "\n")
            stream.flush()
            print(f"  {start + len(chunk)}/{len(pending)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()
    run(args.input, args.output, samples=args.samples, temperature=args.temperature,
        batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
    main()
