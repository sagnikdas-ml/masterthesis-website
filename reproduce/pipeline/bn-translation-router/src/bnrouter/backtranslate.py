from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .config import BACK_INSTRUCTION, SARVAM_MODEL_ID, SARVAM_REVISION

MAX_INPUT_TOKENS = 4096


def done_keys(output: Path) -> set[str]:
    if not output.exists():
        return set()
    with output.open(encoding="utf-8") as stream:
        return {json.loads(line)["item_key"] for line in stream if line.strip()}


class RoundTripTranslator:
    def __init__(self, device: str = "cuda", max_new_tokens: int = 512) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            SARVAM_MODEL_ID, revision=SARVAM_REVISION, trust_remote_code=True, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        if device == "cuda":
            dtype, kwargs = torch.bfloat16, {"device_map": "balanced", "low_cpu_mem_usage": True}
        else:
            dtype, kwargs = torch.float32, {}
        self.model = AutoModelForCausalLM.from_pretrained(
            SARVAM_MODEL_ID, revision=SARVAM_REVISION, trust_remote_code=True, torch_dtype=dtype, **kwargs
        ).eval()
        if device != "cuda":
            self.model.to(device)
        self.input_device = next(self.model.parameters()).device

    def prompt(self, english: str) -> str:
        messages = [{"role": "user", "content": f"{BACK_INSTRUCTION}\n\n{english}"}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def translate_batch(self, texts: list[str]) -> list[dict]:
        import torch

        prompts = [self.prompt(t) for t in texts]
        lengths = [len(ids) for ids in self.tokenizer(prompts, truncation=False)["input_ids"]]
        results: list[dict | None] = [None] * len(texts)
        eligible = []
        for index, size in enumerate(lengths):
            if size > MAX_INPUT_TOKENS:
                results[index] = {"bt_text": "", "error": f"input exceeds {MAX_INPUT_TOKENS} tokens ({size})",
                                  "truncated": False, "seconds": 0.0}
            else:
                eligible.append(index)
        if eligible:
            batch = self.tokenizer([prompts[i] for i in eligible], padding=True, return_tensors="pt").to(self.input_device)
            started = time.perf_counter()
            with torch.inference_mode():
                output = self.model.generate(
                    **batch, do_sample=False, max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            elapsed = time.perf_counter() - started
            width = batch["input_ids"].shape[1]
            generated = output[:, width:]
            replies = self.tokenizer.batch_decode(generated, skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)
            for offset, index in enumerate(eligible):
                hit_cap = int((generated[offset] != self.tokenizer.pad_token_id).sum()) >= self.max_new_tokens
                results[index] = {"bt_text": replies[offset].strip(), "error": "", "truncated": hit_cap,
                                  "seconds": elapsed / len(eligible)}
        return results


def run(input_csv: Path, output: Path, *, device: str, batch_size: int, max_new_tokens: int,
        limit: int | None = None) -> dict:
    frame = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    if limit is not None:
        frame = frame.head(limit)
    finished = done_keys(output)
    pending = frame[~frame["item_key"].isin(finished)]
    print(f"items={len(frame)} done={len(finished)} pending={len(pending)} device={device}", flush=True)
    if pending.empty:
        return {"pending": 0}
    translator = RoundTripTranslator(device=device, max_new_tokens=max_new_tokens)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as stream:
        for start in range(0, len(pending), batch_size):
            chunk = pending.iloc[start:start + batch_size]
            results = translator.translate_batch(chunk["en_text"].tolist())
            for key, result in zip(chunk["item_key"], results):
                stream.write(json.dumps({"item_key": key, **result}, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"  {start + len(chunk)}/{len(pending)} written", flush=True)
    return {"pending": len(pending)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run(args.input, args.output, device=args.device, batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens, limit=args.limit)


if __name__ == "__main__":
    main()
