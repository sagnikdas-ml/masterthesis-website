from __future__ import annotations

import gc
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SOURCE_CSV = REPO_ROOT / "benchmarks" / "banglamath" / "benchmark-bmath.csv"
OUTPUT_CSV = HERE / "data" / "banglamath_sarvam_validated_sample_50.csv"
METADATA_JSON = OUTPUT_CSV.with_suffix(".metadata.json")
TRANSLATION_MODEL_ID = "sagnikdas-ml/sarvam-translate"
SAMPLE_SIZE = 50
SAMPLE_SEED = 20260812
TRANSLATION_BATCH_SIZE = 8
TRANSLATION_MAX_NEW_TOKENS = 512
VALIDATION_VERSION = 1
BENGALI_SCRIPT = re.compile(r"[\u0980-\u09FF]")
THINKING = re.compile(r"<think>.*?</think>|<\|channel\|>thought.*?<\|channel\|>", re.I | re.S)


def valid_english(text: str) -> bool:
    return bool(text.strip()) and not BENGALI_SCRIPT.search(text)


def chat_prompt(tokenizer: Any, text: str, *, retry: bool = False) -> str:
    system = (
        "Translate this Bengali mathematics question into English. Return only the English translation. "
        "Preserve numbers, equations, symbols, units, and named entities. Do not leave Bengali characters."
        if not retry else
        "Translate every Bengali word in this mathematics question into English. Return only English text, "
        "with no Bengali characters. Preserve numbers, equations, symbols, units, and named entities."
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System: {system}\n\nUser: {text}\n\nAssistant:"


def generate(model: Any, tokenizer: Any, device: str, prompts: list[str]) -> list[str]:
    inputs = tokenizer(prompts, padding=True, return_tensors="pt", truncation=True, max_length=4096).to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=TRANSLATION_MAX_NEW_TOKENS,
                                use_cache=True, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)


def main() -> None:
    if OUTPUT_CSV.exists():
        raise FileExistsError(f"Refusing to replace fixed sample: {OUTPUT_CSV}")
    source = pd.read_csv(SOURCE_CSV, keep_default_na=False)
    required = {"Question", "Answer", "Explanation", "Steps", "Digit", "Grade"}
    missing = required.difference(source.columns)
    if missing:
        raise KeyError(f"Unexpected BanglaMATH schema; missing {sorted(missing)}")
    source = source.copy()
    source["sample_id"] = [f"banglamath-{index:05d}" for index in range(1, len(source) + 1)]
    if source["Question"].astype(str).str.strip().eq("").any():
        raise ValueError("Source contains an empty Question.")

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL_ID, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": dtype}
    if torch.cuda.is_available(): kwargs.update(device_map="balanced", low_cpu_mem_usage=True)
    model = AutoModelForCausalLM.from_pretrained(TRANSLATION_MODEL_ID, **kwargs).eval()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if not torch.cuda.is_available(): model.to(device)

    translations, errors = [], []
    questions = source["Question"].astype(str).tolist()
    for start in range(0, len(questions), TRANSLATION_BATCH_SIZE):
        batch = questions[start:start + TRANSLATION_BATCH_SIZE]
        print(f"[Sarvam] questions {start + 1}-{start + len(batch)}/{len(questions)}", flush=True)
        try:
            replies = generate(model, tokenizer, device, [chat_prompt(tokenizer, item) for item in batch])
        except Exception as exc:
            replies = [""] * len(batch)
            batch_errors = [f"generation {type(exc).__name__}: {exc}"] * len(batch)
        else:
            batch_errors = [""] * len(batch)
        for question, reply, error in zip(batch, replies, batch_errors):
            cleaned = THINKING.sub("", reply).strip()
            if not error and not valid_english(cleaned):
                try:
                    cleaned = THINKING.sub("", generate(model, tokenizer, device, [chat_prompt(tokenizer, question, retry=True)])[0]).strip()
                except Exception as exc:
                    error = f"retry {type(exc).__name__}: {exc}"
                if not error and not valid_english(cleaned):
                    error = "Translation validation failed: output is empty or contains Bengali script."
            translations.append(cleaned if not error else "")
            errors.append(error)
    del model
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    source["translated_prompt_en"] = translations
    source["translation_error"] = errors
    eligible = source.loc[source.translation_error.eq("") & source.translated_prompt_en.map(valid_english)].copy()
    if len(eligible) < SAMPLE_SIZE:
        raise RuntimeError(f"Only {len(eligible)} validated translations; need {SAMPLE_SIZE}. No sample was written.")
    sampled = eligible.sample(n=SAMPLE_SIZE, random_state=SAMPLE_SEED).sort_values("sample_id", kind="stable").reset_index(drop=True)
    if len(sampled) != SAMPLE_SIZE or not sampled.translated_prompt_en.map(valid_english).all():
        raise RuntimeError("Final sample validation failed.")
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    METADATA_JSON.write_text(json.dumps({"source_csv": str(SOURCE_CSV), "translation_model_id": TRANSLATION_MODEL_ID,
        "translation_validation_version": VALIDATION_VERSION, "source_rows": len(source), "valid_translation_rows": len(eligible),
        "sample_size": SAMPLE_SIZE, "seed": SAMPLE_SEED, "created_at_utc": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(sampled)} validated BanglaMATH questions to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
