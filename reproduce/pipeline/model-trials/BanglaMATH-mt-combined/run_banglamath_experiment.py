from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText, AutoProcessor
except ImportError:
    AutoModelForImageTextToText = None
    AutoProcessor = None


@dataclass(frozen=True)
class ExperimentConfig:
    model_key: str
    model_id: str
    input_csv: Path
    output_csv: Path
    batch_size: int = 4
    max_new_tokens: int = 512
    resume: bool = True
    device_map: str = "balanced"
    trust_remote_code: bool = True


def _dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)


def _load(config: ExperimentConfig) -> tuple[Any, Any, str]:
    model_config = AutoConfig.from_pretrained(config.model_id, trust_remote_code=config.trust_remote_code)
    gemma4 = str(getattr(model_config, "model_type", "")).startswith("gemma4")
    if gemma4:
        if AutoModelForImageTextToText is None or AutoProcessor is None: raise RuntimeError("Gemma 4 needs a recent Transformers release.")
        processor = AutoProcessor.from_pretrained(config.model_id, trust_remote_code=config.trust_remote_code)
        tokenizer = processor.tokenizer
        cls = AutoModelForImageTextToText
    else:
        tokenizer = AutoTokenizer.from_pretrained(config.model_id, trust_remote_code=config.trust_remote_code, padding_side="left")
        cls = AutoModelForCausalLM
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    kwargs: dict[str, Any] = {"trust_remote_code": config.trust_remote_code, "torch_dtype": _dtype()}
    if torch.cuda.is_available(): kwargs.update(device_map=config.device_map, low_cpu_mem_usage=True)
    model = cls.from_pretrained(config.model_id, **kwargs).eval()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if not torch.cuda.is_available(): model.to(device)
    return model, tokenizer, device


def _prompt(tokenizer: Any, question: str, input_language: str) -> str:
    system = (
        "You are a helpful mathematics assistant. Solve the problem accurately. "
        "Reply concisely in Bengali only, even when the question is written in English."
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    if getattr(tokenizer, "chat_template", None):
        for args in ({"enable_thinking": False}, {}):
            try: return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **args)
            except TypeError: pass
    return f"System: {system}\n\nUser: {question}\n\nAssistant:"


def _generate(model: Any, tokenizer: Any, device: str, prompts: list[str], max_new_tokens: int) -> tuple[list[str], float]:
    inputs = tokenizer(prompts, padding=True, return_tensors="pt", truncation=True, max_length=4096).to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False), time.perf_counter() - started


def _condition(model: Any, tokenizer: Any, device: str, questions: list[str], config: ExperimentConfig, language: str) -> tuple[list[str], list[str], list[float | None]]:
    results, errors, seconds = [""] * len(questions), [""] * len(questions), [None] * len(questions)
    for start in range(0, len(questions), config.batch_size):
        indexes = range(start, min(start + config.batch_size, len(questions)))
        prompts = [_prompt(tokenizer, questions[i], language) for i in indexes]
        print(f"[{language}] rows {start + 1}-{start + len(prompts)}/{len(questions)}", flush=True)
        try:
            replies, elapsed = _generate(model, tokenizer, device, prompts, config.max_new_tokens)
            for index, reply in zip(indexes, replies): results[index], seconds[index] = reply.strip(), elapsed / len(replies)
        except Exception as exc:
            for index in indexes: errors[index] = f"generation {type(exc).__name__}: {exc}"
    return results, errors, seconds


def _write(frame: pd.DataFrame, config: ExperimentConfig, *, status: str) -> None:
    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.output_csv, index=False, encoding="utf-8")
    config_data = asdict(config)
    config_data["input_csv"] = str(config.input_csv)
    config_data["output_csv"] = str(config.output_csv)
    metadata = {"config": config_data, "rows": len(frame), "status": status}
    config.output_csv.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_experiment(config: ExperimentConfig) -> Path:
    frame = pd.read_csv(config.input_csv, keep_default_na=False)
    required = {"sample_id", "Question", "translated_prompt_en", "translation_error"}
    if required.difference(frame.columns): raise KeyError(f"Input CSV missing {sorted(required.difference(frame.columns))}")
    if len(frame) != 50: raise ValueError(f"Expected exactly 50 validated rows, found {len(frame)}")
    if frame.translation_error.ne("").any(): raise ValueError("Input includes failed translations.")
    direct_ready = False
    if config.resume and config.output_csv.exists():
        old = pd.read_csv(config.output_csv, keep_default_na=False)
        if set(old.get("sample_id", [])) == set(frame.sample_id):
            old = old.set_index("sample_id").reindex(frame.sample_id)
            direct_columns = {"direct_mode_result", "direct_mode_error", "direct_mode_generation_seconds"}
            if direct_columns.issubset(old.columns):
                frame[list(direct_columns)] = old[list(direct_columns)].to_numpy()
                direct_ready = True
            if direct_ready and {"mt_mode_result", "mt_mode_error", "mt_mode_generation_seconds"}.issubset(old.columns):
                print(f"Complete output already exists: {config.output_csv}")
                return config.output_csv
    model, tokenizer, device = _load(config)
    if direct_ready:
        print("Reusing checkpointed direct Bengali results.")
    else:
        direct = _condition(model, tokenizer, device, frame.Question.astype(str).tolist(), config, "bn")
        frame[["direct_mode_result", "direct_mode_error", "direct_mode_generation_seconds"]] = pd.DataFrame(direct).T
        _write(frame, config, status="direct_complete")
    mt = _condition(model, tokenizer, device, frame.translated_prompt_en.astype(str).tolist(), config, "en")
    del model; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    frame[["mt_mode_result", "mt_mode_error", "mt_mode_generation_seconds"]] = pd.DataFrame(mt).T
    _write(frame, config, status="complete")
    print(f"Saved reviewer-ready results: {config.output_csv}")
    return config.output_csv
