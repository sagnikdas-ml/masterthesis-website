from __future__ import annotations

import gc
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None
try:
    from transformers import AutoProcessor
except ImportError:
    AutoProcessor = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRANSLATION_MODEL = "sagnikdas-ml/sarvam-translate"
LABELS = ("A", "B", "C", "D")
BN_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BENGALI_SCRIPT_PATTERN = re.compile(r"[\u0980-\u09FF]")
TRANSLATION_VALIDATION_VERSION = 2
THINKING_PATTERN = re.compile(r"<think>.*?</think>|<\|channel\|>thought.*?<\|channel\|>", re.I | re.S)
LABEL_PATTERN = re.compile(r"(?<![A-Z])(?:OPTION|ANSWER|ANS|উত্তর)?\s*[:.)-]*\s*([A-D])(?![A-Z])", re.I)
EQUATION_PATTERN = re.compile(r"(?<![\w<])(?:[০-৯0-9A-Za-z.%]+(?:\s*[-+*/=xX×÷]\s*[০-৯0-9A-Za-z.%]+)+)(?![\w>])")
NUMBER_PATTERN = re.compile(r"(?<![\w<])[-+]?[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?(?![\w>])")


@dataclass(frozen=True)
class ExperimentConfig:
    model_key: str
    model_id: str
    input_csv: Path
    output_path: Path
    batch_size: int = 4
    translation_batch_size: int = 4
    max_new_tokens: int = 8
    translation_max_new_tokens: int = 128
    translation_checkpoint_rows: int = 512
    resume: bool = True
    translation_model_id: str = DEFAULT_TRANSLATION_MODEL
    device_map: str = "balanced"
    trust_remote_code: bool = True
    attention_implementation: str | None = None


def _dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (torch.float16 if torch.cuda.is_available() else torch.float32)


def _max_memory() -> dict[int | str, str] | None:
    if not torch.cuda.is_available():
        return None
    fraction = float(os.environ.get("GPU_MEMORY_FRACTION", "0.92"))
    result: dict[int | str, str] = {"cpu": os.environ.get("CPU_MAX_MEMORY", "128GiB")}
    for index in range(torch.cuda.device_count()):
        result[index] = f"{max(1, int(torch.cuda.get_device_properties(index).total_memory * fraction) // 2**30)}GiB"
    return result


def _input_device(model: Any) -> str:
    mapping = getattr(model, "hf_device_map", {})
    if isinstance(mapping, dict):
        for place in mapping.values():
            if isinstance(place, int): return f"cuda:{place}"
            if isinstance(place, str) and place.startswith("cuda"): return place
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _load_model(model_id: str, config: ExperimentConfig) -> tuple[Any, Any, str]:
    model_config = AutoConfig.from_pretrained(model_id, trust_remote_code=config.trust_remote_code)
    is_gemma4 = str(getattr(model_config, "model_type", "")).startswith("gemma4")
    if is_gemma4:
        if AutoProcessor is None:
            raise RuntimeError("Gemma 4 requires a Transformers release exposing AutoProcessor.")
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=config.trust_remote_code)
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Gemma 4 processor did not expose a text tokenizer.")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=config.trust_remote_code, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    kwargs: dict[str, Any] = {"trust_remote_code": config.trust_remote_code, "torch_dtype": _dtype()}
    if torch.cuda.is_available():
        kwargs.update(device_map=config.device_map, max_memory=_max_memory(), low_cpu_mem_usage=True)
    if config.attention_implementation:
        kwargs["attn_implementation"] = config.attention_implementation
    model_class = AutoModelForCausalLM
    if is_gemma4:
        if AutoModelForImageTextToText is None:
            raise RuntimeError("Gemma 4 requires a Transformers release exposing AutoModelForImageTextToText.")
        model_class = AutoModelForImageTextToText
    model = model_class.from_pretrained(model_id, **kwargs)
    if not torch.cuda.is_available(): model.to("cpu")
    model.eval()
    return model, tokenizer, _input_device(model)


def _release(model: Any | None) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def _chat_prompt(tokenizer: Any, system: str, user: str, *, enable_thinking: bool = False) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if getattr(tokenizer, "chat_template", None):
        for kwargs in ({"enable_thinking": enable_thinking}, {}):
            try:
                return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
            except TypeError:
                continue
    return f"System: {system}\n\nUser: {user}\n\nAssistant:"


def _generate(model: Any, tokenizer: Any, device: str, prompts: list[str], max_new_tokens: int) -> tuple[list[str], float]:
    inputs = tokenizer(prompts, padding=True, return_tensors="pt", truncation=True, max_length=4096).to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True, pad_token_id=tokenizer.pad_token_id)
    elapsed = time.perf_counter() - started
    prompt_width = inputs["input_ids"].shape[1]
    return tokenizer.batch_decode(ids[:, prompt_width:], skip_special_tokens=True, clean_up_tokenization_spaces=False), elapsed


def _protect(text: str) -> tuple[str, dict[str, str]]:
    spans = sorted([*EQUATION_PATTERN.finditer(text), *NUMBER_PATTERN.finditer(text)], key=lambda match: (match.start(), -(match.end()-match.start())))
    result, mapping, cursor = [], {}, 0
    for match in spans:
        if match.start() < cursor: continue
        token = f"__BNMMLU_KEEP_{len(mapping)}__"
        result.extend((text[cursor:match.start()], token)); mapping[token] = match.group(0); cursor = match.end()
    result.append(text[cursor:])
    return "".join(result), mapping


def _is_valid_english_translation(text: str) -> bool:
    return bool(text.strip()) and not BENGALI_SCRIPT_PATTERN.search(text)


def _optional_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    return float(value)


def _translate_all(
    frame: pd.DataFrame,
    config: ExperimentConfig,
    checkpoint: Callable[[list[str], list[str], list[float | None], int], None] | None = None,
) -> tuple[list[str], list[str], list[float | None]]:
    model, tokenizer, device = _load_model(config.translation_model_id, config)
    system = "Translate this Bengali text into English. Return only English text. Preserve numerals, equations, symbols, and named entities, but do not leave Bengali characters."
    retry_system = "Translate every Bengali word below into English. Return only English text with no Bengali characters. Preserve numerals, equations, symbols, and named entities."
    translations = frame.get("translated_prompt_en", pd.Series([""] * len(frame))).fillna("").astype(str).tolist()
    errors = frame.get("translation_error", pd.Series([""] * len(frame))).fillna("").astype(str).tolist()
    stored_latencies = frame.get("translation_seconds", pd.Series([None] * len(frame)))
    latencies = [_optional_float(value) for value in stored_latencies]
    complete = [_is_valid_english_translation(text) or bool(error) for text, error in zip(translations, errors)]
    segments, owners, maps = [], [], []
    row_segments: list[list[int]] = [[] for _ in range(len(frame))]
    for row_index, (_, row) in enumerate(frame.iterrows()):
        if complete[row_index]:
            continue
        for text in (str(row["question"]), *json.loads(row["options"])):
            protected, mapping = _protect(text)
            segments.append(protected)
            owners.append(row_index)
            maps.append(mapping)
            row_segments[row_index].append(len(segments) - 1)

    translated_segments, segment_errors, segment_latencies = [""] * len(segments), [""] * len(segments), [None] * len(segments)
    remaining = [0] * len(frame)
    for owner in owners:
        remaining[owner] += 1
    prompts = [_chat_prompt(tokenizer, system, segment) for segment in segments]
    completed_since_checkpoint = 0

    def finish_question(row_index: int) -> None:
        nonlocal completed_since_checkpoint
        indexes = row_segments[row_index]
        row_errors = [segment_errors[index] for index in indexes if segment_errors[index]]
        if row_errors:
            errors[row_index] = "; ".join(row_errors)
            translations[row_index] = ""
            latencies[row_index] = None
        else:
            question_en, *options_en = [translated_segments[index] for index in indexes]
            translations[row_index] = format_mcq(question_en, options_en, "en")
            latencies[row_index] = sum(segment_latencies[index] or 0.0 for index in indexes)
        complete[row_index] = True
        completed_since_checkpoint += 1

    for start in range(0, len(prompts), config.translation_batch_size):
        end = min(start + config.translation_batch_size, len(prompts))
        question_start = start // 5 + 1
        question_end = min(len(frame), (end - 1) // 5 + 1)
        print(f"[Sarvam translation] components {start + 1}-{end}/{len(prompts)} (questions {question_start}-{question_end}/{len(frame)})", flush=True)
        try:
            replies, elapsed = _generate(model, tokenizer, device, prompts[start:end], config.translation_max_new_tokens)
            for offset, reply in enumerate(replies):
                index = start + offset
                cleaned = THINKING_PATTERN.sub("", reply).strip()
                for token, original in maps[index].items(): cleaned = cleaned.replace(token, original.translate(BN_TO_ASCII_DIGITS))
                if _is_valid_english_translation(cleaned):
                    translated_segments[index], segment_latencies[index] = cleaned, elapsed / len(replies)
                    continue
                retry_prompt = _chat_prompt(tokenizer, retry_system, segments[index])
                retry, retry_elapsed = _generate(model, tokenizer, device, [retry_prompt], config.translation_max_new_tokens)
                retried = THINKING_PATTERN.sub("", retry[0]).strip()
                for token, original in maps[index].items(): retried = retried.replace(token, original.translate(BN_TO_ASCII_DIGITS))
                if _is_valid_english_translation(retried):
                    translated_segments[index], segment_latencies[index] = retried, elapsed / len(replies) + retry_elapsed
                else:
                    segment_errors[index] = "Translation validation failed: output contains Bengali script."
        except Exception as exc:
            for index in range(start, end): segment_errors[index] = f"translation {type(exc).__name__}: {exc}"
        for index in range(start, end):
            row_index = owners[index]
            remaining[row_index] -= 1
            if remaining[row_index] == 0:
                finish_question(row_index)
        if checkpoint and completed_since_checkpoint >= config.translation_checkpoint_rows:
            checkpoint(translations, errors, latencies, sum(complete))
            completed_since_checkpoint = 0
    _release(model)
    if checkpoint and completed_since_checkpoint:
        checkpoint(translations, errors, latencies, sum(complete))
    return translations, errors, latencies


def normalize_prediction(raw: object) -> str:
    text = THINKING_PATTERN.sub("", str(raw or "")).translate(BN_TO_ASCII_DIGITS).upper()
    matches = LABEL_PATTERN.findall(text)
    return matches[-1] if matches else ""


def format_mcq(question: object, options_json: object, language: str, *, include_instruction: bool = True) -> str:
    options = json.loads(str(options_json)) if isinstance(options_json, str) else list(options_json)
    instruction = "Return only one option label: A, B, C, or D." if language == "en" else "শুধু একটি অপশন লেবেল দিন: A, B, C, অথবা D।"
    mcq = f"{question}\n\n" + "\n".join(f"{label}. {option}" for label, option in zip(LABELS, options))
    return mcq + (f"\n\n{instruction}" if include_instruction else "")


def _run_condition(model: Any, tokenizer: Any, device: str, prompts: list[str], config: ExperimentConfig, language: str) -> tuple[list[str], list[str], list[str], list[float | None]]:
    system = "Answer the multiple-choice question. Return only A, B, C, or D; do not explain." if language == "en" else "বহুনির্বাচনী প্রশ্নের উত্তর দিন। শুধু A, B, C, অথবা D লিখুন; ব্যাখ্যা নয়।"
    raw, predictions, errors, latencies = [""]*len(prompts), [""]*len(prompts), [""]*len(prompts), [None]*len(prompts)
    rendered = [_chat_prompt(tokenizer, system, prompt, enable_thinking=False) if prompt.strip() else "" for prompt in prompts]
    active = [index for index, prompt in enumerate(rendered) if prompt]
    for start in range(0, len(active), config.batch_size):
        indexes = active[start:start + config.batch_size]
        condition = "direct Bengali" if language == "bn" else "Sarvam English"
        print(f"[{condition}] rows {indexes[0] + 1}-{indexes[-1] + 1}/{len(prompts)}", flush=True)
        try:
            replies, elapsed = _generate(model, tokenizer, device, [rendered[index] for index in indexes], config.max_new_tokens)
            for offset, reply in enumerate(replies):
                index = indexes[offset]; raw[index] = reply.strip(); predictions[index] = normalize_prediction(reply); latencies[index] = elapsed / len(replies)
        except Exception as exc:
            for index in indexes: errors[index] = f"generation {type(exc).__name__}: {exc}"
    return raw, predictions, errors, latencies


def _checkpoint(frame: pd.DataFrame, config: ExperimentConfig, metadata: dict[str, Any]) -> None:
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.output_path, index=False, encoding="utf-8")
    config.output_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _config_metadata(config: ExperimentConfig) -> dict[str, Any]:
    result = asdict(config)
    result["input_csv"] = str(config.input_csv)
    result["output_path"] = str(config.output_path)
    return result


def run_experiment(config: ExperimentConfig) -> Path:
    if not config.model_id.strip(): raise ValueError("MODEL_ID is empty; set a verified Hugging Face model ID in the helper runner.")
    frame = pd.read_csv(config.input_csv, keep_default_na=False)
    required = {"sample_id", "question", "options", "gold_answer"}
    if required.difference(frame.columns): raise KeyError(f"Input CSV missing: {sorted(required.difference(frame.columns))}")
    frame["mcq_content_bn"] = [format_mcq(q, opts, "bn", include_instruction=False) for q, opts in zip(frame.question, frame.options)]
    frame["mcq_prompt_bn"] = [format_mcq(q, opts, "bn") for q, opts in zip(frame.question, frame.options)]
    if config.resume and config.output_path.exists():
        old = pd.read_csv(config.output_path, keep_default_na=False)
        old_metadata_path = config.output_path.with_suffix(".metadata.json")
        old_translation_model = ""
        if old_metadata_path.exists():
            old_translation_model = json.loads(old_metadata_path.read_text(encoding="utf-8")).get("config", {}).get("translation_model_id", "")
        old_validation_version = 0
        if old_metadata_path.exists():
            old_validation_version = json.loads(old_metadata_path.read_text(encoding="utf-8")).get("translation_validation_version", 0)
        old_translations_valid = "translated_prompt_en" in old and old["translated_prompt_en"].map(_is_valid_english_translation).all()
        if set(old.sample_id) == set(frame.sample_id) and "sarvam_prediction" in old and old_translation_model == config.translation_model_id and old_validation_version == TRANSLATION_VALIDATION_VERSION and old_translations_valid:
            print(f"Resume: complete output already exists: {config.output_path}")
            return config.output_path
        if set(old.sample_id) == set(frame.sample_id) and "direct_prediction" in old:
            retained = old.set_index("sample_id").reindex(frame.sample_id)
            for column in (
                "direct_raw_response", "direct_prediction", "direct_error", "direct_generation_seconds",
                "translated_prompt_en", "translation_error", "translation_seconds",
            ):
                if column in retained: frame[column] = retained[column].tolist()
    already_translated = sum(
        _is_valid_english_translation(str(prompt)) or bool(error)
        for prompt, error in zip(frame.get("translated_prompt_en", pd.Series([""] * len(frame))), frame.get("translation_error", pd.Series([""] * len(frame))))
    )
    print(
        f"Stage 1/3: Sarvam Bengali-to-English translation "
        f"({already_translated}/{len(frame)} questions checkpointed; {len(frame) * 5} components total)",
        flush=True,
    )

    def checkpoint_translation(translations: list[str], errors: list[str], latencies: list[float | None], completed: int) -> None:
        frame["translated_prompt_en"] = translations
        frame["translation_error"] = errors
        frame["translation_seconds"] = latencies
        _checkpoint(frame, config, {
            "config": _config_metadata(config),
            "rows": len(frame),
            "status": "translation_in_progress",
            "translated_rows": completed,
        })
        print(f"Checkpointed Sarvam translation: {completed}/{len(frame)} questions.", flush=True)

    translations, translation_errors, translation_latencies = _translate_all(frame, config, checkpoint_translation)
    frame["translated_prompt_en"], frame["translation_error"], frame["translation_seconds"] = translations, translation_errors, translation_latencies
    _checkpoint(frame, config, {"config": _config_metadata(config), "rows": len(frame), "status": "translation_complete"})
    valid_translation = frame["translated_prompt_en"].map(_is_valid_english_translation) & frame["translation_error"].eq("")
    valid_rows = frame.index[valid_translation]
    rejected_rows = int((~valid_translation).sum())
    print(
        f"Translation gate accepted {len(valid_rows)}/{len(frame)} questions; "
        f"rejected {rejected_rows} before Gemma generation.",
        flush=True,
    )
    print(f"Stage 2/3: direct Bengali Gemma generation ({len(valid_rows)} translation-valid rows)", flush=True)
    model, tokenizer, device = _load_model(config.model_id, config)
    direct = _run_condition(model, tokenizer, device, frame.loc[valid_rows, "mcq_prompt_bn"].tolist(), config, "bn")
    frame[["direct_raw_response", "direct_prediction", "direct_error", "direct_generation_seconds"]] = ""
    frame.loc[valid_rows, ["direct_raw_response", "direct_prediction", "direct_error", "direct_generation_seconds"]] = pd.DataFrame(direct).T.to_numpy()
    _checkpoint(frame, config, {
        "config": _config_metadata(config), "rows": len(frame), "status": "direct_complete",
        "translation_valid_rows": int(len(valid_rows)), "translation_rejected_rows": rejected_rows,
    })
    print("Checkpointed direct Bengali condition.", flush=True)
    print(f"Stage 3/3: Gemma generation from validated English translations ({len(valid_rows)} rows)", flush=True)
    translated = _run_condition(model, tokenizer, device, frame.loc[valid_rows, "translated_prompt_en"].tolist(), config, "en")
    frame[["sarvam_raw_response", "sarvam_prediction", "sarvam_error", "sarvam_generation_seconds"]] = ""
    frame.loc[valid_rows, ["sarvam_raw_response", "sarvam_prediction", "sarvam_error", "sarvam_generation_seconds"]] = pd.DataFrame(translated).T.to_numpy()
    _release(model)
    frame.loc[frame.translation_error.ne(""), "sarvam_error"] = frame.loc[frame.translation_error.ne(""), "translation_error"]
    frame["direct_correct"] = frame.direct_prediction.eq(frame.gold_answer)
    frame["sarvam_correct"] = frame.sarvam_prediction.eq(frame.gold_answer)
    metadata = {
        "config": _config_metadata(config),
        "translation_validation_version": TRANSLATION_VALIDATION_VERSION,
        "rows": len(frame),
        "translation_valid_rows": int(len(valid_rows)),
        "translation_rejected_rows": rejected_rows,
        "direct_accuracy": float(frame.loc[valid_translation, "direct_correct"].mean()),
        "sarvam_accuracy": float(frame.loc[valid_translation, "sarvam_correct"].mean()),
    }
    _checkpoint(frame, config, metadata)
    print(f"Saved combined results: {config.output_path}")
    return config.output_path
