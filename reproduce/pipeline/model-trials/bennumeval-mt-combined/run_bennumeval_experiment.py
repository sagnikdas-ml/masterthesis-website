from __future__ import annotations

import gc
import json
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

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
BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "BenNumEval"
DEFAULT_TRANSLATION_MODEL = "sagnikdas-ml/sarvam-translate"
TRANSLATION_VALIDATION_VERSION = 1
ANSWER_SCORING_VERSION = "exact_numeric_equivalence_v2"
BN_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BENGALI_SCRIPT_PATTERN = re.compile(r"[\u0980-\u09FF]")
THINKING_PATTERN = re.compile(r"<think>.*?</think>|<\|channel\|>thought.*?<\|channel\|>", re.I | re.S)
LABEL_PATTERN = re.compile(r"(?<![A-Z])(?:OPTION|ANSWER|ANS|উত্তর)?\s*[:.)-]*\s*([AB])(?![A-Z])", re.I)
NLI_PATTERN = re.compile(r"\b(entailment|contradiction|neutral)\b", re.I)
EQUATION_PATTERN = re.compile(r"(?<![\w<])(?:[০-৯0-9A-Za-z.%]+(?:\s*[-+*/=xX×÷]\s*[০-৯0-9A-Za-z.%]+)+)(?![\w>])")
NUMBER_PATTERN = re.compile(r"(?<![\w<])[-+]?[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?(?:\s*/\s*[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?)?(?![\w>])")
NUMERIC_RESPONSE_PATTERN = re.compile(r"(?<![\w<])[-+]?[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?(?:\s*/\s*[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?)?(?![\w>])")
PERCENT_ANSWER_CUE = re.compile(
    r"(?:শতকরা(?:\s+\S+){0,5}\s*(?:কত|_+)|"
    r"(?:কত|_+)(?:\s+\S+){0,3}\s*শতাংশ|"
    r"শতাংশ(?:\s+\S+){0,4}\s*(?:কত|_+))"
)

TASK_SPECS = (
    ("CA", "Task1(CA).csv", "Commonsense + Arithmetic", "numeric"),
    ("DS", "Task2(DS).csv", "Domain-Specific", "numeric"),
    ("CQ", "Task3(CQ).csv", "Commonsense + Quantitative", "binary_choice"),
    ("FiB", "Task4(FiB).csv", "Fill-in-the-Blanks", "numeric"),
    ("QNLI", "Task5(QNLI).csv", "Quantitative NLI", "nli"),
    ("AWP", "Task6(AWP).csv", "Arithmetic Word Problems", "numeric"),
)


@dataclass(frozen=True)
class ExperimentConfig:
    model_key: str
    model_id: str
    output_dir: Path
    benchmark_dir: Path = BENCHMARK_DIR
    batch_size: int = 4
    translation_batch_size: int = 4
    max_new_tokens: int = 16
    translation_max_new_tokens: int = 512
    resume: bool = True
    translation_model_id: str = DEFAULT_TRANSLATION_MODEL
    device_map: str = "balanced"
    trust_remote_code: bool = True
    attention_implementation: str | None = None


def _dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _max_memory() -> dict[int | str, str] | None:
    if not torch.cuda.is_available():
        return None
    fraction = float(os.environ.get("GPU_MEMORY_FRACTION", "0.92"))
    result: dict[int | str, str] = {"cpu": os.environ.get("CPU_MAX_MEMORY", "128GiB")}
    for index in range(torch.cuda.device_count()):
        total_gib = torch.cuda.get_device_properties(index).total_memory // 2**30
        result[index] = f"{max(1, int(total_gib * fraction))}GiB"
    return result


def _input_device(model: Any) -> str:
    mapping = getattr(model, "hf_device_map", {})
    if isinstance(mapping, dict):
        for place in mapping.values():
            if isinstance(place, int):
                return f"cuda:{place}"
            if isinstance(place, str) and place.startswith("cuda"):
                return place
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _load_model(model_id: str, config: ExperimentConfig) -> tuple[Any, Any, str]:
    model_config = AutoConfig.from_pretrained(model_id, trust_remote_code=config.trust_remote_code)
    is_gemma4 = str(getattr(model_config, "model_type", "")).startswith("gemma4")
    if is_gemma4:
        if AutoProcessor is None:
            raise RuntimeError("Gemma 4 needs a Transformers release exposing AutoProcessor.")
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
    model_class = AutoModelForImageTextToText if is_gemma4 else AutoModelForCausalLM
    if model_class is None:
        raise RuntimeError("This Transformers release does not support Gemma 4.")
    model = model_class.from_pretrained(model_id, **kwargs)
    if not torch.cuda.is_available():
        model.to("cpu")
    model.eval()
    return model, tokenizer, _input_device(model)


def _release(model: Any | None) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
    replies = tokenizer.batch_decode(ids[:, prompt_width:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return replies, elapsed


def _normal_text(value: object) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).translate(BN_TO_ASCII_DIGITS).strip().split())


def canonical_number(value: object) -> tuple[Fraction, bool] | None:
    text = _normal_text(value).replace(" ", "")
    percent = text.endswith("%")
    if percent:
        text = text[:-1]
    parts = text.split("/")
    if len(parts) not in {1, 2} or any(not re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", part) for part in parts):
        return None
    try:
        numbers = [Fraction(Decimal(part.replace(",", "."))) for part in parts]
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None
    if len(numbers) == 2:
        if numbers[1] == 0:
            return None
        number = numbers[0] / numbers[1]
    else:
        number = numbers[0]
    return number, percent


def normalize_numeric(value: object) -> str:
    parsed = canonical_number(value)
    if parsed is not None:
        number, percent = parsed
        text = str(number.numerator) if number.denominator == 1 else f"{number.numerator}/{number.denominator}"
        return text + ("%" if percent else "")
    return _normal_text(value).casefold()


def numeric_answers_equivalent(gold: object, prediction: object, prompt_bn: object = "") -> bool:
    expected = canonical_number(gold)
    observed = canonical_number(prediction)
    if expected is None or observed is None:
        return False
    expected_value, expected_percent = expected
    observed_value, observed_percent = observed
    if expected_percent != observed_percent and not PERCENT_ANSWER_CUE.search(_normal_text(prompt_bn)):
        return False
    return expected_value == observed_value


def answers_equivalent(gold: object, prediction: object, answer_kind: str, prompt_bn: object = "") -> bool:
    if answer_kind == "numeric":
        return numeric_answers_equivalent(gold, prediction, prompt_bn)
    return str(gold).strip().casefold() == str(prediction).strip().casefold()


def normalize_gold(answer: object, answer_kind: str) -> str:
    if answer_kind == "binary_choice":
        match = re.search(r"([12])", _normal_text(answer))
        if not match:
            raise ValueError(f"Unexpected CQ answer: {answer!r}")
        return "A" if match.group(1) == "1" else "B"
    if answer_kind == "nli":
        value = _normal_text(answer).casefold()
        if value not in {"entailment", "contradiction", "neutral"}:
            raise ValueError(f"Unexpected QNLI answer: {answer!r}")
        return value
    return normalize_numeric(answer)


def normalize_prediction(raw: object, answer_kind: str) -> str:
    text = THINKING_PATTERN.sub("", str(raw or "")).strip()
    if answer_kind == "binary_choice":
        matches = LABEL_PATTERN.findall(text.upper())
        return matches[-1].upper() if matches else ""
    if answer_kind == "nli":
        matches = NLI_PATTERN.findall(text)
        return matches[-1].casefold() if matches else ""
    matches = NUMERIC_RESPONSE_PATTERN.findall(text)
    return normalize_numeric(matches[-1]) if matches else ""


def _read_benchmark(benchmark_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for task_type, filename, description, answer_kind in TASK_SPECS:
        source_path = benchmark_dir / filename
        if not source_path.exists():
            raise FileNotFoundError(f"Missing BenNumEval source file: {source_path}")
        source = pd.read_csv(source_path, keep_default_na=False)
        required = {"Q No.", "Answer"}
        if required.difference(source.columns):
            raise KeyError(f"{filename} is missing {sorted(required.difference(source.columns))}")
        for _, item in source.iterrows():
            number = _normal_text(item["Q No."])
            row: dict[str, object] = {
                "sample_id": f"{task_type}-{number}",
                "source_csv": filename,
                "task_type": task_type,
                "task_description": description,
                "answer_kind": answer_kind,
                "question_no": number,
                "gold_answer_raw": _normal_text(item["Answer"]),
                "gold_answer": normalize_gold(item["Answer"], answer_kind),
                "domain": _normal_text(item.get("Domain", "")),
                "sub_domain": _normal_text(item.get("Sub-Domain", "")),
                "question": _normal_text(item.get("Question", "")),
                "premise": _normal_text(item.get("Premise", "")),
                "hypothesis": _normal_text(item.get("Hypothesis", "")),
                "option_a": _normal_text(item.get("option1", "")),
                "option_b": _normal_text(item.get("option2", "")),
            }
            rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.sample_id.duplicated().any():
        raise ValueError("BenNumEval sample IDs are not unique.")
    if len(frame) != 3255:
        raise ValueError(f"Expected 3,255 BenNumEval rows, found {len(frame)}.")
    return frame


def format_prompt(row: pd.Series | dict[str, object], language: str, *, include_instruction: bool = True) -> str:
    kind = str(row["answer_kind"])
    if kind == "binary_choice":
        body = f"{row['question']}\n\nA. {row['option_a']}\nB. {row['option_b']}"
        instruction = "সঠিক বিকল্পটি বেছে নিন। কেবল A অথবা B লিখুন।" if language == "bn" else "Choose the correct option. Return only A or B."
    elif kind == "nli":
        body = f"Premise: {row['premise']}\n\nHypothesis: {row['hypothesis']}"
        instruction = (
            "প্রিমাইসের ভিত্তিতে হাইপোথিসিসটি entailment, contradiction, নাকি neutral তা নির্ধারণ করুন। "
            "কেবল entailment, contradiction, অথবা neutral লিখুন।"
            if language == "bn" else
            "Classify the hypothesis against the premise as entailment, contradiction, or neutral. "
            "Return only entailment, contradiction, or neutral."
        )
    else:
        body = str(row["question"])
        instruction = "সমস্যাটি সমাধান করুন। কেবল চূড়ান্ত সংখ্যাগত উত্তরটি লিখুন; কোনো ব্যাখ্যা নয়।" if language == "bn" else "Solve the problem. Return only the final numerical answer; do not explain."
    return body + (f"\n\n{instruction}" if include_instruction else "")


def _protect(text: str) -> tuple[str, dict[str, str]]:
    spans = sorted([*EQUATION_PATTERN.finditer(text), *NUMBER_PATTERN.finditer(text)], key=lambda match: (match.start(), -(match.end() - match.start())))
    result: list[str] = []
    mapping: dict[str, str] = {}
    cursor = 0
    for match in spans:
        if match.start() < cursor:
            continue
        token = f"__BENNUM_KEEP_{len(mapping)}__"
        result.extend((text[cursor:match.start()], token))
        mapping[token] = match.group(0)
        cursor = match.end()
    result.append(text[cursor:])
    return "".join(result), mapping


def _is_valid_english_translation(text: str) -> bool:
    return bool(text.strip()) and not BENGALI_SCRIPT_PATTERN.search(text)


def _translation_segments(row: pd.Series) -> list[tuple[str, str]]:
    if row.answer_kind == "binary_choice":
        return [("question", row.question), ("option_a", row.option_a), ("option_b", row.option_b)]
    if row.answer_kind == "nli":
        return [("premise", row.premise), ("hypothesis", row.hypothesis)]
    return [("question", row.question)]


def _translate_all(frame: pd.DataFrame, config: ExperimentConfig) -> tuple[list[str], list[str], list[float | None]]:
    model, tokenizer, device = _load_model(config.translation_model_id, config)
    system = "Translate this Bengali text into English. Return only English text. Preserve numerals, equations, symbols, units, and named entities, but do not leave Bengali characters."
    retry_system = "Translate every Bengali word below into English. Return only English text with no Bengali characters. Preserve numerals, equations, symbols, units, and named entities."
    segments: list[str] = []
    owners: list[int] = []
    fields: list[str] = []
    maps: list[dict[str, str]] = []
    for row_index, (_, row) in enumerate(frame.iterrows()):
        for field, source_text in _translation_segments(row):
            protected, mapping = _protect(str(source_text))
            segments.append(protected)
            owners.append(row_index)
            fields.append(field)
            maps.append(mapping)
    translated = [""] * len(segments)
    errors = [""] * len(segments)
    latencies: list[float | None] = [None] * len(segments)
    prompts = [_chat_prompt(tokenizer, system, segment) for segment in segments]
    for start in range(0, len(prompts), config.translation_batch_size):
        end = min(start + config.translation_batch_size, len(prompts))
        print(f"[Sarvam translation] components {start + 1}-{end}/{len(prompts)}", flush=True)
        try:
            replies, elapsed = _generate(model, tokenizer, device, prompts[start:end], config.translation_max_new_tokens)
            for offset, reply in enumerate(replies):
                index = start + offset
                cleaned = THINKING_PATTERN.sub("", reply).strip()
                for token, original in maps[index].items():
                    cleaned = cleaned.replace(token, original.translate(BN_TO_ASCII_DIGITS))
                if _is_valid_english_translation(cleaned):
                    translated[index], latencies[index] = cleaned, elapsed / len(replies)
                    continue
                retry, retry_elapsed = _generate(model, tokenizer, device, [_chat_prompt(tokenizer, retry_system, segments[index])], config.translation_max_new_tokens)
                retried = THINKING_PATTERN.sub("", retry[0]).strip()
                for token, original in maps[index].items():
                    retried = retried.replace(token, original.translate(BN_TO_ASCII_DIGITS))
                if _is_valid_english_translation(retried):
                    translated[index], latencies[index] = retried, elapsed / len(replies) + retry_elapsed
                else:
                    errors[index] = "Translation validation failed: output is blank or contains Bengali script."
        except Exception as exc:
            for index in range(start, end):
                errors[index] = f"translation {type(exc).__name__}: {exc}"
    _release(model)

    prompts_en, row_errors, row_latencies = [""] * len(frame), [""] * len(frame), [None] * len(frame)
    translated_by_row: list[dict[str, str]] = [dict() for _ in range(len(frame))]
    for index, owner in enumerate(owners):
        if errors[index]:
            row_errors[owner] = "; ".join(filter(None, (row_errors[owner], errors[index])))
        translated_by_row[owner][fields[index]] = translated[index]
        row_latencies[owner] = (row_latencies[owner] or 0.0) + (latencies[index] or 0.0)
    for row_index, (_, row) in enumerate(frame.iterrows()):
        if row_errors[row_index]:
            continue
        translated_row = row.copy()
        for field, value in translated_by_row[row_index].items():
            translated_row[field] = value
        candidate = format_prompt(translated_row, "en")
        if _is_valid_english_translation(candidate):
            prompts_en[row_index] = candidate
        else:
            row_errors[row_index] = "Translation validation failed after prompt assembly: Bengali script remains."
    return prompts_en, row_errors, row_latencies


def _run_condition(model: Any, tokenizer: Any, device: str, frame: pd.DataFrame, prompts: list[str], config: ExperimentConfig, language: str) -> tuple[list[str], list[str], list[str], list[float | None]]:
    system = (
        "Follow the requested output format exactly. Return only the answer and no explanation."
        if language == "en" else "চাওয়া আউটপুট ফরম্যাটটি ঠিকভাবে অনুসরণ করুন। শুধু উত্তর লিখুন, কোনো ব্যাখ্যা নয়।"
    )
    raw, predictions, errors = [""] * len(prompts), [""] * len(prompts), [""] * len(prompts)
    latencies: list[float | None] = [None] * len(prompts)
    rendered = [_chat_prompt(tokenizer, system, prompt, enable_thinking=False) if prompt.strip() else "" for prompt in prompts]
    active = [index for index, prompt in enumerate(rendered) if prompt]
    for start in range(0, len(active), config.batch_size):
        indexes = active[start:start + config.batch_size]
        condition = "direct Bengali" if language == "bn" else "Sarvam English"
        print(f"[{condition}] rows {indexes[0] + 1}-{indexes[-1] + 1}/{len(prompts)}", flush=True)
        try:
            replies, elapsed = _generate(model, tokenizer, device, [rendered[index] for index in indexes], config.max_new_tokens)
            for offset, reply in enumerate(replies):
                index = indexes[offset]
                raw[index] = reply.strip()
                predictions[index] = normalize_prediction(reply, str(frame.iloc[index].answer_kind))
                latencies[index] = elapsed / len(replies)
        except Exception as exc:
            for index in indexes:
                errors[index] = f"generation {type(exc).__name__}: {exc}"
    return raw, predictions, errors, latencies


def _checkpoint(frame: pd.DataFrame, output_path: Path, metadata: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, encoding="utf-8")
    output_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _config_metadata(config: ExperimentConfig) -> dict[str, Any]:
    result = asdict(config)
    for key in ("output_dir", "benchmark_dir"):
        result[key] = str(result[key])
    return result


def _completed_resume(frame: pd.DataFrame, config: ExperimentConfig, output_path: Path) -> pd.DataFrame | None:
    if not config.resume or not output_path.exists():
        return None
    old = pd.read_csv(output_path, keep_default_na=False)
    if set(old.get("sample_id", [])) != set(frame.sample_id):
        return None
    metadata_path = output_path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    old_translation_model = metadata.get("config", {}).get("translation_model_id", "")
    translations_valid = "translated_prompt_en" in old and old.translated_prompt_en.map(_is_valid_english_translation).all()
    final_columns = {"direct_prediction", "sarvam_prediction", "direct_correct", "sarvam_correct"}
    if final_columns.issubset(old.columns) and old_translation_model == config.translation_model_id and metadata.get("translation_validation_version") == TRANSLATION_VALIDATION_VERSION and translations_valid:
        print(f"Resume: complete output already exists: {output_path}")
        return old.set_index("sample_id").reindex(frame.sample_id).reset_index()
    if "direct_prediction" in old:
        retained = old.set_index("sample_id").reindex(frame.sample_id)
        for column in ("direct_raw_response", "direct_prediction", "direct_error", "direct_generation_seconds"):
            if column in retained:
                frame[column] = retained[column].tolist()
    return None


def _task_output_path(config: ExperimentConfig, task_type: str) -> Path:
    filename = next(filename for code, filename, _, _ in TASK_SPECS if code == task_type)
    return config.output_dir / f"{Path(filename).stem}_results.csv"


def _run_task(config: ExperimentConfig, frame: pd.DataFrame, output_path: Path) -> Path:
    frame["prompt_content_bn"] = [format_prompt(row, "bn", include_instruction=False) for _, row in frame.iterrows()]
    frame["direct_prompt_bn"] = [format_prompt(row, "bn") for _, row in frame.iterrows()]
    completed = _completed_resume(frame, config, output_path)
    if completed is not None:
        return output_path
    if "direct_prediction" not in frame:
        print(f"Stage 1/3: direct Bengali generation ({len(frame)} rows)", flush=True)
        model, tokenizer, device = _load_model(config.model_id, config)
        direct = _run_condition(model, tokenizer, device, frame, frame.direct_prompt_bn.tolist(), config, "bn")
        frame[["direct_raw_response", "direct_prediction", "direct_error", "direct_generation_seconds"]] = pd.DataFrame({
            "direct_raw_response": direct[0], "direct_prediction": direct[1], "direct_error": direct[2], "direct_generation_seconds": direct[3],
        })
        _release(model)
        _checkpoint(frame, output_path, {"config": _config_metadata(config), "rows": len(frame), "task_type": frame.task_type.iloc[0], "status": "direct_complete"})
        print("Checkpointed direct Bengali condition.")
    else:
        print("Stage 1/3: direct Bengali generation already checkpointed; reusing it.", flush=True)
    component_count = sum(len(_translation_segments(row)) for _, row in frame.iterrows())
    print(f"Stage 2/3: Sarvam Bengali-to-English translation ({len(frame)} questions, {component_count} components)", flush=True)
    translations, translation_errors, translation_seconds = _translate_all(frame, config)
    frame["translated_prompt_en"] = translations
    frame["translation_error"] = translation_errors
    frame["translation_seconds"] = translation_seconds
    _checkpoint(frame, output_path, {"config": _config_metadata(config), "rows": len(frame), "task_type": frame.task_type.iloc[0], "status": "translation_complete"})
    print(f"Stage 3/3: model generation from validated English translations ({len(frame)} rows)", flush=True)
    model, tokenizer, device = _load_model(config.model_id, config)
    translated = _run_condition(model, tokenizer, device, frame, translations, config, "en")
    frame[["sarvam_raw_response", "sarvam_prediction", "sarvam_error", "sarvam_generation_seconds"]] = pd.DataFrame({
        "sarvam_raw_response": translated[0], "sarvam_prediction": translated[1], "sarvam_error": translated[2], "sarvam_generation_seconds": translated[3],
    })
    _release(model)
    failed_translation = frame.translation_error.ne("")
    frame.loc[failed_translation, "sarvam_error"] = frame.loc[failed_translation, "translation_error"]
    frame["evaluation_valid"] = [
        kind != "numeric" or canonical_number(gold) is not None
        for kind, gold in zip(frame.answer_kind, frame.gold_answer)
    ]
    frame["direct_correct"] = [
        valid and answers_equivalent(gold, prediction, kind, prompt)
        for valid, gold, prediction, kind, prompt in zip(
            frame.evaluation_valid, frame.gold_answer, frame.direct_prediction,
            frame.answer_kind, frame.direct_prompt_bn,
        )
    ]
    frame["sarvam_correct"] = [
        valid and answers_equivalent(gold, prediction, kind, prompt)
        for valid, gold, prediction, kind, prompt in zip(
            frame.evaluation_valid, frame.gold_answer, frame.sarvam_prediction,
            frame.answer_kind, frame.direct_prompt_bn,
        )
    ]
    frame["comparison_outcome"] = [
        "invalid_reference" if not valid else
        "both_correct" if direct and translated else "direct_only" if direct else "mt_only" if translated else "neither_correct"
        for valid, direct, translated in zip(frame.evaluation_valid, frame.direct_correct, frame.sarvam_correct)
    ]
    scored = frame.loc[frame.evaluation_valid]
    metadata = {
        "config": _config_metadata(config),
        "translation_validation_version": TRANSLATION_VALIDATION_VERSION,
        "answer_scoring_version": ANSWER_SCORING_VERSION,
        "rows": len(frame),
        "task_type": frame.task_type.iloc[0],
        "evaluation_valid_rows": int(frame.evaluation_valid.sum()),
        "invalid_reference_rows": int((~frame.evaluation_valid).sum()),
        "direct_accuracy": float(scored.direct_correct.mean()),
        "sarvam_accuracy": float(scored.sarvam_correct.mean()),
        "comparison_outcomes": frame.comparison_outcome.value_counts().to_dict(),
    }
    _checkpoint(frame, output_path, metadata)
    print(f"Saved {frame.task_type.iloc[0]} results: {output_path}")
    return output_path


def run_experiment(config: ExperimentConfig) -> list[Path]:
    if not config.model_id.strip():
        raise ValueError("MODEL_ID is empty; set a Hugging Face model ID in the helper runner.")
    full_frame = _read_benchmark(config.benchmark_dir)
    outputs: list[Path] = []
    for task_type, _, description, _ in TASK_SPECS:
        task_frame = full_frame.loc[full_frame.task_type.eq(task_type)].copy().reset_index(drop=True)
        print(f"=== {task_type}: {description} ({len(task_frame)} questions) ===", flush=True)
        outputs.append(_run_task(config, task_frame, _task_output_path(config, task_type)))
    return outputs
