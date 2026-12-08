from __future__ import annotations

import gc
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "sagnikdas-ml/sarvam-translate"
BN_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BENGALI_SCRIPT = re.compile(r"[\u0980-\u09FF]")
THINKING = re.compile(r"<think>.*?</think>|<\|channel\|>thought.*?<\|channel\|>", re.I | re.S)
EQUATION = re.compile(r"(?<![\w<])(?:[০-৯0-9A-Za-z.%]+(?:\s*[-+*/=xX×÷]\s*[০-৯0-9A-Za-z.%]+)+)(?![\w>])")
NUMBER = re.compile(r"(?<![\w<])[-+]?[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?(?:\s*/\s*[০-৯0-9]+(?:[.,][০-৯0-9]+)?%?)?(?![\w>])")


@dataclass(frozen=True)
class Translation:
    text: str
    error: str
    seconds: float | None


def valid_english(text: object) -> bool:
    value = str(text or "").strip()
    return bool(value) and not BENGALI_SCRIPT.search(value)


def protect(text: str, prefix: str) -> tuple[str, dict[str, str]]:
    spans = sorted(
        [*EQUATION.finditer(text), *NUMBER.finditer(text)],
        key=lambda match: (match.start(), -(match.end() - match.start())),
    )
    parts: list[str] = []
    mapping: dict[str, str] = {}
    cursor = 0
    for match in spans:
        if match.start() < cursor:
            continue
        token = f"__{prefix}_KEEP_{len(mapping)}__"
        parts.extend((text[cursor:match.start()], token))
        mapping[token] = match.group(0)
        cursor = match.end()
    parts.append(text[cursor:])
    return "".join(parts), mapping


class SarvamTranslator:
    def __init__(self, batch_size: int = 8, max_new_tokens: int = 512) -> None:
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16 if torch.cuda.is_available() else torch.float32
        )
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": dtype}
        if torch.cuda.is_available():
            fraction = float(os.environ.get("GPU_MEMORY_FRACTION", "0.92"))
            maximum: dict[int | str, str] = {"cpu": os.environ.get("CPU_MAX_MEMORY", "128GiB")}
            for index in range(torch.cuda.device_count()):
                total = torch.cuda.get_device_properties(index).total_memory
                maximum[index] = f"{max(1, int(total * fraction) // 2**30)}GiB"
            kwargs.update(device_map="balanced", max_memory=maximum, low_cpu_mem_usage=True)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs).eval()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        mapping = getattr(self.model, "hf_device_map", {})
        if isinstance(mapping, dict):
            for place in mapping.values():
                if isinstance(place, int):
                    self.device = f"cuda:{place}"
                    break
                if isinstance(place, str) and place.startswith("cuda"):
                    self.device = place
                    break
        if not torch.cuda.is_available():
            self.model.to(self.device)

    def close(self) -> None:
        model = self.model
        self.model = None
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _prompt(self, system: str, text: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"System: {system}\n\nUser: {text}\n\nAssistant:"

    def _generate(self, prompts: list[str]) -> tuple[list[str], float]:
        inputs = self.tokenizer(
            prompts, padding=True, return_tensors="pt", truncation=True, max_length=4096
        ).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - started
        width = inputs["input_ids"].shape[1]
        replies = self.tokenizer.batch_decode(
            output[:, width:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return replies, elapsed

    def translate(
        self,
        texts: list[str],
        *,
        system: str,
        retry_system: str,
        prefix: str,
        protect_literals: bool = True,
        progress_label: str = "Sarvam translation",
    ) -> list[Translation]:
        protected: list[str] = []
        mappings: list[dict[str, str]] = []
        for text in texts:
            candidate, mapping = protect(text, prefix) if protect_literals else (text, {})
            protected.append(candidate)
            mappings.append(mapping)
        results = [Translation("", "not processed", None) for _ in texts]
        prompts = [self._prompt(system, text) for text in protected]
        for start in range(0, len(prompts), self.batch_size):
            end = min(start + self.batch_size, len(prompts))
            print(f"[{progress_label}] components {start + 1}-{end}/{len(prompts)}", flush=True)
            try:
                replies, elapsed = self._generate(prompts[start:end])
            except Exception as exc:
                error = f"translation {type(exc).__name__}: {exc}"
                for index in range(start, end):
                    results[index] = Translation("", error, None)
                continue
            for offset, reply in enumerate(replies):
                index = start + offset
                cleaned = THINKING.sub("", reply).strip()
                for token, original in mappings[index].items():
                    cleaned = cleaned.replace(token, original.translate(BN_TO_ASCII_DIGITS))
                seconds = elapsed / len(replies)
                if valid_english(cleaned):
                    results[index] = Translation(cleaned, "", seconds)
                    continue
                try:
                    retry, retry_elapsed = self._generate([self._prompt(retry_system, protected[index])])
                    cleaned = THINKING.sub("", retry[0]).strip()
                    for token, original in mappings[index].items():
                        cleaned = cleaned.replace(token, original.translate(BN_TO_ASCII_DIGITS))
                    seconds += retry_elapsed
                except Exception as exc:
                    results[index] = Translation("", f"translation retry {type(exc).__name__}: {exc}", None)
                    continue
                if valid_english(cleaned):
                    results[index] = Translation(cleaned, "", seconds)
                else:
                    results[index] = Translation(
                        "", "Translation validation failed: output is blank or contains Bengali script.", None
                    )
        return results
