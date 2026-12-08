from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .sample_answers import DIRECT_SYSTEM, MT_SYSTEM

MODELS = {"gemma4-12b": "google/gemma-4-12B-it", "qwen3-8b": "Qwen/Qwen3-8B"}
LETTERS = "ABCD"
CONDITIONS = ("direct", "mt", "direct_en_instruction", "mt_bn_instruction")


def letter_token_ids(tokenizer) -> dict[str, list[int]]:
    ids = {}
    for letter in LETTERS:
        found = set()
        for variant in (letter, " " + letter, "▁" + letter):
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            if len(encoded) == 1:
                found.add(encoded[0])
        ids[letter] = sorted(found)
    return ids


def run(input_csv: Path, output: Path, *, model_key: str, batch_size: int = 8,
        conditions: tuple[str, ...] = CONDITIONS[:3]) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor

    model_id = MODELS[model_key]
    processor = AutoProcessor.from_pretrained(model_id) if model_key.startswith("gemma") else None
    tokenizer = processor.tokenizer if processor is not None else __import__("transformers").AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    tokenizer.padding_side = "left"
    model_class = AutoModelForImageTextToText if model_key.startswith("gemma") else AutoModelForCausalLM
    model = model_class.from_pretrained(model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                        device_map="balanced").eval()
    device = next(model.parameters()).device
    letter_ids = letter_token_ids(tokenizer)
    print({k: v for k, v in letter_ids.items()}, flush=True)

    frame = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    if not conditions or not set(conditions).issubset(CONDITIONS) or len(set(conditions)) != len(conditions):
        raise ValueError(f"Choose distinct conditions from {CONDITIONS}")
    jobs = []
    for row in frame.itertuples():
        prompts = {"direct": (DIRECT_SYSTEM, row.direct_prompt), "mt": (MT_SYSTEM, row.mt_prompt),
                   "direct_en_instruction": (MT_SYSTEM, row.direct_prompt),
                   "mt_bn_instruction": (DIRECT_SYSTEM, row.mt_prompt)}
        jobs.extend((row.item_key, cond, prompts[cond]) for cond in conditions)
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        texts = []
        for _, _, (system, user) in chunk:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False))
        batch = tokenizer(texts, padding=True, return_tensors="pt", truncation=True, max_length=4096).to(device)
        with torch.inference_mode():
            logits = model(**batch).logits[:, -1, :].float()
        logprobs = torch.log_softmax(logits, dim=-1).cpu().numpy()
        for (key, cond, _), lp in zip(chunk, logprobs):
            letter_lp = np.array([np.logaddexp.reduce(lp[letter_ids[L]]) for L in LETTERS])
            probs = np.exp(letter_lp - letter_lp.max())
            probs = probs / probs.sum()
            row = {"item_key": key, "condition": cond, "model": model_key,
                   "mass_on_letters": float(np.exp(letter_lp).sum())}
            row.update({f"p_{L}": float(p) for L, p in zip(LETTERS, probs)})
            row["pred"] = LETTERS[int(probs.argmax())]
            rows.append(row)
        print(f"  {min(start + batch_size, len(jobs))}/{len(jobs)}", flush=True)
    pd.DataFrame(rows).to_csv(output, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS[:3]))
    args = parser.parse_args()
    run(args.input, args.output, model_key=args.model, batch_size=args.batch_size, conditions=tuple(args.conditions))


if __name__ == "__main__":
    main()
