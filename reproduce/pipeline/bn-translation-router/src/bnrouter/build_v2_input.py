from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import THESIS_ROOT

V2 = THESIS_ROOT / "translated-artifacts-v2"
V3 = THESIS_ROOT / "translated-artifacts-v3"
BENCHMARKS = ["bluck", "belebele", "bennumeval", "bnmmlu"]
OUT = Path(__file__).resolve().parents[2] / "runs" / "v2_population" / "input.csv"


def main() -> None:
    frames = []
    for b in BENCHMARKS:
        root = V3 if (V3 / b / "cleaned.csv").exists() else V2
        path = root / b / "cleaned.csv"
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        ok = (d.translation_error.str.strip() == "") & (d.translated_prompt_en.str.strip() != "")
        ok &= d.gold_answer.str.strip().str.upper().isin(list("ABCD"))
        frames.append(pd.DataFrame({
            "item_key": b + ":" + d.sample_id,
            "benchmark": b,
            "sample_id": d.sample_id,
            "group": "v2",
            "gold": d.gold_answer.str.strip().str.upper(),
            "direct_prompt": d.source_prompt_bn,
            "mt_prompt": d.translated_prompt_en,
        })[ok.values])
    out = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.benchmark.value_counts().to_dict(), len(out))


if __name__ == "__main__":
    main()
