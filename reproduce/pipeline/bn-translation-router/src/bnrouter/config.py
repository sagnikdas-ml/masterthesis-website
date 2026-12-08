from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
THESIS_ROOT = Path(os.environ.get("THESIS_ROOT", str(Path(__file__).resolve().parents[3])))
TRANSLATED_ROOT = THESIS_ROOT / "translated-artifacts"
MODEL_TRIALS = THESIS_ROOT / "model-trials"
RUNS_ROOT = REPO_ROOT / "runs"
LOG_ROOT = REPO_ROOT / "logs"
SLURM_SCRIPT = REPO_ROOT / "slurm" / "backtranslate.sh"

SARVAM_MODEL_ID = "sagnikdas-ml/sarvam-translate"
SARVAM_REVISION = "5baa6e0124d4b4c46da4a28acb48936d91fdeb84"
BACK_INSTRUCTION = "Translate the text below to Bengali."

BENCHMARKS = ["bennumeval", "bnmmlu", "bluck", "belebele"]
MODELS = {
    "qwen3-8b": {"bennumeval": "qwen3-8b", "file": "qwen3_8b"},
    "gemma4-12b": {"bennumeval": "gemma4-12b", "file": "gemma4_12b"},
    "tiny-aya-fire": {"bennumeval": "tiny-aya-fire", "file": "tiny_aya_fire"},
}


def outcome_files(benchmark: str) -> dict[str, Path]:
    if benchmark == "bennumeval":
        return {m: MODEL_TRIALS / "bennumeval-mt-combined/runs" / v["bennumeval"] for m, v in MODELS.items()}
    if benchmark == "bnmmlu":
        return {m: MODEL_TRIALS / f"bnmmlu-mt-combined/runs/{v['file']}_bnmmlu_results20k.csv" for m, v in MODELS.items()}
    if benchmark == "bluck":
        return {m: MODEL_TRIALS / f"bluck-mt-combined/runs/{v['file']}_bluck_results.csv" for m, v in MODELS.items()}
    if benchmark == "belebele":
        return {m: MODEL_TRIALS / f"belebele-mt-combined/runs/{v['file']}_belebele_ben_Beng_results.csv" for m, v in MODELS.items()}
    raise ValueError(f"unknown benchmark {benchmark}")
