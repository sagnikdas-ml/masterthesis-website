#!/usr/bin/env python3
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
CLAUDE_DIR = HERE.parent
sys.path.insert(0, str(CLAUDE_DIR))

from mcq_runner import MCQConfig, parse_args, run


REPO_ROOT = CLAUDE_DIR.parents[2]


if __name__ == "__main__":
    args = parse_args(__doc__ or "BnMMLU Claude run")
    run(MCQConfig(
        benchmark="bnmmlu",
        input_csv=REPO_ROOT / "model-trials/bnmmlu-mt-combined/data/bnmmlu_full_sample_20000.csv",
        output_csv=HERE / "runs/claude_haiku_4_5_bnmmlu_results20k.csv",
        expected_rows=20_000,
        request_concurrency=args.concurrency,
        max_cost_usd=args.max_cost_usd,
    ))
