#!/usr/bin/env python3
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
CLAUDE_DIR = HERE.parent
sys.path.insert(0, str(CLAUDE_DIR))

from mcq_runner import MCQConfig, parse_args, run


REPO_ROOT = CLAUDE_DIR.parents[2]


if __name__ == "__main__":
    args = parse_args(__doc__ or "BLUCK Claude run")
    run(MCQConfig(
        benchmark="bluck",
        input_csv=REPO_ROOT / "benchmarks/BLUCK/data/bluck_bn_mcq.csv",
        output_csv=HERE / "runs/claude_haiku_4_5_bluck_results.csv",
        expected_rows=2_364,
        request_concurrency=args.concurrency,
        max_cost_usd=args.max_cost_usd,
    ))
