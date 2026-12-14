# Experiment pipeline

These are the scripts that produced the released data, copied from the thesis repository with comments and docstrings
removed. Directory names match the original repository, so every relative path inside the scripts still resolves when
they are run from this folder. The analysis in `../thesis/` and `../run_all.py` needs none of this; use it to rerun or
audit a stage.

Hardware and services: the answering, scoring and translation stages need a CUDA GPU (the thesis used one NVIDIA A40 or
A100 per job). The Claude runs need an Anthropic API key (`ANTHROPIC_API_KEY`). Several scripts refuse to run outside a
Slurm job; on a single machine set `SLURM_JOB_ID=local` first.

```bash
pip install -r ../requirements.txt -r requirements-gpu.txt
export SLURM_JOB_ID=local
```

## 0. Put the released data where the scripts expect it

```bash
python ../fetch_data.py
python stage_released_data.py --check
```

This writes every released table back to its original path and file format and reports how many are byte-identical to
the experiment outputs (all except the BanglaMATH survey, whose reviewer IDs are anonymized, and the re-serialized
back-translation JSONL).
Any stage below can then be rerun on its own and its output compared with the staged file.

## 1. RQ1: DP and MTBP answers on the full benchmarks

Benchmark sources go under `benchmarks/` exactly as `full_data_mt_model_trials/benchmarks.py` reads them
(`benchmarks/BnMMLU/data/full/bnmmlu-full.parquet` and `.../hard/bnmmlu-hard.parquet`,
`benchmarks/Belebele/data/belebele_ben_Beng_test.csv`, `benchmarks/BLUCK/data/bluck_bn_mcq.csv`,
`benchmarks/BenNumEval/Task*.csv`, `benchmarks/banglamath/benchmark-bmath.csv`). Obtain them from the benchmark authors.

```bash
cd full_data_mt_model_trials
python run.py --model gemma --benchmark bnmmlu
python run.py --model qwen --benchmark bluck
python run.py --model tiny-aya-fire --benchmark belebele
python run.py --model claude --benchmark bennumeval --max-cost-usd 50
```

Each run writes `runs/<model>/<benchmark>/results.csv`, compared in the analysis as `rq1/full/*.parquet`. Translation uses
Sarvam Translate (the Hugging Face checkpoint `sagnikdas-ml/sarvam-translate` named in the scripts).

BanglaMATH: `model-trials/BanglaMATH-mt-combined/sample_validated_banglamath.py` draws the 50-item sample, then
`run_gemma4_12b.py`, `run_qwen3_8b.py` and `run_tiny_aya_fire.py` generate the free-text answers.
The historical cleaned-sample runs (Appendix A.1) are `model-trials/*-mt-combined/run_*.py` and
`model-trials/online-models/claude/*/run.py`.

## 2. Letter-probability scoring (input to RQ2 interventions and RQ3 routers)

```bash
cd bn-translation-router/src
python -m bnrouter.letter_logprobs --input ../runs/v2_population/input.csv \
    --output ../runs/v2_population/gemma4-12b/logprobs.csv --model gemma4-12b
python -m bnrouter.research --versions v2 v3 --out ../runs/rq2_rq3_v3 --jobs 4
```

`letter_logprobs` silently truncates prompts above 4,096 tokens; check lengths before scoring new prompts.

## 3. RQ2: controlled interventions, language mix, round trip

```bash
cd rq2-translation-artifacts
python common.py
for input in 0[1-5]_*/input_*.csv; do
  folder=$(dirname "$input"); variant=$(basename "$input" .csv); variant=${variant#input_}
  mkdir -p "$folder/results"
  PYTHONPATH=../bn-translation-router/src python -m bnrouter.letter_logprobs --input "$input" \
      --output "$folder/results/gemma4-12b_${variant}.csv" --model gemma4-12b --conditions mt
done
python 09_review_driven/run.py
```

`common.py` rebuilds the 750-item clean sample and every edited prompt with fixed seeds; the released
`rq2/interventions/prompts_*.parquet` files are its outputs. Back-translation:
`python -m bnrouter.backtranslate --input <input.csv> --output <backtranslation.jsonl>` and
`router-experiments/backtranslation-artifacts-20261027/run.py`. Complexity features and associations:
`router-experiments/linguistic-investigation-20261029/02_prompt_complexity/run.py`.

## 4. RQ3: routers

Reference routers (frozen hyperparameters refitted on the training split; the script asserts that validation accuracy
equals the frozen value and saves the `.joblib` files released in `rq3/models/`):

```bash
mv router-experiments/router-interpretation-20261028/results router-experiments/router-interpretation-20261028/released
python router-experiments/router-interpretation-20261028/run.py
```

Full selection (Pareto tree search and random-forest cutoff on validation, frozen to `selected_on_validation.json`
before the single test evaluation):

```bash
mv router-experiments/artifact-informed-20261027/results router-experiments/artifact-informed-20261027/released
python router-experiments/artifact-informed-20261027/run.py
```

The other RQ3 experiments follow the same pattern (move the released `results/` aside, run `run.py`):
`prompt-input-router-20261105` (BN-only and BN+EN prompt-only routers), `model-trials-router-20261101` (cleaned sample),
`training-size-20261103`, `task-aware-cutoffs-20261101`, `tree-controls-final-20261101`,
`human-feature-router-20261105`, `prompt-feature-ablation-20261105`, `linguistic-investigation-20261029`,
`nlp-diagnostics-20261029`. `thesis-statistics/collate.py` builds the summary statistics tables.

Random forests use `n_jobs=4` and `random_state=0`; with scikit-learn 1.9.1 the refits are deterministic.
