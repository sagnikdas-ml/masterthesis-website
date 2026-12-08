import argparse
import ast
import io
import re
import shutil
import tokenize
from pathlib import Path

FILES = """
full_data_mt_model_trials/run.py
full_data_mt_model_trials/benchmarks.py
full_data_mt_model_trials/category_taxonomy.py
model-trials/bnmmlu-mt-combined/run_bnmmlu_experiment.py
model-trials/bnmmlu-mt-combined/run_gemma4_12b.py
model-trials/bnmmlu-mt-combined/run_qwen3_8b.py
model-trials/bnmmlu-mt-combined/run_tiny_aya_fire.py
model-trials/bnmmlu-mt-combined/sample_bnmmlu_full.py
model-trials/bennumeval-mt-combined/run_bennumeval_experiment.py
model-trials/bennumeval-mt-combined/run_gemma4_12b.py
model-trials/bennumeval-mt-combined/run_qwen3_8b.py
model-trials/bennumeval-mt-combined/run_tiny_aya_fire.py
model-trials/BanglaMATH-mt-combined/run_banglamath_experiment.py
model-trials/BanglaMATH-mt-combined/run_gemma4_12b.py
model-trials/BanglaMATH-mt-combined/run_qwen3_8b.py
model-trials/BanglaMATH-mt-combined/run_tiny_aya_fire.py
model-trials/BanglaMATH-mt-combined/sample_validated_banglamath.py
model-trials/online-models/claude/common.py
model-trials/online-models/claude/sarvam.py
model-trials/online-models/claude/mcq_runner.py
model-trials/online-models/claude/belebele/run.py
model-trials/online-models/claude/bluck/run.py
model-trials/online-models/claude/bnmmlu/run.py
model-trials/online-models/claude/bennumeval/run.py
model-trials/online-models/claude/banglamath/run.py
bn-translation-router/src/bnrouter/__init__.py
bn-translation-router/src/bnrouter/config.py
bn-translation-router/src/bnrouter/text.py
bn-translation-router/src/bnrouter/signals.py
bn-translation-router/src/bnrouter/corpus.py
bn-translation-router/src/bnrouter/sample_answers.py
bn-translation-router/src/bnrouter/letter_logprobs.py
bn-translation-router/src/bnrouter/build_v2_input.py
bn-translation-router/src/bnrouter/research_features.py
bn-translation-router/src/bnrouter/research.py
bn-translation-router/src/bnrouter/classifier_sweep.py
bn-translation-router/src/bnrouter/interventions.py
bn-translation-router/src/bnrouter/backtranslate.py
bn-translation-router/src/bnrouter/jobs.py
rq2-translation-artifacts/common.py
rq2-translation-artifacts/08_backtranslation/make_input.py
rq2-translation-artifacts/08_backtranslation/validation_synthetic/make_input.py
rq2-translation-artifacts/08_backtranslation/validation_synthetic/analyze.py
rq2-translation-artifacts/09_review_driven/run.py
router-experiments/simple-explainable-20261027/run.py
router-experiments/simple-explainable-20261027/mixture.py
router-experiments/simple-explainable-20261027/synthetic.py
decision-tree-router/common.py
decision-tree-router/data.py
router-experiments/pareto-tree-20261027/run.py
router-experiments/artifact-ablation-20261027/run.py
router-experiments/artifact-informed-20261027/prepare.py
router-experiments/artifact-informed-20261027/features.py
router-experiments/artifact-informed-20261027/run.py
router-experiments/router-interpretation-20261028/run.py
router-experiments/backtranslation-artifacts-20261027/run.py
router-experiments/linguistic-investigation-20261029/common.py
router-experiments/linguistic-investigation-20261029/features.py
router-experiments/linguistic-investigation-20261029/associations.py
router-experiments/linguistic-investigation-20261029/02_prompt_complexity/run.py
router-experiments/linguistic-investigation-20261029/03_translation_fidelity/run.py
router-experiments/linguistic-investigation-20261029/04_feature_ablations/run.py
router-experiments/linguistic-investigation-20261029/05_interpretation/run.py
router-experiments/nlp-diagnostics-20261029/prepare.py
router-experiments/nlp-diagnostics-20261029/features.py
router-experiments/nlp-diagnostics-20261029/run.py
router-experiments/task-aware-cutoffs-20261101/run.py
router-experiments/tree-controls-final-20261101/run.py
router-experiments/training-size-20261103/run.py
router-experiments/model-trials-router-20261101/run.py
router-experiments/model-trials-router-20261101/baselines.py
router-experiments/prompt-input-router-20261105/run.py
router-experiments/prompt-input-router-20261105/routing.py
router-experiments/human-feature-router-20261105/run.py
router-experiments/human-feature-router-20261105/features.py
router-experiments/prompt-feature-ablation-20261105/run.py
thesis-statistics/paired_statistics.py
thesis-statistics/collate.py
""".split()

SCRUB = [
    (re.compile(r'"/home/hpc/[^"]*"'), 'str(Path(__file__).resolve().parents[3])'),
    (re.compile(r"'/home/hpc/[^']*'"), 'str(Path(__file__).resolve().parents[3])'),
    (re.compile(r"/home/(hpc|vault)/[\w/.-]*"), "<path>"),
]


def docstring_lines(source):
    lines = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                lines.add((first.lineno, first.end_lineno, len(node.body) == 1))
    return lines


def strip(source):
    lines = source.splitlines(keepends=True)
    for start, end, only in sorted(docstring_lines(source), reverse=True):
        indent = re.match(r"\s*", lines[start - 1]).group(0)
        lines[start - 1:end] = [indent + "pass\n"] if only else []
    source = "".join(lines)
    out, last = [], None
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    remove = {(t.start[0], t.start[1]) for t in tokens if t.type == tokenize.COMMENT and not t.string.startswith("#!")}
    result = []
    for number, line in enumerate(source.splitlines(keepends=True), 1):
        cut = [col for (row, col) in remove if row == number]
        if cut:
            stripped = line[:min(cut)].rstrip()
            if not stripped:
                continue
            line = stripped + "\n"
        result.append(line)
    text = "".join(result)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    for pattern, replacement in SCRUB:
        text = pattern.sub(replacement, text)
    ast.parse(text)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", type=Path, default=Path(__file__).resolve().parents[1] / "reproduce/pipeline")
    args = parser.parse_args()
    if args.target.exists():
        for child in args.target.iterdir():
            if child.name not in {"README.md", "stage_released_data.py"}:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    for relative in FILES:
        origin = args.source / relative
        text = strip(origin.read_text(encoding="utf-8")) if origin.is_file() else ""
        destination = args.target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
    print(f"{len(FILES)} files written to {args.target}")


if __name__ == "__main__":
    main()
