import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

MODELS_FULL = {"gemma": "gemma4-12b", "qwen": "qwen3-8b", "tiny-aya-fire": "tiny-aya-fire", "claude": "claude-haiku-4.5"}
BENCHMARKS = ["belebele", "bennumeval", "bluck", "bnmmlu"]
TRIAL_FILES = {"gemma4-12b": "gemma4_12b", "qwen3-8b": "qwen3_8b", "tiny-aya-fire": "tiny_aya_fire"}
LIMIT = 24 * 1024 * 1024


def sha256(path, uncompressed=False):
    h = hashlib.sha256()
    with (gzip.open(path, "rb") if uncompressed else open(path, "rb")) as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Bundle:
    def __init__(self, source, target):
        self.source = source
        self.target = target
        self.entries = []

    def _source(self, path):
        entry = {"path": path.relative_to(self.source).as_posix(), "sha256": sha256(path)}
        if path.suffix == ".gz":
            entry["uncompressed_sha256"] = sha256(path, uncompressed=True)
        return entry

    def _record(self, dest, sources, rows=None):
        size = dest.stat().st_size
        if size > LIMIT:
            raise SystemExit(f"{dest} is {size} bytes, above the per-file limit")
        self.entries.append({
            "path": dest.relative_to(self.target).as_posix(),
            "bytes": size,
            "sha256": sha256(dest),
            "rows": rows,
            "sources": [self._source(p) for p in sources],
        })

    def table(self, dest, sources, transform=None, **read):
        paths = [self.source / s for s in sources]
        frames = []
        for p in paths:
            if p.suffix == ".jsonl":
                frame = pd.read_json(p, lines=True, dtype=False).astype(str)
            else:
                frame = pd.read_csv(p, keep_default_na=False, dtype=str, **read)
            if len(paths) > 1:
                frame.insert(0, "source_file", p.name)
            frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
        if transform is not None:
            frame = transform(frame)
        out = self.target / dest
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out, index=False, compression="zstd", compression_level=19)
        self._record(out, paths, len(frame))

    def copy(self, dest, source):
        src = self.source / source
        out = self.target / dest
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        self._record(out, [src])

    def json(self, dest, sources, value):
        out = self.target / dest
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._record(out, [self.source / s for s in sources])

    def write_manifest(self):
        manifest = {"description": "Released evidence for the master thesis reproduction package.",
                    "files": sorted(self.entries, key=lambda e: e["path"])}
        (self.target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def anonymise_survey(frame):
    ids = {"df98383c88ed60e1": "reviewer1", "5b514e8748ad4e36": "reviewer2"}
    hashed = frame.reviewer_id.map(lambda name: hashlib.sha256(name.encode()).hexdigest()[:16])
    if set(hashed) - set(ids):
        raise SystemExit("Unexpected reviewer ids in the survey")
    frame["reviewer_id"] = hashed.map(ids)
    return frame


def rq1(b):
    metadata = {}
    for raw, model in MODELS_FULL.items():
        for bench in BENCHMARKS:
            folder = Path("data/RQ1/full_data_mt_model_trials/runs") / raw / bench
            if not (b.source / folder).is_dir():
                continue
            b.table(f"rq1/full/{model}_{bench}.parquet", [folder / "results.csv.gz"], compression="gzip")
            meta = json.loads((b.source / folder / "metadata.json").read_text())
            meta["source"] = Path(meta["source"]).name
            metadata[f"{model}/{bench}"] = meta
    b.json("rq1/full/metadata.json", [], metadata)
    trials = Path("model-trials")
    for model, stem in TRIAL_FILES.items():
        b.table(f"rq1/cleaned/{model}_belebele.parquet", [trials / f"belebele-mt-combined/runs/{stem}_belebele_ben_Beng_results.csv"])
        b.table(f"rq1/cleaned/{model}_bluck.parquet", [trials / f"bluck-mt-combined/runs/{stem}_bluck_results.csv"])
        b.table(f"rq1/cleaned/{model}_bnmmlu.parquet", [trials / f"bnmmlu-mt-combined/runs/{stem}_bnmmlu_results20k.csv"])
        tasks = sorted((b.source / trials / "bennumeval-mt-combined/runs" / model).glob("*_results.csv"))
        b.table(f"rq1/cleaned/{model}_bennumeval.parquet", [p.relative_to(b.source) for p in tasks])
    claude = trials / "online-models/claude"
    for bench in BENCHMARKS:
        pattern = "*_results20k.csv" if bench == "bnmmlu" else "*_results.csv"
        files = sorted((b.source / claude / bench / "runs").glob(pattern))
        b.table(f"rq1/cleaned/claude-haiku-4.5_{bench}.parquet", [p.relative_to(b.source) for p in files])
    math = trials / "BanglaMATH-mt-combined"
    b.table("rq1/banglamath/sample.parquet", [math / "data/banglamath_sarvam_validated_sample_50.csv"])
    for model, stem in TRIAL_FILES.items():
        b.table(f"rq1/banglamath/{model}.parquet", [math / f"runs/{stem}_results.csv"])
    b.table("rq1/banglamath/survey.parquet", [math / "user-reviewed-results/responses.csv"], anonymise_survey)


def rq2(b):
    b.table("rq2/human/reviews.parquet", ["data/RQ2/human-annotation-20261029/analysis-20261101/results/merged_reviews.csv"])
    b.table("rq2/human/router_cases.parquet", ["data/RQ2/human-annotation-20261029/analysis-20261101/results/router_cases.csv"])
    art = Path("rq2-translation-artifacts")
    b.table("rq2/interventions/sample.parquet", [art / "sample/sample.csv"])
    variants = {"01_numbers": ["corrupt_number"], "02_symbols": ["strip_symbols"], "03_length": ["pad_1p5x", "pad_2x"],
                "04_preamble": ["preamble_meta"], "05_dropout": ["drop_10", "drop_25"]}
    for model in ["gemma4-12b", "qwen3-8b"]:
        b.table(f"rq2/interventions/{model}_original.parquet", [f"bn-translation-router/runs/v2_population/{model}/logprobs.csv"])
        for folder, names in variants.items():
            for name in names:
                b.table(f"rq2/interventions/{model}_{name}.parquet", [art / f"{folder}/results/{model}_{name}.csv"])
        b.table(f"rq2/interventions/{model}_mt_bn_instruction.parquet", [art / f"06_instruction_language/results/{model}_mt_bn_instruction.csv"])
        b.table(f"rq2/language_mix/{model}.parquet", [art / f"09_review_driven/{model}/item_results.csv"])
        b.copy(f"rq2/language_mix/{model}_protocol.json", str(art / f"09_review_driven/{model}/protocol.json"))
    for folder, names in variants.items():
        for name in names:
            b.table(f"rq2/interventions/prompts_{name}.parquet", [art / f"{folder}/input_{name}.csv"])
    ling = Path("router-experiments/linguistic-investigation-20261029")
    b.table("rq2/complexity/source_features.parquet", [ling / "02_prompt_complexity/results_v2/source_features.csv"])
    b.table("rq2/roundtrip/script_quality.parquet", [ling / "03_translation_fidelity/results/script_quality.csv"])
    bt = Path("router-experiments/backtranslation-artifacts-20261027/results")
    b.table("rq2/roundtrip/sample.parquet", [bt / "input.csv"])
    b.table("rq2/roundtrip/features.parquet", [bt / "backtranslation_features.csv"])
    b.table("rq2/roundtrip/outputs.parquet", [bt / "backtranslation.jsonl"])


def rq3(b):
    base = Path("data/RQ3/router-experiments")
    b.table("rq3/population_features.parquet", [base / "artifact-informed-20261027/results/population_features.csv.gz"], compression="gzip")
    b.table("rq3/reference_predictions.parquet", [base / "artifact-informed-20261027/results/predictions.csv.gz"], compression="gzip")
    b.copy("rq3/reference_selection.json", "router-experiments/artifact-informed-20261027/results/selected_on_validation.json")
    b.table("rq3/population_prompts.parquet", ["bn-translation-router/runs/v2_population/input.csv"])
    b.table("rq3/population_signals.parquet", ["bn-translation-router/runs/rq2_rq3_v3/population_signals.csv"])
    for model in ["gemma4-12b", "qwen3-8b"]:
        for method in ["pareto_tree", "random_forest"]:
            name = f"{model}_{method}_model_signals.joblib"
            b.copy(f"rq3/models/{name}", f"data/RQ3/router-experiments/router-interpretation-20261028/results/{name}")
    prompt = Path("router-experiments/prompt-input-router-20261105/results")
    b.table("rq3/prompt_only/predictions.parquet", [prompt / "predictions.csv"])
    b.copy("rq3/prompt_only/selected_on_validation.json", str(prompt / "selected_on_validation.json"))
    clean = Path("router-experiments/model-trials-router-20261101/results")
    b.table("rq3/cleaned/predictions.parquet", [clean / "predictions.csv"])
    b.table("rq3/cleaned/population_features.parquet", [clean / "population_features.csv"])
    b.copy("rq3/cleaned/selected_on_validation.json", str(clean / "selected_on_validation.json"))
    size = base / "training-size-20261103/results"
    b.table("rq3/training_size/learning_curves.parquet", [size / "learning_curves.csv"])
    b.table("rq3/training_size/selected_test_results.parquet", [size / "selected_test_results.csv"])
    b.copy("rq3/training_size/final_selection_validation.json", str(size / "final_selection_validation.json"))
    b.table("rq3/ablations/task_cutoffs.parquet", [base / "task-aware-cutoffs-20261101/results/comparisons.csv"])
    b.table("rq3/ablations/feature_families.parquet", ["data/RQ3/thesis-statistics/tables/14_feature_ablations.csv"])
    b.table("rq3/ablations/tree_controls.parquet", ["data/RQ3/thesis-statistics/tables/15_tree_controls.csv"])
    b.table("rq3/ablations/human_feature_router.parquet", [base / "human-feature-router-20261105/results/results.csv"])
    b.table("rq3/ablations/prompt_feature_ablation.parquet", [base / "prompt-feature-ablation-20261105/results/results.csv"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", default=Path(__file__).resolve().parents[1] / "public/data", type=Path)
    args = parser.parse_args()
    if args.target.exists():
        shutil.rmtree(args.target)
    args.target.mkdir(parents=True)
    bundle = Bundle(args.source.resolve(), args.target.resolve())
    rq1(bundle)
    rq2(bundle)
    rq3(bundle)
    bundle.write_manifest()
    total = sum(e["bytes"] for e in bundle.entries)
    print(f"{len(bundle.entries)} files, {total / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
