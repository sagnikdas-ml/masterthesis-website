import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "thesis"

from thesis import banglamath, data, figures, rq1, rq2, rq3


def compute():
    results = {}
    results["rq1_benchmarks"] = rq1.benchmark_table("full")
    summary, per_model, audit = rq1.category_table()
    results["rq1_categories"] = summary.reset_index()
    results["rq1_categories_per_model"] = per_model.reset_index()
    results["rq1_category_audit"] = audit
    results["banglamath_agreement"] = banglamath.agreement()
    results["banglamath_accuracy"] = banglamath.accuracy()
    results["banglamath_preferences"] = banglamath.preference_counts().reset_index()
    human, meaning_agreement, composition = rq2.human_table()
    results["rq2_human"] = human.reset_index()
    results["rq2_interventions"] = rq2.interventions()
    results["rq2_language_mix"] = rq2.language_mix()
    results["rq2_complexity"] = rq2.complexity()
    results["rq2_artifact_types"] = rq2.artifact_types()
    results["rq2_automatic_patterns"] = rq2.automatic_patterns()
    results["rq2_roundtrip_meaning"] = rq2.roundtrip_meaning().reset_index()
    results["rq3_split"] = rq3.split_table().reset_index()
    results["rq3_reference_routers"] = rq3.reference_routers()
    results["rq3_per_benchmark"] = rq3.per_benchmark()
    results["rq3_saved_router_check"] = rq3.check_saved_routers()
    leaves = [rq3.tree_leaves(m).assign(model=m) for m in rq3.MODELS]
    results["rq3_tree_leaves"] = pd.concat(leaves, ignore_index=True)
    results["rq3_prompt_only"] = rq3.prompt_only()
    results["rq3_cleaned"] = rq3.cleaned()
    curves, selected = rq3.training_size()
    results["rq3_training_curves"] = curves
    results["rq3_training_selected"] = selected
    results["rq3_task_cutoffs"] = rq3.task_cutoffs()
    results["rq3_feature_families"] = rq3.feature_families()
    results["rq3_tree_controls"] = rq3.tree_controls()
    results["rq3_human_feature_router"] = rq3.human_feature_router()
    results["rq3_prompt_feature_ablation"] = rq3.prompt_feature_ablation()
    results["appendix_cleaned_rq1"] = rq1.benchmark_table("cleaned", with_statistics=False)
    extra = {"rq2_meaning_agreement": meaning_agreement, "rq2_human_composition": composition,
             "rq2_roundtrip": rq2.roundtrip(),
             "rq2_clean_translation_items": rq2.clean_translation_count(),
             "rq3_routed": {m: rq3.routed_summary(m) for m in rq3.MODELS},
             "rq3_agreement_reliability": rq3.agreement_reliability("qwen3-8b"),
             "rq3_tree_rules": {m: rq3.tree_text(m) for m in rq3.MODELS}}
    return results, extra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    if not args.skip_checksums:
        print(f"verified {data.verify()} data files")
    tables, extra = compute()
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(args.out / "tables" / f"{name}.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(extra, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if not args.skip_figures:
        (args.out / "figures").mkdir(exist_ok=True)
        for name, build in figures.ALL.items():
            figure = build()
            figure.savefig(args.out / "figures" / f"{name}.png", dpi=160, bbox_inches="tight", metadata={"Software": None})
            figure.savefig(args.out / "figures" / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
            plt.close(figure)
    print(f"wrote {len(tables)} tables to {args.out}")


if __name__ == "__main__":
    main()
