import json
import sys
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"

THESIS = [
    ("Table 4.3", "rq3_split", {"split": "Total"}, {"Train": 14064, "Validation": 4672, "Test": 4684}, 0),
    ("Table 5.1", "rq1_benchmarks", {"model": "gemma4-12b", "benchmark": "bnmmlu"}, {"rescues": 12439, "harms": 18356}, 0),
    ("Table 5.2", "rq1_benchmarks", {"model": "tiny-aya-fire", "benchmark": "belebele"}, {"dp": 40.11, "mtbp": 63.22, "oracle": 73.56}, .005),
    ("Table 5.6", "banglamath_agreement", {"model": "gemma4-12b"}, {"assessable_overlap": 46, "exact_agreement": 86.96, "cohen_kappa": .751}, .005),
    ("Table 5.6", "banglamath_agreement", {"model": "qwen3-8b"}, {"assessable_overlap": 40, "exact_agreement": 72.50, "cohen_kappa": .591}, .005),
    ("Table 5.6", "banglamath_agreement", {"model": "tiny-aya-fire"}, {"assessable_overlap": 22, "exact_agreement": 86.36, "cohen_kappa": .748}, .005),
    ("Figure 5.2", "rq1_categories", {"family": "World facts & current affairs"}, {"delta": 8.55}, .005),
    ("Figure 5.2", "rq1_categories", {"family": "Grammar & word formation"}, {"delta": -14.89}, .005),
    ("Table 5.7", "rq2_human", {"item": "Meaning preservation", "judgement": "preserved"}, {"Reviewer 1": 32, "Reviewer 2": 39}, 0),
    ("Table 5.7", "rq2_human", {"item": "Artifact found", "judgement": "Untranslated text"}, {"Reviewer 1": 24, "Reviewer 2": 23}, 0),
    ("Table 5.7", "rq2_human", {"item": "Harmless paraphrasing", "judgement": "Yes"}, {"Reviewer 1": 49, "Reviewer 2": 42}, 0),
    ("Figure 5.3", "rq2_interventions", {"model": "gemma4-12b", "variant": "drop_10"}, {"gain": -5.83, "lo": -8.40, "hi": -3.38}, .005),
    ("Figure 5.3", "rq2_interventions", {"model": "qwen3-8b", "variant": "drop_10"}, {"gain": -4.20, "lo": -6.78, "hi": -1.63}, .005),
    ("Figure 5.3", "rq2_interventions", {"model": "gemma4-12b", "variant": "drop_25"}, {"gain": -9.89, "lo": -13.01, "hi": -6.64}, .005),
    ("Figure 5.3", "rq2_interventions", {"model": "qwen3-8b", "variant": "drop_25"}, {"gain": -12.20, "lo": -15.45, "hi": -8.81, "harms": 127, "rescues": 37}, .005),
    ("Figure 5.3", "rq2_interventions", {"model": "gemma4-12b", "variant": "corrupt_number"}, {"n": 313}, 0),
    ("Section 5.3.2", "rq2_complexity", {"model": "gemma4-12b", "measurement": "Numbers in stem", "bucket": 1}, {"gain": -4.54, "lo": -7.89, "hi": -1.18}, .005),
    ("Section 5.3.2", "rq2_complexity", {"model": "gemma4-12b", "measurement": "Numbers in stem", "bucket": 0}, {"gain": -1.30}, .005),
    ("Section 5.3.2", "rq2_complexity", {"model": "gemma4-12b", "measurement": "Negation markers", "bucket": 1}, {"gain": -3.95}, .005),
    ("Section 5.3.2", "rq2_complexity", {"model": "gemma4-12b", "measurement": "Negation markers", "bucket": 0}, {"gain": -1.46}, .005),
    ("Section 5.3.4", "rq2_language_mix", {"model": "qwen3-8b", "variant": "source_stem"}, {"gain": -3.78}, .005),
    ("Section 5.3.4", "rq2_language_mix", {"model": "qwen3-8b", "variant": "source_options"}, {"gain": -4.60}, .005),
    ("Table 5.8", "rq3_reference_routers", {"model": "gemma4-12b", "method": "pareto_tree"}, {"after": 61.53, "gain": .83, "lo": .21, "hi": 1.43, "captured": 13.5, "to_mtbp": 23.0}, .05),
    ("Table 5.8", "rq3_reference_routers", {"model": "gemma4-12b", "method": "random_forest"}, {"after": 61.76, "gain": 1.07, "lo": .53, "hi": 1.58, "captured": 17.3, "to_mtbp": 4.9}, .05),
    ("Table 5.8", "rq3_reference_routers", {"model": "qwen3-8b", "method": "pareto_tree"}, {"after": 57.02, "gain": 3.14, "lo": 2.26, "hi": 3.97, "captured": 37.5, "to_mtbp": 41.5}, .05),
    ("Table 5.8", "rq3_reference_routers", {"model": "qwen3-8b", "method": "random_forest"}, {"after": 57.05, "gain": 3.16, "lo": 2.35, "hi": 3.97, "captured": 37.8, "to_mtbp": 12.7}, .05),
    ("Table 5.8", "rq3_reference_routers", {"model": "gemma4-12b", "method": "pareto_tree"}, {"before": 60.70, "mtbp": 59.56, "oracle": 66.87}, .005),
    ("Table 5.8", "rq3_reference_routers", {"model": "qwen3-8b", "method": "pareto_tree"}, {"before": 53.89, "mtbp": 54.16, "oracle": 62.25}, .005),
    ("Table 5.9", "rq3_per_benchmark", {"model": "qwen3-8b", "benchmark": "bennumeval"}, {"n": 93, "dp": 69.89, "tree": 81.72, "forest": 81.72, "oracle": 87.10}, .005),
    ("Table 5.9", "rq3_per_benchmark", {"model": "gemma4-12b", "benchmark": "bluck"}, {"dp": 54.18, "tree": 53.75, "forest": 54.60}, .005),
    ("Section 5.4.5", "rq3_prompt_only", {"model": "gemma4-12b", "regime": "bn_only", "method": "random_forest"}, {"gain": .47, "lo": -.09, "hi": .98}, .005),
    ("Section 5.4.5", "rq3_prompt_only", {"model": "qwen3-8b", "regime": "bn_only", "method": "random_forest"}, {"gain": .68, "lo": .04, "hi": 1.39}, .005),
    ("Section 5.4.5", "rq3_prompt_only", {"model": "gemma4-12b", "regime": "bn_en", "method": "random_forest"}, {"gain": .26, "lo": -.30, "hi": .81}, .005),
    ("Section 5.4.5", "rq3_prompt_only", {"model": "qwen3-8b", "regime": "bn_en", "method": "random_forest"}, {"gain": .13, "lo": -.28, "hi": .56}, .005),
    ("Section 5.4.6", "rq3_cleaned", {"model": "gemma4-12b", "method": "pareto_tree"}, {"n": 1544, "gain": 2.40}, .005),
    ("Section 5.4.6", "rq3_cleaned", {"model": "qwen3-8b", "method": "pareto_tree"}, {"gain": 5.76}, .005),
    ("Section 5.4.4", "rq3_training_selected", {"model": "gemma4-12b", "benchmark": "all"}, {"gain_pp": .90}, .005),
    ("Section 5.4.4", "rq3_training_selected", {"model": "qwen3-8b", "benchmark": "all"}, {"gain_pp": 3.13}, .005),
    ("Table A.1", "appendix_cleaned_rq1", {"model": "claude-haiku-4.5", "benchmark": "bnmmlu"}, {"n": 6989}, 0),
]

SUMMARY = [
    ("Section 5.3.2", ["rq2_roundtrip", "sample"], 3000), ("Section 5.3.2", ["rq2_roundtrip", "generated"], 2999),
    ("Section 5.3.2", ["rq2_roundtrip", "usable"], 2070), ("Table 5.7", ["rq2_meaning_agreement"], 68.0),
    ("Section 5.4.2", ["rq3_routed", "gemma4-12b", "routed"], 1030), ("Section 5.4.2", ["rq3_routed", "gemma4-12b", "rescues"], 125),
    ("Section 5.4.2", ["rq3_routed", "gemma4-12b", "harms"], 111), ("Section 5.4.2", ["rq3_routed", "qwen3-8b", "routed"], 1963),
    ("Section 5.4.2", ["rq3_routed", "qwen3-8b", "rescues"], 268), ("Section 5.4.2", ["rq3_routed", "qwen3-8b", "harms"], 139),
]


def main():
    tables, failures, checked = {}, [], 0
    for source, name, where, expected, tolerance in THESIS:
        if name not in tables:
            tables[name] = pd.read_csv(RESULTS / "tables" / f"{name}.csv")
        frame = tables[name]
        if name == "rq3_split":
            frame = frame.set_index(frame.columns[0]).loc[[where["split"]]]
        else:
            for column, value in where.items():
                frame = frame[frame[column].astype(str) == str(value)]
        if len(frame) != 1:
            failures.append((source, name, where, "row not found"))
            continue
        row = frame.iloc[0]
        for column, value in expected.items():
            checked += 1
            if abs(float(row[column]) - value) > tolerance + 1e-9:
                failures.append((source, name, where, column, float(row[column]), value))
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    for source, path, value in SUMMARY:
        checked += 1
        found = summary
        for part in path:
            found = found[part]
        if abs(float(found) - value) > 1e-6:
            failures.append((source, path, found, value))
    for name in ["rq3_saved_router_check"]:
        check = pd.read_csv(RESULTS / "tables" / f"{name}.csv").dropna(subset=["matches_stored_routes"])
        checked += 1
        if not check.matches_stored_routes.astype(bool).all():
            failures.append(("Saved routers", "stored test routes differ"))
    for failure in failures:
        print("MISMATCH", failure)
    print(f"{checked - len(failures)}/{checked} thesis values reproduced")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
