import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "reproduce/experiment_results_fulldata.ipynb"


def md(text):
    return nbformat.v4.new_markdown_cell(text.strip())


def code(text):
    return nbformat.v4.new_code_cell(text.strip())


CELLS = [
    md("""
# Machine translation as a routing option for Bengali LLM inference: reproduction notebook

Every number, table and figure below is computed when the notebook runs, from the released data in `data/`
(download with `python fetch_data.py`). Nothing here trains a model, translates text or calls a language model;
those steps are in `pipeline/` and need a GPU (or the Sarvam / Anthropic APIs).

Terminology: **DP** is direct prompting in Bengali, **MTBP** is machine-translation-based prompting (Bengali → English
with Sarvam Translate, then the same model answers in English), and the **oracle** picks whichever of the two is correct.
The test split was inspected during earlier development, so all router test results are exploratory.
"""),
    code("""
import json
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from thesis import banglamath, data, figures, rq1, rq2, rq3
from thesis.stats import ci_text, p_text

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)
print(f"{data.verify()} data files verified against manifest.json in {data.data_dir()}")
"""),
    md("""
## RQ1: Does translating a modest/low resource language like Bengali into English during inference improve quality of output or reasoning?

### Section 5.1, Tables 5.1–5.4: DP, MTBP and oracle on the full benchmarks

Valid pairs exclude rows with a translation, DP or MTBP error. Confidence intervals use 5,000 paired bootstrap draws over
source-prompt clusters (seed 20261101); p-values are exact McNemar tests on one item per source, Holm-adjusted across
the 15 model × benchmark combinations. Claude Haiku 4.5 on full BnMMLU was not run.
"""),
    code("""
rq1_table = rq1.benchmark_table("full")
view = rq1_table.assign(
    Model=rq1_table.model.map(rq1.MODELS), Benchmark=rq1_table.benchmark.map(rq1.BENCHMARKS),
    **{"MTBP−DP [95% CI]": [ci_text(g, l, h) for g, l, h in zip(rq1_table.mtbp_minus_dp, rq1_table.ci_low, rq1_table.ci_high)],
       "Holm p": rq1_table.p_holm.map(p_text)})
display(view[["Benchmark", "Model", "n", "dp", "mtbp", "oracle", "available_gain", "rescues", "harms",
              "MTBP−DP [95% CI]", "Holm p", "excluded"]].sort_values(["Benchmark", "Model"]).round(2))
display(Markdown(f"Holm-significant MTBP−DP differences: **{int(rq1_table.significant.sum())} of {len(rq1_table)}**; "
                 "not significant: " + ", ".join(f"{rq1.MODELS[m]}–{rq1.BENCHMARKS[b]}" for m, b in
                 rq1_table.loc[~rq1_table.significant, ["model", "benchmark"]].itertuples(index=False))))
"""),
    md("### Figure 5.1: accuracy of DP, MTBP and the oracle"),
    code("figures.oracle_vs_dp(rq1_table);"),
    md("""
### B5 BanglaMATH (Tables 5.5 and 5.6)

BanglaMATH answers are free text and were judged by two annotators in a blinded survey (Model A/B/C mapping in
`thesis/banglamath.py`). The released survey contains the pairwise DP-vs-MTBP judgements; agreement (Table 5.6) is computed
on items both annotators could assess. The per-response correctness percentages of Table 5.5 are not part of the
released survey export and are therefore not recomputed here.
"""),
    code("""
display(banglamath.agreement().round(3))
display(banglamath.preference_counts())
"""),
    md("""
### Section 5.2, Table 4.2 and Figure 5.2: harmonised prompt categories

Each benchmark item is mapped to one of 25 harmonised categories (rules in `thesis/rq1.py`). The balanced difference
averages MTBP−DP first per benchmark within a model, then across models. Categories are ranked only with at least 100
distinct valid items and at least three models; *Mixed Bengali language* and *Unlabelled subject* are not ranked.
"""),
    code("""
category_summary, category_per_model, category_audit = rq1.category_table()
display(category_summary[["distinct_items_all_rows", "distinct_items_valid", "benchmarks", "models", "dp", "mt", "delta",
                          "models_favour_mtbp", "models_favour_dp", "eligible"]].round(2))
display(Markdown(f"Eligible categories: **{int(category_summary.eligible.sum())}**; positive balanced difference in "
                 f"**{int((category_summary.eligible & category_summary.delta.gt(0)).sum())}**, negative in "
                 f"**{int((category_summary.eligible & category_summary.delta.lt(0)).sum())}**."))
"""),
    code("figures.categories(category_summary, category_per_model);"),
    md("""
## RQ2: How much do translation errors affect the quality of final output, when the prompt is routed via Machine Translation (MT) pipeline?

### Section 5.3.1, Table 5.7: human evaluation of 50 translated prompts

Reviewer 1 is the primary reference; Reviewer 2 is shown for sensitivity. Artifact tags may co-occur, so tag counts can
exceed the number of prompts.
"""),
    code("""
human, meaning_agreement, composition = rq2.human_table()
display(human)
display(Markdown(f"Exact agreement on meaning preservation: **{meaning_agreement:.0f}%**. Sample composition: {composition}."))
"""),
    md("""
### Section 5.3.2: automatic checks, surface complexity and round-trip translation

Clean translations have at most 5% Bengali script in both stem and options (training split). Complexity bins are
derived from the training split and evaluated on validation (item-cluster bootstrap, seed 20261029); these are
associations, not causal effects.
"""),
    code("""
display(Markdown("Clean-translation training items (eligible pool for the language-mix tests): " + ", ".join(
    f"{rq3.MODELS[m]} {data.load_json(f'rq2/language_mix/{m}_protocol.json')['eligible_items']:,}" for m in rq2.MODELS)))
complexity = rq2.complexity_extremes()
display(complexity[["model", "measurement", "bin", "n", "before", "after", "gain", "lo", "hi", "rescues", "harms"]].round(2))
roundtrip = rq2.roundtrip()
display(Markdown(f"Round trip: {roundtrip['sample']:,} sampled prompts, {roundtrip['generated']:,} back-translations generated, "
                 f"{roundtrip['not_bengali']:,} not predominantly Bengali, {roundtrip['empty_stems']:,} with empty stems, "
                 f"**{roundtrip['usable']:,} usable** for lexical comparison."))
"""),
    md("""
### Section 5.3.3, Figure 5.3: controlled artifact experiments

750 clean training prompts were edited one way at a time; the effect is edited MTBP minus original MTBP on the same
items (Equation 4.3). Two instruction-language controls complete the Holm family of 18 comparisons.
"""),
    code("""
interventions = rq2.interventions()
display(interventions[["model", "label", "n", "before", "after", "gain", "lo", "hi", "rescues", "harms", "p_holm"]].round(3))
"""),
    code("figures.interventions(interventions);"),
    md("""
### Language-mix interventions (review-driven)

Restoring the Bengali question stem or Bengali options inside an otherwise English MTBP prompt (2,000-draw item
bootstrap, seed 20261103).
"""),
    code("display(rq2.language_mix()[['model', 'label', 'n', 'before', 'after', 'gain', 'lo', 'hi', 'rescues', 'harms']].round(2))"),
    md("""
## RQ3: How can we develop a router which can automatically choose between Direct Prompting (DP) and Machine-Translation Based Prompting (MTBP) inference based on the input prompt?

### Table 4.3: source-disjoint router population (identical for both models)
"""),
    code("display(rq3.split_table())"),
    md("""
### Section 5.4.1, Table 5.8 and Figure 5.4: reference routers

Captured gain is router gain divided by the oracle's available gain (Equation 4.6). Holm adjustment over the 4 primary
router comparisons. The saved router files are re-applied to the released features to confirm that they reproduce
the stored test routes.
"""),
    code("""
routers = rq3.reference_routers()
display(routers.assign(Router=routers.method.map(rq3.ROUTERS), Model=routers.model.map(rq3.MODELS),
                       **{"Gain [95% CI]": [ci_text(g, l, h) for g, l, h in zip(routers.gain, routers.lo, routers.hi)],
                          "Holm p": routers.p_holm.map(p_text)})
        [["Model", "Router", "n", "before", "mtbp", "after", "oracle", "Gain [95% CI]", "captured", "to_mtbp", "Holm p"]].round(2))
display(rq3.check_saved_routers().round(3))
"""),
    code("figures.routers(routers);"),
    md("### Section 5.4.2, Figure 5.5: the selected decision trees and their validation behaviour"),
    code("""
for model in rq3.MODELS:
    summary = rq3.routed_summary(model)
    print(rq3.MODELS[model])
    print(rq3.tree_text(model))
    display(rq3.tree_leaves(model).round(2))
    display(Markdown(f"Validation: **{summary['routed']:,}** prompts routed to MTBP, {summary['rescues']} rescues, "
                     f"{summary['harms']} harms (net {summary['net']:+d})."))
reliability = rq3.agreement_reliability("qwen3-8b")
display(Markdown(f"Validation prompts where Qwen3 8B and Gemma 4 12B agree under DP (n = {reliability['n']:,}): DP correct "
                 f"{reliability['dp']:.1f}%, MTBP correct {reliability['mtbp']:.1f}% (Qwen3 8B)."))
"""),
    code("figures.trees();"),
    md("### Section 5.4.3, Table 5.9: results per benchmark"),
    code("display(rq3.per_benchmark().round(2))"),
    md("""
### Section 5.4.4: additional features and controls

Each comparison uses its matched reference. Feature-family and tree-control tables are read from the saved
statistics of those experiments.
"""),
    code("""
display(rq3.feature_families())
display(rq3.tree_controls())
display(rq3.human_feature_router().round(2))
display(rq3.task_cutoffs()[["model", "router", "before_arm", "after_arm", "n", "before", "after", "gain", "lo", "hi", "p_holm"]].round(3))
"""),
    code("""
curves, selected = rq3.training_size()
overall = curves[curves.benchmark.eq("all") & curves.split.eq("test")]
display(overall.pivot_table(index=["model", "method", "arm"], columns="fraction", values="gain_pp").round(2))
display(selected[selected.benchmark.eq("all")][["model", "method", "arm", "fraction", "validation_accuracy", "test_accuracy", "DP", "gain_pp", "ci_low", "ci_high"]].round(2))
"""),
    md("""
### Section 5.4.5: prompt-only routers (BN-only and BN+EN reported separately)

Intervals: 2,000 source-cluster bootstrap draws (seed 17). The validation-selected method per model and regime is flagged.
"""),
    code("""
display(rq3.prompt_only().round(2))
display(rq3.prompt_feature_ablation().round(2))
"""),
    md("### Section 5.4.6: cleaned historical sample (validation-selected arm per router)"),
    code("display(rq3.cleaned()[['model', 'method', 'arm', 'n', 'before', 'after', 'gain', 'lo', 'hi', 'rescues', 'harms', 'p_holm']].round(2))"),
    md("""
## Appendix A.1: cleaned-sample RQ1 results

This is the historical cleaned sample (pipeline-validated translations), a different population from the full data
above; the two must not be mixed.
"""),
    code("""
cleaned_rq1 = rq1.benchmark_table("cleaned", with_statistics=False)
full_rq1 = rq1_table[["model", "benchmark", "n", "dp", "mtbp", "oracle", "available_gain"]].assign(data="F")
both = pd.concat([full_rq1, cleaned_rq1[["model", "benchmark", "n", "dp", "mtbp", "oracle", "available_gain"]].assign(data="C")])
display(both.sort_values(["model", "benchmark", "data"], ascending=[True, True, False]).round(2))
"""),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-execute", action="store_true")
    args = parser.parse_args()
    notebook = nbformat.v4.new_notebook(cells=CELLS)
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not args.no_execute:
        NotebookClient(notebook, timeout=1200, kernel_name="python3",
                       resources={"metadata": {"path": str(TARGET.parent)}}).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, TARGET)
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
