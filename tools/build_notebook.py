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
# Evaluating Machine Translation to English for Bengali NLP with Large Language Models: reproduction notebook

Every number, table and figure below is computed when the notebook runs, from the released data in `data/`
(download with `python fetch_data.py`). Nothing here trains a model, translates text or calls a language model;
those steps are in `pipeline/` and need a GPU (or the Sarvam / Anthropic APIs).

Terminology: **DP** is direct prompting in Bengali, **MTBP** is machine-translation based prompting (Bengali → English
with Sarvam Translate, then the same model answers in English), and the **oracle** picks whichever of the two is correct.
Section, table and figure numbers follow the thesis. The test split was inspected during earlier development, so all
router test results are exploratory.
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
print(f"{data.verify()} data files verified against manifest.json")
"""),
    md("""
## RQ1: Does translating a low-resource language like Bengali into English during inference improve the accuracy of the final answer?

### Section 5.1, Table 5.1 and Table A.4: DP, MTBP and oracle on the full benchmarks

Valid pairs exclude rows with a translation, DP or MTBP error. Confidence intervals use 5,000 paired bootstrap draws over
source-prompt clusters (seed 20261101); p-values are exact McNemar tests on one item per source, Holm-adjusted across
the 15 model × benchmark combinations. Claude Haiku 4.5 was not run on the full BnMMLU.
"""),
    code("""
rq1_table = rq1.benchmark_table("full")
view = rq1_table.assign(
    Model=rq1_table.model.map(rq1.MODELS), Benchmark=rq1_table.benchmark.map(rq1.BENCHMARKS),
    **{"MTBP−DP [95% CI]": [ci_text(g, l, h) for g, l, h in zip(rq1_table.mtbp_minus_dp, rq1_table.ci_low, rq1_table.ci_high)],
       "Holm p": rq1_table.p_holm.map(p_text)})
display(view[["Model", "Benchmark", "n", "dp", "mtbp", "MTBP−DP [95% CI]", "rescues", "harms", "oracle", "available_gain",
              "Holm p", "excluded"]].round(2))
display(Markdown(f"Oracle gain over DP ranges from **{rq1_table.available_gain.min():+.2f}** to "
                 f"**{rq1_table.available_gain.max():+.2f} pp**. Holm-significant MTBP−DP differences: "
                 f"**{int(rq1_table.significant.sum())} of {len(rq1_table)}**; not significant: " + ", ".join(
                     f"{rq1.MODELS[m]}–{rq1.BENCHMARKS[b]}" for m, b in
                     rq1_table.loc[~rq1_table.significant, ["model", "benchmark"]].itertuples(index=False))))
"""),
    md("### Figure 5.1: DP accuracy and oracle gain per benchmark and model. Claude Haiku 4.5 was not run on the full BnMMLU."),
    code("figures.oracle_vs_dp(rq1_table);"),
    md("""
### Table 5.2: BanglaMATH accuracy and annotator agreement

BanglaMATH is evaluated on 50 sampled problems per model. Its free-text answers were judged by two annotators in a blinded
survey (the Model A/B/C mapping is in `thesis/banglamath.py`). The DP / MTBP / oracle accuracies of Table 5.2 are derived
from the released annotator judgments (better or tied = correct; oracle = assessable share), averaged over two annotators,
and recomputed below. A tie counts as correct and cannot assess as incorrect for both strategies, so these accuracies are
only approximate and not directly comparable with the other benchmarks.
The accuracy of a strategy is the share of judgments in which its answer was better or tied, and the oracle is the
share of judgments that are not "cannot assess", both averaged over the two annotators, who verified the answers themselves
because some reference answers of the benchmark were found to be wrong during the review. The 50 problems were sampled with a fixed seed from items whose
translation contains no Bengali characters, and generation used at most 512 new tokens with an instruction to answer in
Bengali. The released survey export contains the pairwise DP-vs-MTBP judgments, from which the agreement columns of Table 5.2
are recomputed on the answers both annotators could assess.
"""),
    code("""
display(banglamath.accuracy().round(3))
display(banglamath.agreement().round(3))
display(banglamath.preference_counts())
"""),
    md("""
### Section 5.2, Figure 5.2 and Table A.5: harmonized prompt categories

Each benchmark item is mapped to one of 25 harmonized categories (rules in `thesis/rq1.py`). The balanced difference
averages MTBP−DP first per benchmark within a model, then across models. Categories are ranked only with at least 100
distinct valid items and at least three models; *Mixed Bengali language* and *Unlabeled subject* are not ranked.
"""),
    code("""
category_summary, category_per_model, category_audit = rq1.category_table()
display(category_summary[["distinct_items_all_rows", "distinct_items_valid", "benchmarks", "models", "dp", "mt", "delta",
                          "models_favor_mtbp", "models_favor_dp", "eligible"]].round(2))
eligible = category_summary.eligible
favor = {m: f"{int((category_per_model.loc[eligible, m] > 0).sum())} of {int(category_per_model.loc[eligible, m].notna().sum())}"
          for m in category_per_model.columns}
display(Markdown(f"Eligible categories: **{int(eligible.sum())}**; positive balanced difference in "
                 f"**{int((eligible & category_summary.delta.gt(0)).sum())}**, negative in "
                 f"**{int((eligible & category_summary.delta.lt(0)).sum())}**. MTBP better per model: " +
                 ", ".join(f"{rq1.MODELS[m]} {v}" for m, v in favor.items()) + "."))
display(category_per_model.loc[category_summary.sort_values("delta", ascending=False).index].round(2))
"""),
    code("figures.categories(category_summary, category_per_model);"),
    md("""
## RQ2: How much do translation errors affect the quality of the final output when the prompt is routed via a Machine Translation (MT) pipeline?

### Section 5.3.1, Table 5.3 and Figure 5.3: human evaluation of 50 translated prompts

Annotator 1 is the primary reference; Annotator 2 is shown for sensitivity. Artifact tags may co-occur.
"""),
    code("""
human, meaning_agreement, composition = rq2.human_table()
display(human)
display(Markdown(f"Exact agreement on meaning preservation: **{meaning_agreement:.0f}%**. Sample composition: {composition}."))
"""),
    code("figures.artifacts();"),
    md("""
### Section 5.3.2, Figure 5.4: automatic checks on the test prompts

A translation is clean when less than 5% of the characters of both the question stem and the options are Bengali
(training split). The automatic patterns compare the Bengali source with its translation on the 4,684 test prompts and
report how often MTBP fails on prompts that DP answers correctly (Wilson 95% intervals). These are associations, not
causal effects.
"""),
    code("""
clean = rq2.clean_translation_count()
display(Markdown(f"Clean-translation training prompts: **{clean['total']:,}** (" +
                 ", ".join(f"{rq1.BENCHMARKS[b]} {n:,}" for b, n in clean.items() if b != "total") + ")."))
patterns = rq2.automatic_patterns()
display(patterns.assign(Model=patterns.model.map(rq3.MODELS))
        [["pattern", "Model", "present", "n", "dp_correct", "mtbp_fails", "fail_rate", "lo", "hi"]].round(2))
"""),
    code("figures.patterns(patterns);"),
    md("""
### Section 5.3.2 and Figure 6.3: round-trip translation (Figure 6.3 is now in Chapter 6, Discussion)

Round trips translate the English MTBP prompt back to Bengali. Usable round trips are generated, have a non-empty stem
and are predominantly Bengali. Round-trip similarity does not separate faithful from unfaithful translations, as even
translations judged as changed often come back as preserved (Figure 6.3: round-trip meaning for each forward-translation
judgment of Annotator 1).
"""),
    code("""
roundtrip = rq2.roundtrip()
display(Markdown(f"Round trip: {roundtrip['sample']:,} sampled prompts, {roundtrip['generated']:,} back-translations generated, "
                 f"{roundtrip['not_bengali']:,} not predominantly Bengali, {roundtrip['empty_stems']:,} with empty stems, "
                 f"**{roundtrip['usable']:,} usable**."))
display(rq2.roundtrip_meaning())
"""),
    code("figures.roundtrip();"),
    md("""
### Section 5.3.3, Figure 5.5: controlled translation errors

750 clean training prompts were edited one way at a time; the effect is edited MTBP minus original MTBP on the same
items (Equation 4.3). Two instruction-language controls complete the Holm family of 18 comparisons. Restoring the
Bengali stem or options is evaluated on the clean pool (2,000-draw item bootstrap, seed 20261103).
"""),
    code("""
interventions = rq2.interventions()
display(interventions[["model", "label", "n", "before", "after", "gain", "lo", "hi", "rescues", "harms", "p_holm"]].round(3))
display(rq2.language_mix().query("benchmark == 'ALL'")[["model", "label", "n", "before", "after", "gain", "lo", "hi", "rescues", "harms"]].round(2))
"""),
    code("figures.interventions(interventions);"),
    md("""
## RQ3: How can we develop a router which can automatically choose between Direct Prompting (DP) and Machine Translation-Based Prompting (MTBP) inference for each prompt?

### Table 4.3: source-disjoint router population (identical for both models)
"""),
    code("display(rq3.split_table())"),
    md("""
### Section 5.4.1, Figure 5.6 and Table 6.2: reference routers (Table 6.2 is now in Chapter 6, Discussion)

Captured gain is router gain divided by the oracle's available gain (Equation 4.4). Outcome changed is the share of test
prompts routed to MTBP on which exactly one of DP and MTBP is correct. The random forest routes to MTBP only when the DP
and MTBP answers of the target model differ; the decision tree has no such condition. Holm adjustment over the 4 primary
router comparisons. The saved router files are re-applied to the released features to confirm that they reproduce
the stored test routes.
"""),
    code("""
routers = rq3.reference_routers()
display(routers.assign(Router=routers.method.map(rq3.ROUTERS), Model=routers.model.map(rq3.MODELS),
                       **{"Gain [95% CI]": [ci_text(g, l, h) for g, l, h in zip(routers.gain, routers.lo, routers.hi)],
                          "Holm p": routers.p_holm.map(p_text)})
        [["Model", "Router", "n", "before", "mtbp", "after", "oracle", "Gain [95% CI]", "captured", "to_mtbp", "outcome_changed", "Holm p"]].round(2))
display(rq3.check_saved_routers().round(3))
"""),
    code("figures.routers(routers);"),
    md("### Table A.6: the selected decision trees and their leaves on the validation set (the tree diagrams are supplementary, not a thesis figure)"),
    code("""
for model in rq3.MODELS:
    summary = rq3.routed_summary(model)
    print(rq3.MODELS[model])
    print(rq3.tree_text(model))
    display(rq3.tree_leaves(model).round(2))
    display(Markdown(f"Validation: **{summary['routed']:,}** prompts routed to MTBP, {summary['rescues']} rescues, "
                     f"{summary['harms']} harms (net {summary['net']:+d})."))
"""),
    code("figures.trees();"),
    md("### Section 5.4.2, Figure 5.7 and Table 6.3: results per benchmark (the Qwen3 8B rows are the data of Figure 5.7; Table 6.3 is now in Chapter 6, Discussion)"),
    code("display(rq3.per_benchmark().round(2))"),
    md("""
### Section 5.4.3, Table 5.5 and Table A.7: ablations, controls and prompt-only routers

Each comparison uses its matched reference. Feature-family and tree-control tables are read from the saved statistics
of those experiments. Prompt-only routers are reported separately for Bengali-only (BN-only) and Bengali+English
(BN+EN) inputs; intervals use 2,000 source-cluster bootstrap draws (seed 17), and the validation-selected method per
model and regime is flagged.
"""),
    code("""
display(rq3.feature_families())
display(rq3.tree_controls())
display(rq3.task_cutoffs()[["model", "router", "before_arm", "after_arm", "n", "before", "after", "gain", "lo", "hi", "p_holm"]].round(3))
display(rq3.prompt_only().round(2))
"""),
    md("Historical cleaned sample (a different population; validation-selected arm per router):"),
    code("display(rq3.cleaned()[['model', 'method', 'arm', 'n', 'before', 'after', 'gain', 'lo', 'hi', 'rescues', 'harms', 'p_holm']].round(2))"),
    md("""
## Appendix A.1, Table A.1: comparative benchmark results on cleaned data

F is the full data, C the historical cleaned sample (pipeline-validated translations); the two are different
populations and must not be mixed.
"""),
    code("""
cleaned_rq1 = rq1.benchmark_table("cleaned", with_statistics=False)
full_rq1 = rq1_table[["model", "benchmark", "n", "dp", "mtbp", "oracle", "available_gain"]].assign(data="F")
both = pd.concat([full_rq1, cleaned_rq1[["model", "benchmark", "n", "dp", "mtbp", "oracle", "available_gain"]].assign(data="C")])
display(both.sort_values(["model", "benchmark", "data"], ascending=[True, True, False]).round(2))
"""),
    md("""
## Supplementary analyses

These completed analyses are released with the data but are not reported in the thesis text: surface-complexity
bins (training-split cut points, validation evaluation, item-cluster bootstrap with seed 20261029), router training-set
size, routers with human-review features, and the matched BN-only versus BN+EN prompt-feature ablation.
"""),
    code("""
display(rq2.complexity_extremes()[["model", "measurement", "bin", "n", "before", "after", "gain", "lo", "hi"]].round(2))
curves, selected = rq3.training_size()
display(selected[selected.benchmark.eq("all")][["model", "method", "arm", "fraction", "validation_accuracy", "test_accuracy", "DP", "gain_pp", "ci_low", "ci_high"]].round(2))
display(rq3.human_feature_router().round(2))
display(rq3.prompt_feature_ablation().round(2))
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
