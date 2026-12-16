import base64
import datetime
import html
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import nbformat
import pandas as pd
from nbconvert import HTMLExporter
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parents[1]
REPRODUCE = ROOT / "reproduce"
RESULTS = REPRODUCE / "results"
PUBLIC = ROOT / "public"
sys.path.insert(0, str(REPRODUCE))

from thesis import rq1, rq3
import verify

MODELS = {"gemma4-12b": "Gemma 4 12B", "qwen3-8b": "Qwen3 8B", "tiny-aya-fire": "Tiny Aya Fire",
          "claude-haiku-4.5": "Claude Haiku 4.5"}
BENCHMARKS = {"bnmmlu": "BnMMLU", "bluck": "BLUCK", "bennumeval": "BenNumEval", "belebele": "Belebele"}
ROUTERS = {"pareto_tree": "Decision tree", "random_forest": "Random forest"}
COLORS = {"DP": "var(--dp)", "MTBP": "var(--mt)", "Oracle": "var(--oracle)", "Decision tree": "var(--tree)",
          "Random forest": "var(--forest)"}
FEATURES = {"conf_d": "DP confidence", "conf_m": "MTBP confidence", "o_agree_mt": "Gemma and Qwen agree under MTBP",
            "o_agree_dp": "Gemma and Qwen agree under DP"}
CODE_EXCLUDE = {"data", "results", "__pycache__", ".ipynb_checkpoints"}
TITLE = "Evaluating Machine Translation to English for Bengali NLP with Large Language Models"
SITE = "https://masterthesis.sagnikdas.com/"
HOME = "https://sagnikdas.com/"
AUTHOR = "Sagnik Das"
PAGE_TITLE = "Bengali → English Machine Translation for LLMs: Direct vs. Translated Prompting and Routing · Sagnik Das"
DESCRIPTION = ("Master's thesis on Bengali NLP with large language models: when machine translation to English helps, how translation "
               "errors affect answers, and interpretable routers that choose between direct and translated prompting. "
               "Code, data and an executed notebook reproduce every result.")
KEYWORDS = ["Bengali", "Bangla", "machine translation", "large language models", "LLM", "low-resource languages",
            "multilingual NLP", "translate-test", "prompt routing", "BnMMLU", "Belebele", "BanglaMATH", "reproducibility"]
RQ = {
    "rq1": "Does translating a low-resource language like Bengali into English during inference improve the accuracy of "
           "the final answer?",
    "rq2": "How much do translation errors affect the quality of the final output when the prompt is routed via a Machine "
           "Translation (MT) pipeline?",
    "rq3": "How can we develop a router which can automatically choose between Direct Prompting (DP) and "
           "Machine Translation-Based Prompting (MTBP) inference for each prompt?",
}


def table(name):
    return pd.read_csv(RESULTS / "tables" / f"{name}.csv")


def summary():
    return json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))


def esc(value):
    return html.escape(str(value))


def signed(value, digits=2):
    return f"{value:+.{digits}f}".replace("-", "−")


def ci(g, lo, hi):
    return f"{signed(g)} [{signed(lo)}, {signed(hi)}]"


def p(value):
    return "n/a" if pd.isna(value) else "&lt;0.001" if value < .001 else f"{value:.3f}"


def render(frame, numeric=()):
    head = "".join(f"<th>{esc(c)}</th>" for c in frame.columns)
    rows = []
    for record in frame.itertuples(index=False):
        cells = []
        for column, value in zip(frame.columns, record):
            text = value if isinstance(value, str) and value.startswith("&") else esc(value)
            cls = ' class="num"' if column in numeric or isinstance(value, (int, float)) else ""
            cells.append(f"<td{cls}>{text}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def details(label, content):
    return f'<details class="more"><summary>{label}</summary>{content}</details>'


def source(call, files):
    names = " ".join(f"<code>{esc(f)}</code>" for f in files)
    return f'<p class="source"><span>Computed by</span> <code>{esc(call)}</code> <span>from</span> {names}</p>'


def thesis_figure(name, label, caption, origin="Thesis"):
    return (f'<figure class="paper"><a href="figures/{name}.svg" target="_blank" rel="noopener" title="Open vector figure">'
            f'<img src="figures/{name}.png" alt="{esc(caption)}"></a>'
            f'<figcaption><span class="tag">{esc(origin)} · {esc(label)}</span>{esc(caption)}'
            f'<span class="zoom">Click to open SVG</span></figcaption></figure>')


def chips(items):
    return '<div class="chips">' + "".join(
        f'<div class="chip"><span class="chip-label">{esc(a)}</span><span class="chip-value {c}">{b}</span></div>'
        for a, b, c in items) + "</div>"


def legend(names, labels=None):
    labels = labels or names
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{COLORS[n]}"></i>{esc(t)}</span>' for n, t in zip(names, labels)) + "</div>"


def bar_chart(groups, series, low=0, high=100, unit="%", height=260):
    width, left, bottom, top = 1100, 44, 34, 12
    inner_w, inner_h = width - left - 8, height - bottom - top
    scale = lambda v: top + inner_h * (1 - (v - low) / (high - low))
    parts = []
    step = 5 if high - low <= 30 else 10 if high - low <= 60 else 25
    for value in range(int(low), int(high) + 1, step):
        y = scale(value)
        parts.append(f'<line class="grid" x1="{left}" x2="{width - 8}" y1="{y:.1f}" y2="{y:.1f}"/>'
                     f'<text class="axis" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{value:g}</text>')
    slot = inner_w / len(groups)
    bar = min(28, slot * .8 / len(series))
    for g, (label, values) in enumerate(groups):
        x0 = left + slot * g + (slot - bar * len(series)) / 2
        for s, name in enumerate(series):
            value = values.get(name)
            if value is None or pd.isna(value):
                continue
            y = scale(value)
            parts.append(f'<rect class="bar" data-tip="{esc(label)} · {esc(name)}: {value:.2f}{unit}" x="{x0 + s * bar:.1f}" '
                         f'y="{y:.1f}" width="{bar - 3:.1f}" height="{scale(low) - y:.1f}" rx="3" fill="{COLORS[name]}"/>')
        parts.append(f'<text class="label" x="{left + slot * (g + .5):.1f}" y="{height - 10}" text-anchor="middle">{esc(label)}</text>')
    return f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">{"".join(parts)}</svg>'


def dot_chart(rows, low, high, width=1100, left=320, signs=True):
    row_h, top = 28, 22
    height = top + row_h * len(rows) + 30
    scale = lambda v: left + (width - left - 20) * (v - low) / (high - low)
    parts = []
    span = high - low
    tick = 10 if span > 40 else 5 if span > 20 else 2
    value = (int(low / tick) - 1) * tick
    while value <= high:
        if value >= low:
            x = scale(value)
            parts.append(f'<line class="{"zero" if value == 0 else "grid"}" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 8}" y2="{height - 26}"/>'
                         f'<text class="axis" x="{x:.1f}" y="{height - 8}" text-anchor="middle">{(signed(value, 0) if signs else f"{value:g}") if value else "0"}</text>')
        value += tick
    for i, row in enumerate(rows):
        y = top + row_h * i + row_h / 2
        parts.append(f'<text class="label" x="{left - 14}" y="{y + 4:.1f}" text-anchor="end">{esc(row["label"])}</text>')
        for k, point in enumerate(row["points"]):
            yy = y + (k - (len(row["points"]) - 1) / 2) * 9
            x, a, b = scale(point["value"]), scale(max(low, point["lo"])), scale(min(high, point["hi"]))
            fill = point["color"] if point.get("solid", True) else "var(--panel)"
            parts.append(f'<g class="pt" data-tip="{esc(point["tip"])}"><rect x="{left - 290}" y="{yy - 5:.1f}" width="{width}" height="10" fill="transparent"/>'
                         f'<line x1="{a:.1f}" x2="{b:.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{point["color"]}" stroke-width="2"/>'
                         f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="5" fill="{fill}" stroke="{point["color"]}" stroke-width="2"/></g>')
    return f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">{"".join(parts)}</svg>'


def tabs(name, panes):
    buttons = "".join(f'<button class="tab{" on" if i == 0 else ""}" data-group="{name}" data-pane="{name}-{i}">{esc(label)}</button>'
                      for i, (label, _) in enumerate(panes))
    bodies = "".join(f'<div class="pane{" on" if i == 0 else ""}" id="{name}-{i}">{body}</div>' for i, (_, body) in enumerate(panes))
    return f'<div class="tabs">{buttons}</div>{bodies}'


def examples():
    columns = ["direct_prompt_bn", "translated_prompt_en", "gold_answer", "direct_prediction", "sarvam_prediction"]
    picks = []
    for benchmark in ["bluck", "bennumeval", "belebele"]:
        frames = []
        for model in rq1.MODELS:
            frame, _ = rq1.valid_pairs(rq1.load_run(model, benchmark, extra=columns))
            frames.append(frame[["sample_id", "dp", "mt"] + columns].assign(model=model))
        items = pd.concat(frames)
        items = items[items.groupby("sample_id").model.transform("nunique").eq(len(rq1.MODELS))]
        outcome = items.groupby("sample_id").agg(dp=("dp", "sum"), mt=("mt", "sum"))
        for kind, rule in [("rescue", outcome.dp.eq(0) & outcome.mt.eq(len(rq1.MODELS))),
                           ("harm", outcome.dp.eq(len(rq1.MODELS)) & outcome.mt.eq(0))]:
            chosen = items[items.sample_id.isin(outcome.index[rule])].copy()
            chosen["length"] = chosen.direct_prompt_bn.str.len()
            first = chosen.sort_values(["length", "sample_id"]).sample_id.iloc[0]
            picks.append((benchmark, kind, items[items.sample_id.eq(first)], int(rule.sum()), len(outcome)))
    return picks


def example_card(benchmark, kind, item, count, total):
    first = item.iloc[0]
    models = "".join(
        f'<div class="mcard {kind}"><div class="mname">{esc(MODELS[r.model])}</div>'
        f'<div class="ans"><span>DP</span><b>{esc(r.direct_prediction or "–")}</b><em class="{"ok" if r.dp else "no"}">{"✓" if r.dp else "✗"}</em></div>'
        f'<div class="ans"><span>MTBP</span><b>{esc(r.sarvam_prediction or "–")}</b><em class="{"ok" if r.mt else "no"}">{"✓" if r.mt else "✗"}</em></div></div>'
        for r in item.itertuples())
    word = "MTBP rescues the prompt" if kind == "rescue" else "MTBP breaks the prompt"
    return f"""<div class="example">
<div class="ex-text">
<p class="ex-meta">{esc(BENCHMARKS[benchmark])} · <code>{esc(first.sample_id)}</code> · gold answer <b>{esc(first.gold_answer)}</b></p>
<div class="prompt-pair"><div><span class="lang">Bengali prompt · DP</span><pre lang="bn">{esc(first.direct_prompt_bn)}</pre></div>
<div><span class="lang">Sarvam translation · MTBP</span><pre>{esc(first.translated_prompt_en)}</pre></div></div>
</div>
<div class="ex-models"><p class="ex-rule"><b>{word}</b> for all four models on {count} of {total:,} {esc(BENCHMARKS[benchmark])} items answered by every model. Shown: the shortest of them.</p>
<div class="mgrid">{models}</div></div>
</div>"""


def hero(checked, failures):
    t = table("rq1_benchmarks")
    words = "".join(f'<span style="--i:{i}">{w}</span> ' for i, w in enumerate("When should an LLM read Bengali in English?".split()))
    return f"""<section class="hero" id="overview">
<p class="eyebrow"><span class="logo">বা→En</span> Master’s thesis · University of Technology Nuremberg · 2026</p>
<h1>{words}</h1>
<p class="lead">{esc(TITLE)}: <b>4</b> LLMs, <b>5</b> Bengali benchmarks, <b>{int(t.n.sum()):,}</b> paired DP / MTBP evaluations,
and an open package that recomputes all reported results from the released experiment data (BanglaMATH accuracies are derived from
the released annotator judgments).</p>
<div class="cta"><a class="btn primary" href="#reproduce">Reproduce the results</a><a class="btn ghost" href="#notebook">Open the notebook ↓</a></div>
<p class="proof"><span class="dot {"ok" if not failures else "no"}"></span><b>{checked - len(failures)}/{checked}</b> automated verification checks passed
· <code>verify.py</code> on the released data</p>
</section>"""


def explorer():
    panes = [(f"{BENCHMARKS[b]} · {k}", example_card(b, k, i, c, n)) for b, k, i, c, n in examples()]
    return f"""<section class="band" id="example">
<p class="kicker">One prompt, two routes</p>
<h2>DP and MTBP fail on different prompts</h2>
<p class="sub">The same question asked in Bengali (DP) and after Sarvam Translate into English (MTBP), answered by the same four models.
The examples are selected from the full data by a fixed rule, not by hand.</p>
<div class="panel">{tabs("ex", panes)}</div>
</section>"""


def measures():
    cards = [("01", "rq1", "Complementarity", "DP versus MTBP versus the per-prompt oracle on four full benchmarks and BanglaMATH."),
             ("02", "rq2", "Translation errors", "Human review of 50 prompts, automatic checks, round trips and controlled edits."),
             ("03", "rq3", "Learned routing", "Interpretable decision-tree and random-forest routers, ablations and prompt-only routers.")]
    body = "".join(f"""<a class="card" href="#{rq}"><div class="card-top"><span class="num">{n}</span><span class="badge">Reproduced</span></div>
<p class="card-kicker">{rq.upper()} · {esc(kind)}</p><h3>{esc(RQ[rq])}</h3><p>{esc(text)}</p></a>""" for n, rq, kind, text in cards)
    return f'<section class="band" id="questions"><p class="kicker">What the thesis asks</p><h2>Three research questions</h2><div class="cards">{body}</div></section>'


def rq1_section():
    t = table("rq1_benchmarks")
    panes = []
    for benchmark, name in BENCHMARKS.items():
        part = t[t.benchmark.eq(benchmark)]
        groups = [(MODELS[r.model], {"DP": r.dp, "MTBP": r.mtbp, "Oracle": r.oracle}) for r in part.itertuples()]
        panes.append((name, bar_chart(groups, ["DP", "MTBP", "Oracle"])))
    view = pd.DataFrame({
        "Model": t.model.map(MODELS), "Benchmark": t.benchmark.map(BENCHMARKS), "n": t.n.map("{:,}".format),
        "DP %": t.dp.round(2), "MTBP %": t.mtbp.round(2),
        "ΔMTBP−DP pp [95% CI]": [ci(*v) for v in zip(t.mtbp_minus_dp, t.ci_low, t.ci_high)],
        "Rescues / harms": [f"{a:,} / {b:,}" for a, b in zip(t.rescues, t.harms)],
        "Oracle gain pp": t.available_gain.map(signed), "Holm p": t.p_holm.map(p)})
    best, worst = t.loc[t.mtbp_minus_dp.idxmax()], t.loc[t.mtbp_minus_dp.idxmin()]
    c = table("rq1_categories")
    c = c[c.eligible].sort_values("delta", ascending=False)
    per_model = table("rq1_categories_per_model").set_index("family")
    rows = []
    for r in c.itertuples():
        tip = "; ".join(f"{MODELS[m]} {signed(per_model.loc[r.family, m])}" for m in MODELS if pd.notna(per_model.loc[r.family, m]))
        rows.append({"label": r.family, "points": [{"value": r.delta, "lo": min(0, r.delta), "hi": max(0, r.delta),
                                                     "color": "var(--mt)" if r.delta > 0 else "var(--dp)",
                                                     "tip": f"{r.family}: balanced {signed(r.delta)} pp ({tip})"}]})
    favor = {m: (int((per_model.loc[c.family, m] > 0).sum()), int(per_model.loc[c.family, m].notna().sum())) for m in MODELS}
    a = table("banglamath_accuracy")
    banglamath = pd.DataFrame({"Model": a.model.map(MODELS), "DP": a.dp.map("{:.0f}".format), "MTBP": a.mtbp.map("{:.0f}".format),
                               "Oracle": a.oracle.map("{:.0f}".format), "Oracle gain": a.oracle_gain.map(lambda v: signed(v, 0)),
                               "Assessable n": a.assessable_overlap, "Cohen’s κ": a.cohen_kappa.map("{:.3f}".format)})
    improves = "all three" if a.mtbp.gt(a.dp).all() else f"{int(a.mtbp.gt(a.dp).sum())} of {len(a)}"
    cl = pd.concat([t.assign(sample="F"), table("appendix_cleaned_rq1").assign(sample="C")])
    cl["order"] = cl.model.map(list(MODELS).index) * 10 + cl.benchmark.map(list(BENCHMARKS).index)
    cl = cl.sort_values(["order", "sample"], ascending=[True, False])
    cleaned = pd.DataFrame({"Model": cl.model.map(MODELS), "Benchmark": cl.benchmark.map(BENCHMARKS), "F/C": cl["sample"],
                            "n": cl.n.map("{:,}".format), "DP %": cl.dp.round(2), "MTBP %": cl.mtbp.round(2),
                            "Oracle %": cl.oracle.round(2), "Oracle gain pp": cl.available_gain.map(signed)})
    return f"""<section class="band" id="rq1">
<p class="kicker">RQ1 · Sections 5.1–5.2</p>
<h2>The oracle exceeds DP in all {len(t)} model–benchmark combinations</h2>
<p class="sub">{esc(RQ["rq1"])}</p>
<p class="body">The oracle gain over DP ranges from <b>{signed(t.available_gain.min())}</b> to <b>{signed(t.available_gain.max())} pp</b>, because MTBP
rescues a substantial set of prompts everywhere. MTBP alone depends on the model, from <b>{signed(worst.mtbp_minus_dp)} pp</b>
({esc(MODELS[worst.model])}, {esc(BENCHMARKS[worst.benchmark])}) to <b>{signed(best.mtbp_minus_dp)} pp</b> ({esc(MODELS[best.model])},
{esc(BENCHMARKS[best.benchmark])}); {int(t.significant.sum())} of {len(t)} differences are Holm-significant.</p>
{chips([("Oracle gain, smallest", signed(t.available_gain.min()) + " pp", "up"), ("Oracle gain, largest", signed(t.available_gain.max()) + " pp", "up"),
        ("Largest MTBP loss", signed(worst.mtbp_minus_dp) + " pp", "down"), ("Largest MTBP gain", signed(best.mtbp_minus_dp) + " pp", "up")])}
<div class="panel"><div class="panel-head"><span>Accuracy per benchmark, full data (%)</span>{legend(["DP", "MTBP", "Oracle"])}</div>
{tabs("rq1", panes)}
<p class="caption">Hover a bar for the exact value. Claude Haiku 4.5 was not run on the full BnMMLU.</p></div>
{source('rq1.benchmark_table("full")', ["rq1/full/*.parquet"])}
{details("Table 5.1 / A.4 · RQ1 on the full-data population. Accuracies in %, differences in pp. A rescue is a prompt answered correctly only by MTBP, a harm one answered correctly only by DP (Equation 4.2).", render(view))}
{thesis_figure("fig5_1_oracle_vs_dp", "Figure 5.1", "DP accuracy and oracle gain per benchmark and model. Claude Haiku 4.5 was not run on the full BnMMLU.")}
<h3 class="minor">Which prompt categories favor MTBP?</h3>
<p class="body">Of {len(c)} eligible harmonized categories, {int((c.delta > 0).sum())} favor MTBP and {int((c.delta < 0).sum())} favor DP on the
balanced mean. Counted per model, MTBP is better in {", ".join(f"{x} of {y} categories for {MODELS[m]}" for m, (x, y) in favor.items())}.
Questions about the Bengali language itself trail.</p>
<div class="panel"><div class="panel-head"><span>Balanced ΔMTBP−DP per category (pp)</span>{legend(["MTBP", "DP"], ["favors MTBP", "favors DP"])}</div>
{dot_chart(rows, -20, 15)}
<p class="caption">Hover a category for the per-model differences (Table A.5).</p></div>
{source("rq1.category_table()", ["rq1/full/*.parquet"])}
<h3 class="minor">BanglaMATH and the cleaned sample</h3>
<p class="body">BanglaMATH is evaluated separately, as its problems require a free-text answer. 50 problems are sampled with a fixed seed from
those whose translation by Sarvam Translate contains no Bengali characters, which may favor problems that are easier to translate. The models
generate at most 512 new tokens and are instructed to answer in Bengali under both strategies. As some reference answers of the benchmark were
found to be wrong during the review, the two annotators verified the answers themselves and judged per model which strategy gives the better
answer, with the further options tie and cannot assess. The accuracies are derived from the released annotator judgments (better or tied =
correct; oracle = assessable share), averaged over two annotators; a tie counts as correct and cannot assess as incorrect for both strategies,
so these accuracies are only approximate. MTBP improves over DP for {improves} open-weight models. As the BanglaMATH accuracies and the oracle
are derived from comparative judgments, they are not directly comparable with those of the other benchmarks.</p>
{render(banglamath)}
<p class="caption">Table 5.2 · BanglaMATH accuracy (%) derived from the judgments of the annotators (Section 4.7) and oracle gain (pp) on 50
sampled problems per model, averaged over both annotators, with annotator agreement on the answers both annotators could assess.</p>
{source("banglamath.accuracy()", ["rq1/banglamath/survey.parquet"])}
{details("Table A.1 · DP, MTBP and oracle accuracy on the full data (F) and the cleaned sample (C) of the four multiple-choice benchmarks. Claude Haiku 4.5 was evaluated on its own cleaned sample, and not on the full BnMMLU.", render(cleaned))}
</section>"""


def rq2_section():
    s = summary()
    human = table("rq2_human").rename(columns={"item": "Rubric item", "judgment": "Judgment", "Reviewer 1": "Annotator 1",
                                               "Reviewer 2": "Annotator 2"})
    art = table("rq2_artifact_types")
    bars = "".join(f'<div class="hrow"><span class="hlabel">{esc(r.artifact)}</span><span class="track"><i style="width:{100 * r.prompts / r.of:.1f}%"'
                   f'{" class=muted" if r.artifact.startswith("No ") else ""}></i></span><b>{r.prompts}/{r.of}</b></div>' for r in art.itertuples())
    pat = table("rq2_automatic_patterns")
    prow = []
    for label in ["Numbers changed", "Math symbols changed", "Bengali text in MT"]:
        for model in ["gemma4-12b", "qwen3-8b"]:
            g = pat[pat.pattern.eq(label) & pat.model.eq(model)].set_index("present")
            prow.append({"label": f"{label} · {MODELS[model]}", "points": [
                {"value": g.loc[present, "fail_rate"], "lo": g.loc[present, "lo"], "hi": g.loc[present, "hi"],
                 "color": "var(--mt)" if present else "var(--dp)",
                 "tip": f"{'with' if present else 'without'} pattern: {g.loc[present, 'fail_rate']:.1f}% of {int(g.loc[present, 'dp_correct']):,} DP-correct prompts"}
                for present in [True, False]]})
    gemma = pat[pat.model.eq("gemma4-12b") & pat.pattern.isin(["Numbers changed", "Math symbols changed"])].set_index(["pattern", "present"]).fail_rate
    rt, clean = s["rq2_roundtrip"], s["rq2_clean_translation_items"]
    meaning = table("rq2_roundtrip_meaning").set_index("reviewer1_meaning_preservation")
    peak = meaning.to_numpy().max()
    grid = "<tr><th>forward ↓ / round trip →</th>" + "".join(f"<th>{esc(x.replace('_', ' '))}</th>" for x in meaning.columns) + "</tr>" + "".join(
        f"<tr><th>{esc(i.replace('_', ' '))}</th>" + "".join(f'<td class="heat" style="--a:{v / peak:.2f}">{v}</td>' for v in row) + "</tr>"
        for i, row in zip(meaning.index, meaning.to_numpy()))
    it = table("rq2_interventions")
    labels = dict(zip(it.variant, it.label))
    irows = []
    for variant in ["drop_25", "drop_10", "corrupt_number", "strip_symbols", "pad_1p5x", "pad_2x", "preamble_meta"]:
        points = []
        for model, color in [("gemma4-12b", "var(--gemma)"), ("qwen3-8b", "var(--qwen)")]:
            r = it[it.variant.eq(variant) & it.model.eq(model)].iloc[0]
            points.append({"value": r.gain, "lo": r.lo, "hi": r.hi, "color": color, "solid": r.p_holm < .05,
                           "tip": f"{MODELS[model]}: {ci(r.gain, r.lo, r.hi)} pp, n = {r.n}, Holm p = {p(r.p_holm).replace('&lt;', '<')}"})
        irows.append({"label": labels[variant], "points": points})
    lm = table("rq2_language_mix")
    lm = lm[lm.benchmark.eq("ALL")]
    lm_view = pd.DataFrame({"Model": lm.model.map(MODELS), "Edit": lm.label, "n": lm.n,
                            "Effect pp [95% CI]": [ci(*v) for v in zip(lm.gain, lm.lo, lm.hi)]})
    iview = pd.DataFrame({"Model": it.model.map(MODELS), "Edit": it.label, "n": it.n, "Original %": it.before.round(2),
                          "Edited %": it.after.round(2), "Effect pp [95% CI]": [ci(*v) for v in zip(it.gain, it.lo, it.hi)],
                          "Rescued / harmed": [f"{a} / {b}" for a, b in zip(it.rescues, it.harms)], "Holm p": it.p_holm.map(p)})
    d25 = it[it.variant.eq("drop_25")].set_index("model").gain
    untranslated = int(art.set_index("artifact").prompts["Untranslated text"])
    return f"""<section class="band alt" id="rq2">
<p class="kicker">RQ2 · Section 5.3</p>
<h2>Untranslated text is the most frequent artifact; deleted content is the most harmful</h2>
<p class="sub">{esc(RQ["rq2"])}</p>
{chips([("Untranslated text", f"{untranslated} / {int(art['of'].iloc[0])} prompts", "warn"), ("Annotator agreement on meaning", f"{s['rq2_meaning_agreement']:.0f}%", ""),
        ("Delete 25% of words · Gemma", signed(d25["gemma4-12b"]) + " pp", "down"), ("Delete 25% of words · Qwen", signed(d25["qwen3-8b"]) + " pp", "down")])}
<div class="grid2">
<div class="panel"><div class="panel-head"><span>Human review: artifact types (Annotator 1)</span></div><div class="hbars">{bars}</div>
<p class="caption">Figure 5.3 · Artifact types tagged by Annotator 1. At least one artifact was found in 30 of the 50 prompts, and one prompt
can carry several. These tags differ from the omission severity of Table 5.3.</p></div>
<div class="panel"><div class="panel-head"><span>Forward versus round-trip meaning (Annotator 1)</span></div>
<table class="matrix">{grid}</table>
<p class="caption">Figure 6.3 (Chapter 6, Discussion) · Round-trip meaning (segments) for each forward-translation judgment of Annotator 1 (rows). Round-trip
similarity does not separate faithful from unfaithful translations, as even translations judged as changed often come back as preserved.</p></div>
</div>
{source("rq2.human_table(), rq2.artifact_types(), rq2.roundtrip_meaning()", ["rq2/human/reviews.parquet"])}
{details("Table 5.3 · Human evaluation of 50 translated prompts (counts).", render(human))}
<h3 class="minor">Automatic checks on the 4,684 test prompts</h3>
<p class="body">Only <b>{clean['total']:,}</b> multiple-choice training prompts have a clean translation (less than 5% Bengali characters in stem and
options). Changed numbers and changed math symbols coincide with higher MTBP failure rates on DP-correct prompts, clearly for Gemma 4 12B
({gemma[("Numbers changed", True)]:.0f}% and {gemma[("Math symbols changed", True)]:.0f}% against {gemma[("Numbers changed", False)]:.0f}%), whereas leftover Bengali
does not. These are associations, not causal effects. Of {rt['sample']:,} sampled round trips, {rt['generated']:,} were generated and
{rt['usable']:,} are usable. Round-trip similarity does not separate faithful from unfaithful translations (Figure 6.3).</p>
<div class="panel"><div class="panel-head"><span>MTBP fails among DP-correct prompts (%), Wilson 95% CI</span>{legend(["MTBP", "DP"], ["pattern present", "pattern absent"])}</div>
{dot_chart(prow, 0, 60, signs=False)}
<p class="caption">Three of the patterns of Figure 5.4 (share of DP-correct prompts on which MTBP fails), with and without the pattern.</p></div>
{source("rq2.automatic_patterns(), rq2.clean_translation_count(), rq2.roundtrip()", ["rq3/population_prompts.parquet", "rq3/population_features.parquet"])}
<h3 class="minor">Controlled translation errors</h3>
<p class="body">750 clean training prompts were edited one way at a time and scored again; the effect is edited minus original MTBP accuracy on the
same prompts. Only content deletion shows a clear harm that grows with the amount deleted.</p>
<div class="panel"><div class="panel-head"><span>Effect on MTBP accuracy (pp), 95% CI · filled marker: Holm p &lt; 0.05</span>
<div class="legend"><span><i style="background:var(--gemma)"></i>Gemma 4 12B</span><span><i style="background:var(--qwen)"></i>Qwen3 8B</span></div></div>
{dot_chart(irows, 2 * (min(pt["lo"] for row in irows for pt in row["points"]) // 2), 2 * (max(pt["hi"] for row in irows for pt in row["points"]) // 2 + 1))}</div>
{source("rq2.interventions(), rq2.language_mix()", ["rq2/interventions/*.parquet", "rq2/language_mix/*.parquet"])}
{details("Figure 5.5 data · all edits, plus restoring the Bengali stem or options", render(iview) + render(lm_view))}
{thesis_figure("fig5_5_interventions", "Figure 5.5", "Controlled translation errors. The left panel shows accuracy with the original and the edited translation, the middle panel the paired effect with 95% CI (filled if Holm-adjusted p < 0.05), and the right panel the harmed and rescued questions.")}
</section>"""


def tree_html(text):
    lines = [line for line in text.splitlines() if line.strip()]

    def parse(i):
        line = lines[i]
        if "class:" in line:
            label = "MTBP" if line.split("class:")[1].strip() == "1" else "DP"
            return f'<div class="leaf {label.lower()}">{label}</div>', i + 1
        match = re.search(r"--- (\w+) <= ([\d.]+)", line)
        feature, value = match.group(1), float(match.group(2))
        yes, j = parse(i + 1)
        no, k = parse(j + 1)
        if yes == no:
            return yes, k
        name = FEATURES.get(feature, feature)
        if value == .5:
            question, yes, no = f"{name}?", no, yes
        else:
            question = f"{name} ≤ {value:.3f}?"
        return (f'<div class="node"><div class="q">{esc(question)}</div><div class="kids"><div><span>yes</span>{yes}</div>'
                f'<div><span>no</span>{no}</div></div></div>'), k

    return parse(0)[0]


def rq3_section():
    s = summary()
    r = table("rq3_reference_routers")
    groups, rows = [], []
    for model in rq3.MODELS:
        g = r[r.model.eq(model)].set_index("method")
        groups.append((MODELS[model], {"DP": g.before.iloc[0], "Decision tree": g.loc["pareto_tree", "after"],
                                       "Random forest": g.loc["random_forest", "after"], "Oracle": g.oracle.iloc[0]}))
        for method, name in ROUTERS.items():
            x = g.loc[method]
            rows.append({"Model": MODELS[model], "Router": name, "Accuracy %": round(x.after, 2),
                         "Gain vs DP pp [95% CI]": ci(x.gain, x.lo, x.hi), "Captured oracle gain": f"{x.captured:.1f}%",
                         "Routed to MTBP": f"{x.to_mtbp:.1f}%", "Outcome changed": f"{x.outcome_changed:.1f}%",
                         "Holm p": p(x.p_holm)})
    values = [v for _, d in groups for v in d.values()]
    pb = table("rq3_per_benchmark")
    task = pd.concat([pb.assign(gain=pb.tree - pb.dp), pb.assign(gain=pb.forest - pb.dp)], ignore_index=True)
    best = task.loc[task.gain.idxmax()]
    panes = []
    for model in rq3.MODELS:
        part = pb[pb.model.eq(model)]
        bgroups = [(f"{BENCHMARKS[x.benchmark]} (n={x.n:,})", {"DP": x.dp, "Decision tree": x.tree, "Random forest": x.forest,
                                                               "Oracle": x.oracle}) for x in part.itertuples()]
        panes.append((MODELS[model], bar_chart(bgroups, ["DP", "Decision tree", "Random forest", "Oracle"], 20, 100)))
    routed = s["rq3_routed"]
    trees = "".join(f'<div class="panel tree-card"><div class="panel-head"><span>{esc(MODELS[m])} · selected decision tree</span></div>'
                    f'<div class="tree">{tree_html(s["rq3_tree_rules"][m])}</div>'
                    f'<p class="caption">Validation: {routed[m]["routed"]:,} prompts sent to MTBP, {routed[m]["rescues"]} rescued, '
                    f'{routed[m]["harms"]} harmed (net {signed(routed[m]["net"], 0)}). The helper model only informs the decision; '
                    f'the answer is always the target model’s.</p></div>' for m in rq3.MODELS)
    leaves = table("rq3_tree_leaves")
    leaves_view = pd.DataFrame({"Model": leaves.model.map(MODELS), "Leaf": leaves.leaf, "Choice": leaves.route, "n": leaves.n,
                                "DP %": leaves.dp.round(2), "MTBP %": leaves.mtbp.round(2), "Rescues": leaves.rescues, "Harms": leaves.harms})
    ff = table("rq3_feature_families").rename(columns={"Gemma gain (pp) [95% CI]": "Gemma 4 12B pp [95% CI]",
                                                       "Qwen gain (pp) [95% CI]": "Qwen3 8B pp [95% CI]"})
    po = table("rq3_prompt_only")
    po_view = pd.DataFrame({"Model": po.model.map(MODELS), "Input": po.regime.map({"bn_only": "Bengali only", "bn_en": "Bengali + English"}),
                            "Router": po.method.map(ROUTERS), "Gain vs DP pp [95% CI]": [ci(*v) for v in zip(po.gain, po.lo, po.hi)],
                            "Validation-selected": po.validation_selected.map({True: "yes", False: ""})})
    tc = table("rq3_tree_controls")
    cuts = table("rq3_task_cutoffs")
    cuts = cuts[cuts.before_arm.eq("reference") & cuts.after_arm.eq("task_cutoffs")]
    cl = table("rq3_cleaned")
    cl = cl[cl.arm.eq("Frozen reference") & cl.method.eq("pareto_tree")]
    candidates = tc[tc.Model.eq(tc.Model.iloc[0])]["Candidates evaluated"].tolist()
    tree_cfg, forest_cfg = (rq3.load_router(next(iter(rq3.MODELS)), method) for method in ROUTERS)
    population = rq3.population()
    cq_items = population[population.benchmark.eq("bennumeval")].item_key.nunique()
    predictions = rq3.reference_predictions()
    cq_test = int(predictions[predictions.benchmark.eq("bennumeval")].groupby(["method", "model"]).size().max())
    cq_change = max(abs(100 * (g[g.benchmark.ne("bennumeval")].correct - g[g.benchmark.ne("bennumeval")].dp_ok).mean()
                        - 100 * (g.correct - g.dp_ok).mean()) for _, g in predictions.groupby(["method", "model"]))
    return f"""<section class="band" id="rq3">
<p class="kicker">RQ3 · Section 5.4</p>
<h2>Interpretable routers improve over DP by {r.gain.min():.2f} to {r.gain.max():.2f} pp and capture up to {r.captured.max():.0f}% of the oracle gain</h2>
<p class="sub">{esc(RQ["rq3"])}</p>
<p class="body">Interpretable decision-tree and random-forest routers improve accuracy over direct prompting by {r.gain.min():.2f} to
{r.gain.max():.2f} pp overall on the {int(r.n.iloc[0]):,} test prompts per model, and by up to {best.gain:.2f} pp for a specific task
({esc(BENCHMARKS[best.benchmark])}, {esc(MODELS[best.model])}, {best.n:,} test prompts). They capture up to {r.captured.max():.0f}% of the
oracle gain. All router test results are exploratory, because the test split was inspected in earlier work.</p>
<p class="body"><b>Decision tree.</b> The candidate features are {len(tree_cfg["features"])}: four confidences (DP and MTBP, for the target and the
helper model), three agreements, and the length of the Bengali prompt. The fitted rules use only confidence and agreement.
<b>Random forest.</b> {len(forest_cfg["features"])} model signals, {forest_cfg["model"].n_estimators} trees, at least
{forest_cfg["model"].min_samples_leaf} training prompts per leaf, and a cutoff of {forest_cfg["cut"]:.2f}.</p>
<p class="body">The forest routes a prompt to MTBP only when the DP and MTBP answers of the target model differ; the tree has no such
condition, so it also routes prompts on which both answers are the same, which cannot change the result. This is why the tree routes far more
prompts to MTBP ({", ".join(f"{MODELS[m]} {r[(r.model == m) & (r.method == 'pareto_tree')].to_mtbp.iloc[0]:.1f}% vs. {r[(r.model == m) & (r.method == 'random_forest')].to_mtbp.iloc[0]:.1f}%" for m in rq3.MODELS)}),
while the share of test prompts on which routing changes the outcome (routed to MTBP and exactly one of DP and MTBP correct) is close:
{"; ".join(f"{MODELS[m]} tree {r[(r.model == m) & (r.method == 'pareto_tree')].outcome_changed.iloc[0]:.1f}%, forest {r[(r.model == m) & (r.method == 'random_forest')].outcome_changed.iloc[0]:.1f}%" for m in rq3.MODELS)}.</p>
{chips([(f"{MODELS[m]} · {ROUTERS[k]}", signed(r[(r.model == m) & (r.method == k)].gain.iloc[0]) + " pp", "up") for m in rq3.MODELS for k in ROUTERS])}
<div class="panel"><div class="panel-head"><span>Test accuracy (%)</span>{legend(["DP", "Decision tree", "Random forest", "Oracle"])}</div>
{bar_chart(groups, ["DP", "Decision tree", "Random forest", "Oracle"], int(min(values) // 5 * 5) - 5, int(max(values) // 5 * 5) + 5, height=240)}
<p class="caption">Figure 5.6 · DP, decision-tree router, random-forest router and oracle accuracy on the {int(r.n.iloc[0]):,} test prompts per model.</p></div>
{source("rq3.reference_routers(), rq3.check_saved_routers()", ["rq3/reference_predictions.parquet", "rq3/models/*.joblib"])}
{details("Table 6.2 (Chapter 6, Discussion) · Reference routers on the test set. DP / MTBP / oracle accuracy is " + " and ".join(
    f"{g.before.iloc[0]:.2f} / {g.mtbp.iloc[0]:.2f} / {g.oracle.iloc[0]:.2f}% for {MODELS[m]}" for m, g in ((m, r[r.model.eq(m)]) for m in rq3.MODELS))
    + ". Captured and To MTBP as in Equation 4.4. Outcome changed is the share of prompts routed to MTBP on which exactly one of DP and MTBP is correct, i.e., on which the routing decision changes the result.", render(pd.DataFrame(rows)))}
<div class="grid2">{trees}</div>
{source("rq3.tree_text(model), rq3.tree_leaves(model)", ["rq3/models/*_pareto_tree_model_signals.joblib", "rq3/population_features.parquet"])}
{details("Table A.6 · Leaves of the selected decision trees on the validation set. Accuracies are in %, and Net is the change in correct answers compared with DP.", render(leaves_view))}
<h3 class="minor">Results per benchmark</h3>
<div class="panel"><div class="panel-head"><span>Test accuracy per benchmark (%)</span>{legend(["DP", "Decision tree", "Random forest", "Oracle"])}</div>
{tabs("rq3b", panes)}
<p class="caption">Table 6.3 (Chapter 6, Discussion) · Test accuracy (%) of the reference routers per benchmark. The Qwen3 8B tab shows the data of Figure 5.7
(DP, router and oracle accuracy per benchmark on the test set for Qwen3 8B); each group is labeled by its benchmark.
BenNumEval enters routing only through its {cq_items:,} two-option comparison (CQ) questions. Their answer probabilities are still read over
the letters A–D, and excluding the {cq_test} BenNumEval test prompts changes the router gains by at most {cq_change:.2f} pp.</p></div>
{source("rq3.per_benchmark()", ["rq3/reference_predictions.parquet"])}
<h3 class="minor">Ablations, controls and prompt-only routers</h3>
<p class="body">Added features never entered the decision trees and did not reliably improve the random forest (below). Task-specific cutoffs
changed test accuracy by {signed(cuts.gain.min())} to {signed(cuts.gain.max())} pp, and controls of the switching cutoff and leaf size
({", ".join(str(v) for v in candidates)} candidates per model) found no validation improvement. Prompt-only routers are weak; Bengali-only and
Bengali+English inputs are reported separately. On the historical cleaned sample the original trees gain
{" and ".join(f"{signed(x.gain)} pp ({MODELS[x.model]})" for x in cl.itertuples())}; this is a different population, not a cleaning effect.</p>
{render(ff)}
<p class="caption">Table 5.5 / A.7 · Change in test accuracy when feature families are added to the reference routers.</p>
{details("Prompt-only routers", render(po_view))}
{details("Switching-cutoff and leaf-size controls", render(tc))}
{thesis_figure("router_trees", "Selected decision trees", "The selected decision trees as fitted by scikit-learn (values are training disagreements). Not a figure of the thesis; Table A.6 lists their leaves.", "Supplementary")}
</section>"""


def reproduce_section(checked, failures, sizes, data_count, data_total):
    steps = [("Download the code", "unzip thesis-reproduction.zip\ncd thesis-reproduction"),
             ("Install", "python -m venv .venv && . .venv/bin/activate\npip install -r requirements.txt"),
             ("Fetch the data", f"python fetch_data.py\n# {data_count} files, {data_total:.0f} MiB, SHA-256 checked\n# a 403 means the request was blocked; the script now sends a User-Agent"),
             ("Recompute and verify", f"python run_all.py\npython verify.py\n# {checked - len(failures)}/{checked} thesis values reproduced")]
    body = "".join(f'<div class="step"><span class="num">0{i + 1}</span><h3>{esc(a)}</h3><pre><code>{esc(b)}</code></pre></div>'
                   for i, (a, b) in enumerate(steps))
    files = [("thesis-reproduction.zip", "Code and notebook", "Analysis package, notebook, verification and the GPU pipeline scripts"),
             ("experiment_results_fulldata.ipynb", "Notebook (.ipynb)", "The executed notebook that recomputes every result"),
             ("thesis-results.zip", "Computed results", "All tables (CSV) and figures (PNG, SVG) written by run_all.py")]
    cards = "".join(f'<a class="dl" href="downloads/{f}"><span class="dl-title">{esc(t)} ↓</span><span class="dl-text">{esc(d)}</span>'
                    f'<span class="dl-file">{esc(f)} · {sizes[f]:.1f} MiB</span></a>' for f, t, d in files)
    return f"""<section class="band alt" id="reproduce">
<p class="kicker">Reproducibility</p>
<h2>Rerun every number yourself</h2>
<p class="sub">The package recomputes all results from item-level outputs on a laptop CPU in about a minute, without training, translation or
model inference, and checks them against the values printed in the thesis.</p>
<div class="dls">{cards}</div>
<div class="steps">{body}</div>
<div class="grid2 notes">
<div class="panel"><div class="panel-head"><span>Included</span></div><ul>
<li>Item-level DP and MTBP outputs for every model–benchmark run, the human reviews, round trips, controlled edits and router features.</li>
<li>The fitted reference routers; the package re-applies them and confirms the stored test routes.</li>
<li><code>pipeline/</code>: the translation, inference, scoring and router-training scripts used on the GPU cluster.</li>
<li>BanglaMATH DP / MTBP / oracle accuracies (Table 5.2): 50 problems were sampled per model; the accuracies are derived from the released annotator judgments (better or tied = correct; oracle = assessable share), averaged over two annotators, and recomputed by <code>banglamath.accuracy()</code>.</li></ul></div>
<div class="panel"><div class="panel-head"><span>Not recomputable from the released data</span></div><ul>
<li>New model outputs: generation needs a GPU (or the Sarvam and Anthropic APIs) and is not bit-identical across hardware.</li>
<li>All router test results are exploratory because the test split was inspected in earlier work.</li></ul></div>
</div>
</section>"""


def notebook_section(notebook):
    return f"""<section class="band" id="notebook">
<p class="kicker">The notebook</p>
<h2><code>experiment_results_fulldata.ipynb</code></h2>
<p class="sub">The executed notebook, cell by cell, in the order of the thesis chapters. Scroll inside the panel, or
<a href="downloads/experiment_results_fulldata.ipynb">download the .ipynb</a> to run it yourself.</p>
<div class="notebook">{notebook}</div>
</section>"""


def data_section(rows, count, total):
    return f"""<section class="band alt" id="data">
<p class="kicker">Released data</p>
<h2>{count} files · {total:.0f} MiB</h2>
<p class="sub">Apache Parquet (zstd) with every column stored as text, exactly as written by the experiments. <code>manifest.json</code> records
each file’s SHA-256 and the hash of the original experiment output it was converted from.</p>
{details(f'All files and checksums · <a href="data/manifest.json">manifest.json</a>', f'<div class="scroll"><table><thead><tr><th>File</th><th>MiB</th><th>Rows</th><th>SHA-256</th></tr></thead><tbody>{rows}</tbody></table></div>')}
<p class="note">Benchmark items are redistributed only as needed to reproduce the analysis; please cite and respect the licenses of BnMMLU, BLUCK,
BenNumEval, Belebele and BanglaMATH. Annotator identities are anonymized.</p>
</section>"""


def cite_section():
    bibtex = """@mastersthesis{das2026bengali,
  title  = {Evaluating Machine Translation to English for Bengali NLP with Large Language Models},
  author = {Das, Sagnik},
  school = {University of Technology Nuremberg},
  year   = {2026},
  url    = {https://masterthesis.sagnikdas.com}
}"""
    return f"""<section class="band" id="cite">
<div class="grid2 cite">
<div><p class="kicker">Author</p><h2><a href="{HOME}" rel="author">Sagnik Das</a></h2>
<p class="sub">Department of Computer Science and Artificial Intelligence, University of Technology Nuremberg.<br>
Supervisor: Prof. Michael Roth · Examiners: Prof. Michael Roth and Prof. Josif Grabocka.</p>
<div class="cta left"><a class="btn primary" href="downloads/thesis-reproduction.zip">Download the code</a><a class="btn ghost" href="#reproduce">How to reproduce</a></div></div>
<div><div class="cite-head"><span class="kicker">Cite</span><button class="copy" data-copy="bibtex">Copy BibTeX</button></div>
<pre class="bib" id="bibtex">{esc(bibtex)}</pre></div>
</div>
</section>"""


def zip_dir(target, source_dir, base, exclude=CODE_EXCLUDE):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(source_dir.rglob("*")):
            relative = path.relative_to(source_dir)
            staged = relative.parts[0] == "pipeline" and path.suffix not in {".py", ".md", ".txt"}
            if path.is_file() and not (set(relative.parts) & exclude) and path.suffix != ".pyc" and not staged:
                archive.write(path, f"{base}/{relative.as_posix()}")


def structured_data(data_count):
    person = {"@type": "Person", "name": AUTHOR, "url": HOME}
    school = {"@type": "CollegeOrUniversity", "name": "University of Technology Nuremberg"}
    graph = [
        {"@type": "WebSite", "@id": SITE + "#website", "url": SITE, "name": TITLE, "inLanguage": "en", "author": person},
        {"@type": "Thesis", "@id": SITE + "#thesis", "name": TITLE, "headline": TITLE, "author": person,
         "inSupportOf": "Master's degree", "sourceOrganization": school, "datePublished": "2026", "inLanguage": "en",
         "about": ["Bengali", "Machine translation", "Large language models", "Low-resource languages"],
         "keywords": ", ".join(KEYWORDS), "description": DESCRIPTION, "url": SITE, "image": SITE + "og-image.png"},
        {"@type": "Dataset", "@id": SITE + "#dataset", "name": f"Released experiment data for: {TITLE}",
         "description": ("Item-level direct and machine-translation-based prompting outputs of four LLMs on Bengali benchmarks, "
                         "human translation reviews, round trips, controlled translation errors and router features, "
                         f"in {data_count} Parquet files with SHA-256 checksums."),
         "url": SITE + "#data", "creator": person, "isAccessibleForFree": True, "keywords": KEYWORDS, "inLanguage": ["bn", "en"],
         "isBasedOn": SITE + "#thesis",
         "distribution": [{"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": SITE + "data/manifest.json"}]},
        {"@type": "SoftwareSourceCode", "@id": SITE + "#code", "name": f"Reproduction package for: {TITLE}",
         "description": "Python package and executed Jupyter notebook that recompute the thesis results from the released data.",
         "programmingLanguage": "Python", "author": person, "codeRepository": SITE + "#reproduce",
         "downloadUrl": SITE + "downloads/thesis-reproduction.zip", "isBasedOn": SITE + "#thesis"},
    ]
    return json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=False)


def write_seo_files(today):
    figures = sorted(path.name for path in (PUBLIC / "figures").glob("*.png"))
    images = "".join(f"<image:image><image:loc>{SITE}figures/{name}</image:loc></image:image>" for name in figures)
    (PUBLIC / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">\n'
        f"<url><loc>{SITE}</loc><lastmod>{today}</lastmod><changefreq>monthly</changefreq><priority>1.0</priority>{images}</url>\n"
        "</urlset>\n", encoding="utf-8")
    (PUBLIC / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE}sitemap.xml\n", encoding="utf-8")


def notebook_images(body):
    folder = PUBLIC / "notebook"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    heading, parts, last, count = "Notebook output", [], 0, 0
    pattern = re.compile(r'<h[2-6][^>]*>(.*?)</h[2-6]>|<img alt="[^"]*" src="data:image/png;base64,([^"]+)"', re.S)
    for match in pattern.finditer(body):
        if match.group(1) is not None:
            heading = re.sub(r"<[^>]+>", "", match.group(1)).strip() or heading
            continue
        count += 1
        name = f"notebook/figure-{count}.png"
        (PUBLIC / name).write_bytes(base64.b64decode(match.group(2)))
        parts.append(body[last:match.start()])
        parts.append(f'<img alt="{esc(heading)}" src="{name}"')
        last = match.end()
    parts.append(body[last:])
    return "".join(parts)


def notebook_html():
    notebook = nbformat.read(REPRODUCE / "experiment_results_fulldata.ipynb", as_version=4)
    exporter = HTMLExporter(template_name="basic")
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    body, _ = exporter.from_notebook_node(notebook)
    body = re.sub(r'<a class="anchor-link"[^>]*>¶</a>', "", body)
    body = re.sub(r' id="[^"]*"', "", body)
    body = re.sub(r"<(/?)h([1-4])", lambda m: f"<{m.group(1)}h{int(m.group(2)) + 2 if int(m.group(2)) < 3 else 5}", body)
    return notebook_images(body)


def highlight_css():
    return HtmlFormatter(style="friendly").get_style_defs(".notebook .highlight")


def downloads():
    folder = PUBLIC / "downloads"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    zip_dir(folder / "thesis-reproduction.zip", REPRODUCE, "thesis-reproduction")
    zip_dir(folder / "thesis-results.zip", RESULTS, "results", exclude={"__pycache__"})
    shutil.copyfile(REPRODUCE / "experiment_results_fulldata.ipynb", folder / "experiment_results_fulldata.ipynb")
    manifest = json.loads((PUBLIC / "data/manifest.json").read_text(encoding="utf-8"))
    rows = "".join(f'<tr><td><a href="data/{e["path"]}">{e["path"]}</a></td><td class="num">{e["bytes"] / 2**20:.2f}</td>'
                   f'<td class="num">{e.get("rows", "")}</td><td><code>{e["sha256"][:16]}…</code></td></tr>' for e in manifest["files"])
    sizes = {path.name: path.stat().st_size / 2**20 for path in folder.iterdir()}
    total = sum(e["bytes"] for e in manifest["files"]) / 2**20
    return sizes, rows, len(manifest["files"]), total


SCRIPT = """
document.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>{
  document.querySelectorAll('.tab[data-group="'+b.dataset.group+'"]').forEach(x=>{x.classList.remove('on');document.getElementById(x.dataset.pane).classList.remove('on')});
  b.classList.add('on');document.getElementById(b.dataset.pane).classList.add('on')}));
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const t=e.target.closest('[data-tip]');
  if(!t){tip.style.opacity=0;return}tip.textContent=t.dataset.tip;tip.style.opacity=1;
  tip.style.left=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(e.clientY+14)+'px'});
document.querySelectorAll('.copy').forEach(b=>b.addEventListener('click',()=>{
  navigator.clipboard.writeText(document.getElementById(b.dataset.copy).textContent);b.textContent='Copied';setTimeout(()=>b.textContent='Copy BibTeX',1500)}));
const root=document.documentElement,saved=localStorage.getItem('theme');if(saved)root.dataset.theme=saved;
document.getElementById('theme').addEventListener('click',()=>{root.dataset.theme=root.dataset.theme==='light'?'dark':'light';localStorage.setItem('theme',root.dataset.theme)});
const links=[...document.querySelectorAll('.nav a')],spy=new IntersectionObserver(es=>es.forEach(e=>{
  if(e.isIntersecting)links.forEach(l=>l.classList.toggle('on',l.getAttribute('href')==='#'+e.target.id))}),{rootMargin:'-45% 0px -50% 0px'});
document.querySelectorAll('section[id]').forEach(s=>spy.observe(s));
"""


def page(sections, data_count):
    nav = "".join(f'<a href="#{a}">{b}</a>' for a, b in [("overview", "Overview"), ("rq1", "RQ1"), ("rq2", "RQ2"), ("rq3", "RQ3"),
                                                          ("reproduce", "Reproduce"), ("notebook", "Notebook"), ("data", "Data"), ("cite", "Cite")])
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(PAGE_TITLE)}</title>
<meta name="description" content="{esc(DESCRIPTION)}">
<meta name="keywords" content="{esc(", ".join(KEYWORDS))}">
<meta name="author" content="{AUTHOR}">
<meta name="robots" content="index, follow, max-image-preview:large">
<link rel="canonical" href="{SITE}">
<link rel="author" href="{HOME}">
<link rel="sitemap" type="application/xml" href="/sitemap.xml">
<meta name="theme-color" content="#12100e">
<meta property="og:type" content="website">
<meta property="og:site_name" content="{esc(TITLE)}">
<meta property="og:title" content="{esc(PAGE_TITLE)}">
<meta property="og:description" content="{esc(DESCRIPTION)}">
<meta property="og:url" content="{SITE}">
<meta property="og:image" content="{SITE}og-image.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{esc(TITLE)}">
<meta property="og:locale" content="en_US">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{esc(PAGE_TITLE)}">
<meta name="twitter:description" content="{esc(DESCRIPTION)}">
<meta name="twitter:image" content="{SITE}og-image.png">
<script type="application/ld+json">{structured_data(data_count)}</script>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&family=Noto+Sans+Bengali:wght@400;500&display=swap" rel="stylesheet">
<link rel="icon" href="/favicon.ico" sizes="any">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="stylesheet" href="style.css">
<style>{highlight_css()}</style>
</head>
<body>
<header class="top"><div class="bar">
<a class="brand" href="#overview"><span class="logo">বা→En</span><span>Bengali MT · LLM routing</span></a>
<nav class="nav">{nav}</nav>
<div class="actions"><a class="btn small solid" href="downloads/thesis-reproduction.zip">Code ↓</a>
<button id="theme" class="btn small icon" aria-label="Toggle color theme"><svg width="15" height="15" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M8 1.5a6.5 6.5 0 0 1 0 13z" fill="currentColor"/></svg></button></div>
</div></header>
<main>{sections}</main>
<footer><span>© 2026 <a href="{HOME}" rel="author">Sagnik Das</a> · Master’s thesis, University of Technology Nuremberg · <a href="{HOME}">sagnikdas.com</a></span><span>Every number on this page is generated from the released data.</span></footer>
<div id="tip" role="tooltip"></div>
<script>{SCRIPT}</script>
</body>
</html>
"""


def main():
    figures = PUBLIC / "figures"
    if figures.exists():
        shutil.rmtree(figures)
    shutil.copytree(RESULTS / "figures", figures)
    sizes, data_rows, data_count, data_total = downloads()
    checked, failures = verify.check()
    (PUBLIC / "notebook.html").unlink(missing_ok=True)
    sections = (hero(checked, failures) + explorer() + measures() + rq1_section() + rq2_section() + rq3_section()
                + reproduce_section(checked, failures, sizes, data_count, data_total) + notebook_section(notebook_html())
                + data_section(data_rows, data_count, data_total) + cite_section())
    (PUBLIC / "index.html").write_text(page(sections, data_count), encoding="utf-8")
    write_seo_files(datetime.date.today().isoformat())
    largest = max(path.stat().st_size for path in PUBLIC.rglob("*") if path.is_file())
    assert largest < 25 * 2**20, largest
    print(f"site written to {PUBLIC}; {checked - len(failures)}/{checked} values verified; largest file {largest / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
