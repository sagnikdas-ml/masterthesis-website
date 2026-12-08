import html
import re
import json
import shutil
import zipfile
from pathlib import Path

import nbformat
import pandas as pd
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
REPRODUCE = ROOT / "reproduce"
RESULTS = REPRODUCE / "results"
PUBLIC = ROOT / "public"
MODELS = {"gemma4-12b": "Gemma 4 12B", "qwen3-8b": "Qwen3 8B", "tiny-aya-fire": "Tiny Aya Fire",
          "claude-haiku-4.5": "Claude Haiku 4.5"}
BENCHMARKS = {"belebele": "Belebele", "bennumeval": "BenNumEval", "bluck": "BLUCK", "bnmmlu": "BnMMLU"}
ROUTERS = {"pareto_tree": "Decision tree", "random_forest": "Random forest"}
CODE_EXCLUDE = {"data", "results", "__pycache__", ".ipynb_checkpoints"}


def table(name):
    return pd.read_csv(RESULTS / "tables" / f"{name}.csv")


def ci(g, lo, hi):
    return f"{g:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def p(value):
    return "n/a" if pd.isna(value) else "&lt;0.001" if value < .001 else f"{value:.3f}"


def render(frame, numeric=()):
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in frame.columns)
    rows = []
    for record in frame.itertuples(index=False):
        cells = []
        for column, value in zip(frame.columns, record):
            text = value if isinstance(value, str) and value.startswith("&") else html.escape(str(value))
            cls = ' class="num"' if column in numeric or isinstance(value, (int, float)) else ""
            cells.append(f"<td{cls}>{text}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def figure(name, caption):
    return (f'<figure><a href="figures/{name}.svg"><img src="figures/{name}.png" alt="{html.escape(caption)}" loading="lazy"></a>'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def rq1_section():
    t = table("rq1_benchmarks")
    view = pd.DataFrame({
        "Benchmark": t.benchmark.map(BENCHMARKS), "Model": t.model.map(MODELS), "n": t.n,
        "DP %": t.dp.round(2), "MTBP %": t.mtbp.round(2), "Oracle %": t.oracle.round(2),
        "MTBP−DP pp [95% CI]": [ci(*v) for v in zip(t.mtbp_minus_dp, t.ci_low, t.ci_high)],
        "Holm p": t.p_holm.map(p), "Rescues": t.rescues, "Harms": t.harms,
    }).sort_values(["Benchmark", "Model"])
    c = table("rq1_categories")
    c = c[c.eligible].sort_values("delta", ascending=False)
    cats = pd.DataFrame({"Category": c.family, "Distinct items": c.distinct_items_valid, "Models": c.models,
                         "Balanced DP %": c.dp.round(2), "Balanced MTBP %": c.mt.round(2),
                         "MTBP−DP pp": c.delta.round(2), "Models favouring MTBP / DP":
                         [f"{a} / {b}" for a, b in zip(c.models_favour_mtbp, c.models_favour_dp)]})
    a = table("banglamath_agreement")
    agreement = pd.DataFrame({"Model": a.model.map(MODELS), "Overlap": a.overlap, "Assessable": a.assessable_overlap,
                              "Exact agreement %": a.exact_agreement.round(2), "Cohen κ": a.cohen_kappa.round(3)})
    significant = int((t.p_holm < .05).sum())
    return f"""
<section id="rq1"><h2>RQ1 · Does translating Bengali into English during inference improve the output?</h2>
<p>Each model answers every benchmark item twice: directly in Bengali (DP) and after Sarvam Translate has turned the prompt into English (MTBP).
The oracle picks whichever answer is correct. {significant} of {len(t)} MTBP−DP differences are significant after Holm adjustment
(source-cluster bootstrap CIs, exact McNemar tests on one item per source).</p>
{figure("fig5_1_oracle_vs_dp", "Figure 5.1 – DP, MTBP and oracle accuracy per benchmark and model (full data).")}
<details open><summary>Tables 5.1–5.4: full-benchmark results</summary>{render(view)}</details>
<h3>Harmonised prompt categories (Section 5.2)</h3>
{figure("fig5_2_categories", "Figure 5.2 – Balanced MTBP−DP difference per harmonised category; markers show single models.")}
<details><summary>Eligible categories (≥100 distinct items, ≥3 models)</summary>{render(cats)}</details>
<h3>BanglaMATH annotator agreement (Table 5.6)</h3>{render(agreement)}
<p class="note">Table 5.5 (BanglaMATH correctness percentages) comes from annotator correctness judgements that are not part of the released survey
export; the released survey contains the blinded pairwise DP-vs-MTBP preferences used for Table 5.6.</p>
</section>"""


def rq2_section():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    h = table("rq2_human")
    human = pd.DataFrame({"Assessment": h["item"], "Judgement": h.judgement, "Reviewer 1": h["Reviewer 1"], "Reviewer 2": h["Reviewer 2"]})
    i = table("rq2_interventions")
    interventions = pd.DataFrame({"Model": i.model.map(MODELS), "Edit": i.label, "n": i.n,
                                  "Original %": i.before.round(2), "Edited %": i.after.round(2),
                                  "Effect pp [95% CI]": [ci(*v) for v in zip(i.gain, i.lo, i.hi)],
                                  "Rescues": i.rescues, "Harms": i.harms, "Holm p": i.p_holm.map(p)})
    m = table("rq2_language_mix")
    mix = pd.DataFrame({"Model": m.model.map(MODELS), "Change": m.label, "n": m.n,
                        "Effect pp [95% CI]": [ci(*v) for v in zip(m.gain, m.lo, m.hi)], "Rescues": m.rescues, "Harms": m.harms})
    x = table("rq2_complexity")
    x = x[x.groupby(["model", "measurement"]).bucket.transform(lambda b: b.isin([b.min(), b.max()]))]
    complexity = pd.DataFrame({"Model": x.model.map(MODELS), "Measurement": x.measurement, "Training bin": x.bin, "n": x.n,
                               "MTBP−DP pp [95% CI]": [ci(*v) for v in zip(x.gain, x.lo, x.hi)]})
    rt = summary["rq2_roundtrip"]
    return f"""
<section id="rq2"><h2>RQ2 · How much do translation errors affect the final output?</h2>
<h3>Human evaluation of 50 translated prompts (Table 5.7)</h3>
<p>Reviewer 1 is the primary reference. Exact agreement on meaning preservation: {summary['rq2_meaning_agreement']:.0f}%.
Artifact tags can co-occur.</p>{render(human)}
<h3>Controlled artifact experiments (Figure 5.3)</h3>
<p>750 clean training prompts edited one way at a time; effect = edited MTBP − original MTBP on the same items (Holm over 18 comparisons,
including the two instruction-language controls).</p>
{figure("fig5_3_interventions", "Figure 5.3 – Effect of controlled translation edits on MTBP accuracy.")}
<details><summary>All 18 comparisons</summary>{render(interventions)}</details>
<h3>Untranslated Bengali restored inside English prompts</h3>{render(mix)}
<h3>Surface complexity (validation associations, Section 5.3.2)</h3>
<details><summary>Lowest and highest training-defined bins</summary>{render(complexity)}</details>
<p>Round-trip translation: {rt['sample']:,} sampled prompts, {rt['generated']:,} back-translations, {rt['usable']:,} usable for lexical comparison
({rt['not_bengali']:,} not predominantly Bengali, {rt['empty_stems']:,} empty stems).</p>
</section>"""


def rq3_section():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    s = table("rq3_split")
    r = table("rq3_reference_routers")
    routers = pd.DataFrame({"Model": r.model.map(MODELS), "Router": r.method.map(ROUTERS), "DP %": r.before.round(2),
                            "MTBP %": r.mtbp.round(2), "Router %": r.after.round(2), "Oracle %": r.oracle.round(2),
                            "Gain vs DP pp [95% CI]": [ci(*v) for v in zip(r.gain, r.lo, r.hi)],
                            "Captured %": r.captured.round(1), "To MTBP %": r.to_mtbp.round(1), "Holm p": r.p_holm.map(p)})
    b = table("rq3_per_benchmark")
    bench = pd.DataFrame({"Model": b.model.map(MODELS), "Benchmark": b.benchmark.map(BENCHMARKS), "n": b.n, "DP": b.dp.round(2),
                          "MTBP": b.mtbp.round(2), "Tree": b.tree.round(2), "Forest": b.forest.round(2), "Oracle": b.oracle.round(2)})
    po = table("rq3_prompt_only")
    prompt = pd.DataFrame({"Model": po.model.map(MODELS), "Inputs": po.regime.map({"bn_only": "BN-only", "bn_en": "BN+EN"}),
                           "Router": po.method.map(ROUTERS), "Gain vs DP pp [95% CI]": [ci(*v) for v in zip(po.gain, po.lo, po.hi)],
                           "To MTBP %": po.to_mtbp.round(1), "Validation-selected": po.validation_selected.map({True: "yes", False: ""})})
    cl = table("rq3_cleaned")
    cleaned = pd.DataFrame({"Model": cl.model.map(MODELS), "Router": cl.method.map(ROUTERS), "Arm (validation-selected)": cl.arm,
                            "n": cl.n, "Gain vs DP pp [95% CI]": [ci(*v) for v in zip(cl.gain, cl.lo, cl.hi)]})
    check = table("rq3_saved_router_check").dropna(subset=["matches_stored_routes"])
    matched = bool(check.matches_stored_routes.astype(bool).all())
    rules = "".join(f"<h4>{MODELS[m]}</h4><pre>{html.escape(t)}</pre><p>Validation: {summary['rq3_routed'][m]['routed']:,} prompts routed to MTBP, "
                    f"{summary['rq3_routed'][m]['rescues']} rescues, {summary['rq3_routed'][m]['harms']} harms.</p>"
                    for m, t in summary["rq3_tree_rules"].items())
    return f"""
<section id="rq3"><h2>RQ3 · Can a router choose between DP and MTBP per prompt?</h2>
<p>Source-disjoint split per model (Table 4.3). Routers are trained on training prompts where DP and MTBP disagree, every choice is
frozen on validation, and the test set is scored once. The test split was inspected in earlier work, so test results are exploratory.</p>
{render(s.rename(columns={s.columns[0]: "Benchmark"}))}
{figure("fig5_4_routers", "Figure 5.4 – DP, decision tree, random forest and oracle on the 4,684 test prompts per model.")}
{render(routers)}
<p class="note">Re-applying the released router files to the released features reproduces the stored test routes: <strong>{"yes" if matched else "no"}</strong>.</p>
<h3>Selected decision trees (Figure 5.5)</h3>
{figure("fig5_5_trees", "Figure 5.5 – Selected decision trees (values: training disagreements [DP correct, MTBP correct]).")}
{rules}
<details><summary>Table 5.9: per-benchmark test accuracy</summary>{render(bench)}</details>
<h3>Prompt-only routers (Section 5.4.5)</h3>{render(prompt)}
<h3>Cleaned historical sample (Section 5.4.6)</h3>{render(cleaned)}
</section>"""


def zip_dir(target, source, base, exclude=CODE_EXCLUDE):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            staged = relative.parts[0] == "pipeline" and path.suffix not in {".py", ".md", ".txt"}
            if path.is_file() and not (set(relative.parts) & exclude) and path.suffix != ".pyc" and not staged:
                archive.write(path, f"{base}/{path.relative_to(source).as_posix()}")


def notebook_page():
    notebook = nbformat.read(REPRODUCE / "experiment_results_fulldata.ipynb", as_version=4)
    exporter = HTMLExporter(template_name="lab")
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    body, _ = exporter.from_notebook_node(notebook)
    body = re.sub(r'<script[^>]*src="https://cdnjs[^"]*"[^>]*>\s*</script>', "", body)
    body = re.sub(r"<!-- Load mathjax -->.*?<!-- End of mathjax configuration -->", "", body, flags=re.S)
    banner = ('<div style="font:15px system-ui,sans-serif;padding:.8rem 1.2rem;background:#1d2433;color:#fff">'
              '<a href="/" style="color:#9cc1ff">\u2190 Back to the reproducibility page</a> \u00b7 '
              'Executed notebook <code>experiment_results_fulldata.ipynb</code> \u00b7 '
              '<a href="downloads/experiment_results_fulldata.ipynb" style="color:#9cc1ff">Download .ipynb</a></div>')
    body = body.replace("<title>Notebook</title>", "<title>Reproduction notebook \u00b7 Bengali MT thesis</title>", 1)
    start = body.index(">", body.index("<body")) + 1
    (PUBLIC / "notebook.html").write_text(body[:start] + banner + body[start:], encoding="utf-8")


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
    sizes = {p.name: p.stat().st_size / 2**20 for p in folder.iterdir()}
    total = sum(e["bytes"] for e in manifest["files"]) / 2**20
    return sizes, rows, len(manifest["files"]), total


def page(body, sizes, data_rows, data_count, data_total):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluating Machine Translation to English for Bengali NLP with LLMs · reproducibility</title>
<meta name="description" content="Code, data and results to reproduce the master's thesis on machine-translation-based prompting for Bengali.">
<link rel="stylesheet" href="style.css">
</head>
<body>
<header>
<p class="kicker">Master’s thesis · University of Technology Nuremberg · 2026</p>
<h1>Evaluating Machine Translation to English for Bengali NLP with Large Language Models</h1>
<p class="author">Sagnik Das</p>
<nav><a href="#reproduce">Reproduce</a><a href="notebook.html">Notebook</a><a href="#rq1">RQ1</a><a href="#rq2">RQ2</a><a href="#rq3">RQ3</a><a href="#data">Data</a></nav>
</header>
<main>
<section id="abstract"><h2>Summary</h2>
<p>Large language models perform considerably worse in Bengali than in English. This thesis tests whether translating Bengali prompts into
English (machine-translation-based prompting, <strong>MTBP</strong>) improves answers compared with direct prompting in Bengali
(<strong>DP</strong>), how translation errors affect the answers, and whether an interpretable router can choose between both strategies per prompt.
Models: Gemma 4 12B, Qwen3 8B, Tiny Aya Fire, Claude Haiku 4.5. Benchmarks: BnMMLU, BLUCK, BenNumEval, Belebele, BanglaMATH.
Translator: Sarvam Translate.</p>
<p>Every table and figure on this page is generated by the downloadable code from the released data.</p>
</section>
<section id="reproduce"><h2>Reproduce the results</h2>
<p>The notebook <code>experiment_results_fulldata.ipynb</code> walks through RQ1, RQ2 and RQ3 in thesis order, with the code
and its executed output. <a href="notebook.html"><strong>Read the executed notebook in the browser \u2192</strong></a></p>
<div class="cards">
<a class="card" href="notebook.html"><strong>View notebook online</strong><span>Rendered with code and outputs</span></a>
<a class="card" href="downloads/thesis-reproduction.zip"><strong>Code + notebook</strong><span>thesis-reproduction.zip · {sizes['thesis-reproduction.zip']:.1f} MiB</span></a>
<a class="card" href="downloads/experiment_results_fulldata.ipynb"><strong>Download notebook (.ipynb)</strong><span>experiment_results_fulldata.ipynb · {sizes['experiment_results_fulldata.ipynb']:.1f} MiB</span></a>
<a class="card" href="downloads/thesis-results.zip"><strong>Computed tables + figures</strong><span>thesis-results.zip · {sizes['thesis-results.zip']:.1f} MiB</span></a>
</div>
<pre><code>unzip thesis-reproduction.zip &amp;&amp; cd thesis-reproduction
python -m venv .venv &amp;&amp; . .venv/bin/activate
pip install -r requirements.txt
python fetch_data.py
python run_all.py
python verify.py
jupyter notebook experiment_results_fulldata.ipynb</code></pre>
<p><code>fetch_data.py</code> downloads the {data_count} data files ({data_total:.0f} MiB) listed below and checks their SHA-256 hashes.
<code>run_all.py</code> recomputes every table and figure on a laptop CPU in under a minute; <code>verify.py</code> compares them with the values printed in the thesis.
The GPU stages (translation, answering, letter-probability scoring, back-translation) and the router training scripts are in
<code>pipeline/</code>; see <code>pipeline/README.md</code>.</p>
</section>
{body}
<section id="data"><h2>Released data</h2>
<p>All files are Apache Parquet (zstd) with every column stored as text, exactly as written by the experiments. <code>manifest.json</code>
records each file’s hash and the hash of the original experiment output it was converted from.</p>
<details><summary>{data_count} files · <a href="data/manifest.json">manifest.json</a></summary>
<div class="scroll"><table><thead><tr><th>File</th><th>MiB</th><th>Rows</th><th>SHA-256</th></tr></thead><tbody>{data_rows}</tbody></table></div></details>
<p class="note">The benchmark items are redistributed only as needed to reproduce the analysis; please cite and respect the licences of
BnMMLU, BLUCK, BenNumEval, Belebele and BanglaMATH. Human-review identities are anonymised.</p>
</section>
</main>
<footer><p>© 2026 Sagnik Das · All router test results are exploratory because the test split was inspected during development.</p></footer>
</body>
</html>
"""


def main():
    figures = PUBLIC / "figures"
    if figures.exists():
        shutil.rmtree(figures)
    shutil.copytree(RESULTS / "figures", figures)
    sizes, data_rows, data_count, data_total = downloads()
    notebook_page()
    body = rq1_section() + rq2_section() + rq3_section()
    (PUBLIC / "index.html").write_text(page(body, sizes, data_rows, data_count, data_total), encoding="utf-8")
    largest = max(p.stat().st_size for p in PUBLIC.rglob("*") if p.is_file())
    assert largest < 25 * 2**20, largest
    print(f"site written to {PUBLIC}; largest file {largest / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
