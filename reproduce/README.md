# Reproduction package

*Evaluating Machine Translation to English for Bengali NLP with Large Language Models*, master’s thesis,
University of Technology Nuremberg, 2026.

This package recomputes the tables, figures and statistics of Chapter 5 and Appendix A from the released experiment
outputs, including the BanglaMATH accuracies (see below). It runs on a CPU in about a minute and does not call any language model.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python fetch_data.py
python run_all.py
python verify.py
```

- `fetch_data.py` downloads the data files into `data/` and checks each SHA-256 hash against `manifest.json`.
  An HTTP 403 means the request was blocked; the script now sends a User-Agent header.
- `run_all.py` writes `results/tables/*.csv`, `results/summary.json` and `results/figures/*.{png,svg}`.
- `verify.py` compares the recomputed values with the numbers printed in the thesis and exits non-zero on any mismatch.
- `experiment_results_fulldata.ipynb` walks through RQ1–RQ3 in thesis order; open it with `jupyter notebook`.

Set `THESIS_DATA=/path/to/data` to use a data folder elsewhere.

## Contents

| Path | Purpose |
|---|---|
| `thesis/data.py` | Data access and checksum verification |
| `thesis/stats.py` | Paired source-cluster bootstrap, exact McNemar test, Holm adjustment |
| `thesis/rq1.py` | Tables 5.1 and A.4, harmonized categories (Table 4.2, Figure 5.2, Table A.5), cleaned sample (Table A.1) |
| `thesis/banglamath.py` | BanglaMATH survey judgments, accuracies and annotator agreement (Table 5.2) |
| `thesis/rq2.py` | Human evaluation (Table 5.3, Figure 5.3), clean translations and automatic checks (Figure 5.4), round trip (Figure 6.3, in Chapter 6, Discussion), controlled errors (Figure 5.5), language mix, complexity associations |
| `thesis/rq3.py` | Split (Table 4.3), reference routers (Figure 5.6, Table 6.2), per benchmark (Figure 5.7, Table 6.3; both router tables are in Chapter 6, Discussion), tree leaves (Table A.6), ablations (Tables 5.5, A.7), prompt-only, cleaned sample, controls |
| `thesis/figures.py` | Figures 5.1–5.6 and 6.3, and the supplementary decision-tree diagram |
| `pipeline/` | The GPU/API experiment scripts that produced the data, see `pipeline/README.md` |

## Statistical protocol

- RQ1 and the main router comparisons: 5,000 paired bootstrap draws over source-prompt clusters (seed 20261101), exact
  McNemar test on one item per Bengali source, Holm adjustment within each family (15 RQ1, 18 RQ2 interventions,
  4 reference routers).
- Complexity associations: training-split bins, validation evaluation, 5,000 item-cluster draws (seed 20261029).
- Prompt-only routers: 2,000 source-cluster draws (seed 17). Language-mix interventions: 2,000 item draws (seed 20261103).
- Routers: hyperparameters, cut-offs and method choices are frozen on validation before the test split is scored once.
  The test split was inspected during earlier development, so all router test results are exploratory.

## BanglaMATH accuracies

- BanglaMATH DP / MTBP / oracle accuracies (Table 5.2): 50 problems were sampled per model; the accuracies are derived
  from the released annotator judgments (better or tied = correct; oracle = assessable share), averaged over two
  annotators, and recomputed by `banglamath.accuracy()`. A tie counts as correct and cannot assess as incorrect for both
  strategies, so these accuracies are only approximate and not directly comparable with the other benchmarks.
