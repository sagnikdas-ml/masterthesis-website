# Reproduction package

*Evaluating Machine Translation to English for Bengali NLP with Large Language Models*, master’s thesis,
University of Technology Nuremberg, 2026.

This package recomputes every table, figure and statistic of Chapter 5 and Appendix A.1 from the released experiment
outputs. It runs on a CPU in about a minute and does not call any language model.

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
- `run_all.py` writes `results/tables/*.csv`, `results/summary.json` and `results/figures/*.{png,svg}`.
- `verify.py` compares the recomputed values with the numbers printed in the thesis and exits non-zero on any mismatch.
- `experiment_results_fulldata.ipynb` walks through RQ1–RQ3 in thesis order; open it with `jupyter notebook`.

Set `THESIS_DATA=/path/to/data` to use a data folder elsewhere.

## Contents

| Path | Purpose |
|---|---|
| `thesis/data.py` | Data access and checksum verification |
| `thesis/stats.py` | Paired source-cluster bootstrap, exact McNemar test, Holm adjustment |
| `thesis/rq1.py` | Tables 5.1–5.4, harmonised categories (Table 4.2, Figure 5.2), Appendix A.1 |
| `thesis/banglamath.py` | BanglaMATH survey judgements and annotator agreement (Table 5.6) |
| `thesis/rq2.py` | Human evaluation (Table 5.7), complexity associations, round trip, interventions (Figure 5.3), language mix |
| `thesis/rq3.py` | Split (Table 4.3), reference routers (Tables 5.8, 5.9), tree rules (Figure 5.5), prompt-only, cleaned sample, controls |
| `thesis/figures.py` | Figures 5.1–5.5 |
| `pipeline/` | The GPU/API experiment scripts that produced the data, see `pipeline/README.md` |

## Statistical protocol

- RQ1 and the main router comparisons: 5,000 paired bootstrap draws over source-prompt clusters (seed 20261101), exact
  McNemar test on one item per Bengali source, Holm adjustment within each family (15 RQ1, 18 RQ2 interventions,
  4 reference routers).
- Complexity associations: training-split bins, validation evaluation, 5,000 item-cluster draws (seed 20261029).
- Prompt-only routers: 2,000 source-cluster draws (seed 17). Language-mix interventions: 2,000 item draws (seed 20261103).
- Routers: hyperparameters, cut-offs and method choices are frozen on validation before the test split is scored once.
  The test split was inspected during earlier development, so all router test results are exploratory.

## Not recomputed here

- Table 5.5 (BanglaMATH correctness percentages): based on annotator correctness judgements that are not part of the
  released survey export. The released survey supports Table 5.6.
- The round-trip AUC on the human-reviewed items (Section 5.3.2) is not part of the released tables.
