# masterthesis.sagnikdas.com

Static reproducibility site for the master’s thesis *Evaluating Machine Translation to English for Bengali NLP with
Large Language Models*. It is served by Cloudflare Workers static assets from `public/`.

| Path | Contents |
|---|---|
| `public/` | The deployed site: `index.html`, figures, downloads, and `data/` (released Parquet tables, every file < 25 MiB) |
| `reproduce/` | Downloadable reproduction package (analysis code, notebook, pipeline scripts) |
| `tools/build_data.py` | Converts the experiment outputs in the thesis repository into `public/data/` |
| `tools/vendor_pipeline.py` | Copies the experiment scripts into `reproduce/pipeline/` without comments |
| `tools/build_notebook.py` | Builds and executes `reproduce/experiment_results_fulldata.ipynb` |
| `tools/build_site.py` | Renders `public/index.html` from the computed results and packs the downloads |
| `tools/check_comments.py` | Fails if any Python file or notebook code cell contains a comment or docstring |

## Rebuild

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r reproduce/requirements.txt
python tools/build_data.py --source /path/to/Master-Thesis-Experiments
python tools/vendor_pipeline.py --source /path/to/Master-Thesis-Experiments
cd reproduce && python run_all.py && python verify.py && cd ..
python tools/build_notebook.py
python tools/check_comments.py
python tools/build_site.py
```

`build_data.py` needs the Git LFS files of the thesis repository (`git lfs pull`).

## Preview and deploy

```bash
python -m http.server --directory public 8000
npx wrangler deploy
```

`wrangler.jsonc` attaches the Worker to the custom domain `masterthesis.sagnikdas.com`; the `sagnikdas.com` zone must be
on the same Cloudflare account.
