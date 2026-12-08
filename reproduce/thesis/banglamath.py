import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from . import data

BLINDED = {"Model A": "qwen3-8b", "Model B": "gemma4-12b", "Model C": "tiny-aya-fire"}
CANNOT = "Cannot assess"


def judgements():
    survey = data.table("rq1/banglamath/survey.parquet")
    rows = []
    for record in survey.itertuples():
        for label, choice in json.loads(record.pairwise_json).items():
            rows.append({"reviewer": record.reviewer_id, "sample_id": record.sample_id,
                         "model": BLINDED[label], "judgement": choice})
    return pd.DataFrame(rows)


def preference_counts():
    j = judgements()
    return j.pivot_table(index=["model", "reviewer"], columns="judgement", values="sample_id",
                         aggfunc="count", fill_value=0)


def agreement():
    j = judgements().pivot_table(index=["model", "sample_id"], columns="reviewer", values="judgement", aggfunc="first")
    rows = []
    for model, g in j.groupby(level="model"):
        assessable = g[(g.reviewer1 != CANNOT) & (g.reviewer2 != CANNOT)]
        rows.append({"model": model, "overlap": len(g), "assessable_overlap": len(assessable),
                     "exact_agreement": 100 * (assessable.reviewer1 == assessable.reviewer2).mean(),
                     "cohen_kappa": cohen_kappa_score(assessable.reviewer1, assessable.reviewer2)})
    return pd.DataFrame(rows).set_index("model").loc[["gemma4-12b", "qwen3-8b", "tiny-aya-fire"]].reset_index()


def responses():
    sample = data.table("rq1/banglamath/sample.parquet")
    out = []
    for model in BLINDED.values():
        frame = data.table(f"rq1/banglamath/{model}.parquet")
        out.append(frame.assign(model=model))
    return sample, pd.concat(out, ignore_index=True)
