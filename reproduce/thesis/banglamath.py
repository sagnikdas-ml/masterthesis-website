import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from . import data

BLINDED = {"Model A": "qwen3-8b", "Model B": "gemma4-12b", "Model C": "tiny-aya-fire"}
CANNOT = "Cannot assess"
TIE = "Tie / equally good"
DP_BETTER = "Direct Bengali input is better"
MT_BETTER = "English MT input is better"


def judgments():
    survey = data.table("rq1/banglamath/survey.parquet")
    rows = []
    for record in survey.itertuples():
        for label, choice in json.loads(record.pairwise_json).items():
            rows.append({"reviewer": record.reviewer_id, "sample_id": record.sample_id,
                         "model": BLINDED[label], "judgment": choice})
    return pd.DataFrame(rows)


def preference_counts():
    j = judgments()
    return j.pivot_table(index=["model", "reviewer"], columns="judgment", values="sample_id",
                         aggfunc="count", fill_value=0)


def agreement():
    j = judgments().pivot_table(index=["model", "sample_id"], columns="reviewer", values="judgment", aggfunc="first")
    rows = []
    for model, g in j.groupby(level="model"):
        assessable = g[(g.reviewer1 != CANNOT) & (g.reviewer2 != CANNOT)]
        rows.append({"model": model, "overlap": len(g), "assessable_overlap": len(assessable),
                     "exact_agreement": 100 * (assessable.reviewer1 == assessable.reviewer2).mean(),
                     "cohen_kappa": cohen_kappa_score(assessable.reviewer1, assessable.reviewer2)})
    return pd.DataFrame(rows).set_index("model").loc[["gemma4-12b", "qwen3-8b", "tiny-aya-fire"]].reset_index()



def accuracy():
    j = judgments()
    j = j.assign(dp=j.judgment.isin([DP_BETTER, TIE]), mtbp=j.judgment.isin([MT_BETTER, TIE]), oracle=j.judgment.ne(CANNOT))
    per_reviewer = 100 * j.groupby(["model", "reviewer"])[["dp", "mtbp", "oracle"]].mean()
    table = per_reviewer.groupby("model").mean()
    table["oracle_gain"] = table.oracle - table.dp
    table = table.join(agreement().set_index("model")[["assessable_overlap", "cohen_kappa"]])
    return table.loc[["gemma4-12b", "qwen3-8b", "tiny-aya-fire"]].reset_index()

def responses():
    sample = data.table("rq1/banglamath/sample.parquet")
    out = []
    for model in BLINDED.values():
        frame = data.table(f"rq1/banglamath/{model}.parquet")
        out.append(frame.assign(model=model))
    return sample, pd.concat(out, ignore_index=True)
