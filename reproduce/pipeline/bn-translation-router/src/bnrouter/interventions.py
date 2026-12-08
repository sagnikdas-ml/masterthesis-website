from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT
from .research import RUN, bootstrap_mean
from .research_features import question_options

OUT = REPO_ROOT / "runs/rq2_interventions"
LETTERS = "ABCD"


def rotate_prompt(text: str, rotation: int, bengali: bool) -> str:
    question, options = question_options(text)
    if set(options) != set(LETTERS):
        raise ValueError("Option-order experiment requires exactly A-D")
    values = [options[x] for x in LETTERS]
    values = values[rotation:] + values[:rotation]
    instruction = "শুধু একটি অপশন লেবেল দিন: A, B, C, অথবা D।" if bengali else "Return only one option label: A, B, C, or D."
    return question + "\n\n" + "\n".join(f"{x}. {v}" for x, v in zip(LETTERS, values)) + "\n\n" + instruction


def rotated_gold(gold: str, rotation: int) -> str:
    return LETTERS[(LETTERS.index(gold) - rotation) % 4]


def prepare(out: Path = OUT, research: Path = RUN, per_stratum: int = 25) -> None:
    W = pd.read_csv(research / "population_signals.csv")
    W = W[(W.version == "v2") & (W.split == "val")].copy()
    W["stratum"] = np.select([W.delta.eq(-1), W.delta.eq(1)], ["harm", "rescue"], default="neutral")
    selected = W.groupby(["model", "benchmark", "stratum"], group_keys=False).apply(
        lambda d: d.sample(min(len(d), per_stratum), random_state=20261024), include_groups=False)
    keys = set(selected.item_key)
    items = pd.read_csv(research / "items_v2.csv", dtype=str, keep_default_na=False)
    items = items[items.item_key.isin(keys)].sort_values("item_key")
    groups = W.pivot(index="item_key", columns="model", values="stratum")
    rows, excluded = [], []
    for item in items.itertuples():
        try:
            for rotation in range(4):
                direct = rotate_prompt(item.direct_prompt, rotation, True)
                mt = rotate_prompt(item.mt_prompt, rotation, False)
                rows.append({"item_key": f"{item.item_key}::rotation{rotation}", "base_item_key": item.item_key,
                             "benchmark": item.benchmark, "rotation": rotation,
                             "gold": rotated_gold(item.gold, rotation), "original_gold": item.gold,
                             "direct_prompt": direct, "mt_prompt": mt,
                             **{f"original_group_{m}": groups.loc[item.item_key, m] for m in groups.columns}})
        except ValueError as exc:
            excluded.append({"item_key": item.item_key, "reason": str(exc)})
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "input.csv", index=False)
    pd.DataFrame(excluded, columns=["item_key", "reason"]).to_csv(out / "excluded.csv", index=False)
    (out / "design.json").write_text(json.dumps({"sample": "v2 validation only, benchmark x original outcome x model enriched",
        "seed": 20261024, "per_stratum": per_stratum, "n_unique": len(rows)//4, "n_prompts": len(rows),
        "conditions": ["direct", "mt", "direct_en_instruction", "mt_bn_instruction"],
        "rotation": "all four cyclic orders; gold remapped; both languages reordered identically",
        "interpretation": "order perturbation and full factorial language controls; no population prevalence claims",
        "sampling_groups": "original_group columns describe original model outcomes, not perturbed outcomes"}, indent=2))
    print(f"prepared {len(rows)//4} items, {len(rows)} order variants; excluded {len(excluded)}", flush=True)


def analyse(out: Path = OUT) -> None:
    inp = pd.read_csv(out / "input.csv")
    summaries, factorial, stability, paired = [], [], [], []
    for path in sorted(out.glob("*/logprobs.csv")):
        if not (path.parent / ".complete").exists():
            continue
        model = path.parent.name
        d = pd.read_csv(path).merge(inp, on="item_key", validate="many_to_one")
        expected = len(inp) * 4
        if len(d) != expected or d.duplicated(["item_key", "condition"]).any():
            raise ValueError(f"Incomplete intervention scores: {path}")
        d["correct"] = d.pred.eq(d.gold).astype(int)
        d["mapped_prediction"] = [LETTERS[(LETTERS.index(p)+r)%4] for p,r in zip(d.pred,d.rotation)]
        d["original_group"] = d[f"original_group_{model}"]
        for (benchmark, group, condition), s in d.groupby(["benchmark", "original_group", "condition"]):
            item = s.groupby("base_item_key").agg(correct=("correct", "mean"), all_correct=("correct", "min"),
                                                   n_predictions=("mapped_prediction", "nunique"))
            stability.append({"model": model, "benchmark": benchmark, "original_group": group, "condition": condition,
                              "n_items": len(item), "accuracy_all_orders": 100*item.correct.mean(),
                              "always_correct_pct": 100*item.all_correct.mean(),
                              "invariant_answer_pct": 100*item.n_predictions.eq(1).mean()})
        zero = d[d.rotation==0]
        w = zero.pivot(index="base_item_key", columns="condition", values="correct")
        meta = zero.drop_duplicates("base_item_key").set_index("base_item_key")[["benchmark", "original_group"]]
        w = w.join(meta)
        for (benchmark, group), s in w.groupby(["benchmark", "original_group"]):
            effects = {"question_EN_under_BN_instruction": s.mt_bn_instruction-s.direct,
                       "question_EN_under_EN_instruction": s.mt-s.direct_en_instruction,
                       "instruction_EN_under_BN_question": s.direct_en_instruction-s.direct,
                       "instruction_EN_under_EN_question": s.mt-s.mt_bn_instruction,
                       "interaction": s.mt-s.mt_bn_instruction-s.direct_en_instruction+s.direct}
            for name, values in effects.items():
                lo,hi=bootstrap_mean(100*values.to_numpy())
                factorial.append({"model":model,"benchmark":benchmark,"original_group":group,"effect":name,
                                  "n_items":len(s),"effect_pp":100*values.mean(),"ci_low":lo,"ci_high":hi})
        for (condition,rotation),s in d.groupby(["condition","rotation"]):
            summaries.append({"model":model,"condition":condition,"rotation":rotation,"n":len(s),"accuracy":100*s.correct.mean()})
        wide=d.pivot(index=["base_item_key","rotation"],columns="condition",values="correct")
        for rotation,s in wide.groupby(level="rotation"):
            paired.append({"model":model,"rotation":rotation,"n":len(s),"DP":100*s.direct.mean(),"MT":100*s.mt.mean(),
                           "oracle":100*np.maximum(s.direct,s.mt).mean(),
                           "harm_pct":100*((s.direct==1)&(s.mt==0)).mean(),"rescue_pct":100*((s.direct==0)&(s.mt==1)).mean()})
    pd.DataFrame(summaries).to_csv(out/"accuracy_by_order.csv",index=False)
    pd.DataFrame(factorial).to_csv(out/"factorial_language_effects.csv",index=False)
    pd.DataFrame(stability).to_csv(out/"answer_stability.csv",index=False)
    pd.DataFrame(paired).to_csv(out/"paired_order_outcomes.csv",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","analyse"])
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--research",type=Path,default=RUN)
    p.add_argument("--per-stratum",type=int,default=25)
    a=p.parse_args()
    if a.action=="prepare": prepare(a.out,a.research,a.per_stratum)
    else: analyse(a.out)


if __name__=="__main__": main()
