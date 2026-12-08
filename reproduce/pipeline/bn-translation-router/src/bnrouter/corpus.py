from __future__ import annotations

import glob
import json

import pandas as pd

from .config import BENCHMARKS, MODELS, MODEL_TRIALS, TRANSLATED_ROOT, outcome_files


def _task(frame: pd.DataFrame, benchmark: str) -> pd.Series:
    for column in ("task_type", "category", "subject_name"):
        if column in frame:
            return frame[column].fillna(benchmark).astype(str)
    return pd.Series(benchmark, index=frame.index)


def load_items(benchmark: str) -> pd.DataFrame:
    if benchmark == "bnmmlu":
        frame = pd.read_csv(outcome_files("bnmmlu")["qwen3-8b"])
        frame = frame.rename(columns={"mcq_prompt_bn": "source_bn", "translated_prompt_en": "en_text"})
    else:
        frame = pd.read_csv(TRANSLATED_ROOT / benchmark / "cleaned.csv")
        frame = frame.rename(columns={"source_prompt_bn": "source_bn", "translated_prompt_en": "en_text"})
    out = pd.DataFrame({
        "benchmark": benchmark,
        "sample_id": frame["sample_id"].astype(str),
        "task": _task(frame, benchmark).values,
        "source_bn": frame["source_bn"].fillna("").astype(str).values,
        "en_text": frame["en_text"].fillna("").astype(str).values,
        "translation_error": frame["translation_error"].fillna("").astype(str).values,
        "gold": frame["gold_answer"].astype(str).values,
    })
    out["mt_ok"] = (out.translation_error.str.strip() == "") & (out.en_text.str.strip() != "")
    return out.reset_index(drop=True)


def load_raw_segments(benchmark: str) -> pd.DataFrame:
    path = TRANSLATED_ROOT / benchmark / "raw.jsonl"
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            parts = record["parts"]
            rows.append({
                "benchmark": benchmark,
                "sample_id": str(record["sample_id"]),
                "en_text": " ".join(p.get("clean", "") for p in parts).strip(),
                "n_parts": len(parts),
                "n_part_errors": sum(bool(p.get("error")) for p in parts),
            })
    return pd.DataFrame(rows)


def load_outcomes(benchmark: str, model: str) -> pd.DataFrame:
    path = outcome_files(benchmark)[model]
    paths = sorted(glob.glob(str(path / "*_results.csv"))) if path.is_dir() else [path]
    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "evaluation_valid" in frame:
        frame = frame[frame["evaluation_valid"].fillna(True).astype(bool)]
    out = pd.DataFrame({
        "sample_id": frame["sample_id"].astype(str).values,
        "model": model,
        "en_text_model": frame["translated_prompt_en"].fillna("").astype(str).values,
        "mt_error_model": frame["translation_error"].fillna("").astype(str).values,
        "direct_correct": frame["direct_correct"].astype(bool).values,
    })
    mt_ok = out.mt_error_model.str.strip().eq("") & out.en_text_model.str.strip().ne("")
    out["mt_ok"] = mt_ok
    out["mt_correct"] = pd.array(
        [bool(c) if ok else pd.NA for c, ok in zip(frame["sarvam_correct"], mt_ok)], dtype="boolean"
    )
    return out


def load_labeled(benchmarks: list[str] | None = None, models: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for benchmark in benchmarks or BENCHMARKS:
        items = load_items(benchmark).drop(columns=["en_text", "translation_error", "mt_ok"])
        for model in models or list(MODELS):
            outcome = load_outcomes(benchmark, model).rename(
                columns={"en_text_model": "en_text", "mt_error_model": "translation_error"}
            )
            frames.append(items.merge(outcome, on="sample_id", how="inner"))
    labeled = pd.concat(frames, ignore_index=True)
    labeled["mt_correct"] = labeled["mt_correct"].astype("boolean")
    labeled["delta"] = pd.NA
    valid = labeled["mt_correct"].notna()
    labeled.loc[valid, "delta"] = labeled.loc[valid, "mt_correct"].astype(int) - labeled.loc[valid, "direct_correct"].astype(int)
    labeled["delta"] = labeled["delta"].astype("Int64")
    return labeled


def sample_for_backtranslation(labeled: pd.DataFrame, n_per_benchmark: int, seed: int) -> pd.DataFrame:
    items = labeled[labeled["mt_ok"]].copy()
    items["stratum"] = items.groupby(["benchmark", "sample_id"])["delta"].transform(
        lambda d: "harm" if (d == -1).any() else ("rescue" if (d == 1).any() else "neutral")
    )
    base = items.drop_duplicates(["benchmark", "sample_id"])
    parts = []
    per_stratum = max(1, n_per_benchmark // 3)
    for (benchmark, stratum), group in base.groupby(["benchmark", "stratum"]):
        take = min(len(group), per_stratum if stratum != "neutral" else max(per_stratum, n_per_benchmark - 2 * per_stratum))
        parts.append(group.sample(n=take, random_state=seed))
    sample = pd.concat(parts, ignore_index=True)
    sample["item_key"] = sample["benchmark"] + ":" + sample["sample_id"]
    return sample[["item_key", "benchmark", "sample_id", "stratum", "source_bn", "en_text"]].reset_index(drop=True)


def sample_for_resampling(labeled: pd.DataFrame, model: str, n_per_group: int, seed: int) -> pd.DataFrame:
    frame = labeled[(labeled["model"] == model) & labeled["mt_ok"] & labeled["delta"].notna()].copy()
    frame = frame[frame["gold"].str.strip().str.upper().isin(list("ABCD"))]
    frame["group"] = frame["delta"].map({-1: "harm", 1: "rescue", 0: "neutral"})
    parts = []
    for group, sub in frame.groupby("group"):
        parts.append(sub.sample(n=min(len(sub), n_per_group), random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    out["item_key"] = out["benchmark"] + ":" + out["sample_id"]
    out["direct_prompt"] = out["source_bn"]
    out["mt_prompt"] = out["en_text"]
    return out[["item_key", "benchmark", "sample_id", "group", "gold", "direct_prompt", "mt_prompt"]].reset_index(drop=True)
