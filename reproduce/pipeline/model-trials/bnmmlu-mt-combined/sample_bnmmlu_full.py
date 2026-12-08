from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PARQUET = REPO_ROOT / "benchmarks/BnMMLU/data/full/bnmmlu-full.parquet"
HARD_PARQUET = REPO_ROOT / "benchmarks/BnMMLU/data/hard/bnmmlu-hard.parquet"
OUTPUT_CSV = Path(__file__).resolve().parent / "data/bnmmlu_full_sample_20000.csv"
METADATA_JSON = OUTPUT_CSV.with_suffix(".metadata.json")
SAMPLE_SIZE = 20_000
SAMPLE_SEED = 20260803
STRATIFICATION_COLUMN = "subject_name"
VALID_LABELS = {"A", "B", "C", "D"}


def normalize_gold_answer(value: object) -> str:
    label = str(value).strip().upper()
    if label not in VALID_LABELS:
        raise ValueError(f"Unexpected correct_answer {value!r}; expected one of {sorted(VALID_LABELS)}")
    return label


def proportional_allocations(counts: pd.Series, target: int) -> pd.Series:
    if target > int(counts.sum()):
        raise ValueError(f"Sample size ({target:,}) exceeds source row count ({int(counts.sum()):,}).")
    quotas = counts * (target / counts.sum())
    allocation = quotas.astype(int)
    remaining = target - int(allocation.sum())
    order = sorted(counts.index, key=lambda name: (-(quotas[name] - allocation[name]), str(name)))
    for name in order[:remaining]:
        allocation[name] += 1
    if (allocation > counts).any():
        raise ValueError("A stratum was allocated more rows than it contains.")
    return allocation


def main() -> None:
    if not SOURCE_PARQUET.is_file():
        raise FileNotFoundError(f"Source parquet not found: {SOURCE_PARQUET}")
    if not HARD_PARQUET.is_file():
        raise FileNotFoundError(f"Hard-split parquet required for exclusion was not found: {HARD_PARQUET}")

    frame = pd.read_parquet(SOURCE_PARQUET)
    hard_frame = pd.read_parquet(HARD_PARQUET, columns=["Unique_Serial"])
    required = {"Unique_Serial", STRATIFICATION_COLUMN, "question", "options", "correct_answer"}
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"Unexpected BnMMLU schema; missing columns: {sorted(missing)}")
    if frame["Unique_Serial"].duplicated().any():
        raise ValueError("Unique_Serial is not unique; cannot create stable sample identifiers.")
    if hard_frame["Unique_Serial"].duplicated().any():
        raise ValueError("Hard-split Unique_Serial is not unique; cannot safely exclude its rows.")

    hard_serials = set(hard_frame["Unique_Serial"])
    excluded_count = int(frame["Unique_Serial"].isin(hard_serials).sum())
    frame = frame.loc[~frame["Unique_Serial"].isin(hard_serials)].copy()
    if frame["Unique_Serial"].isin(hard_serials).any():
        raise RuntimeError("Hard-split exclusion failed: a hard Unique_Serial remains in the sampling pool.")

    frame["gold_answer"] = frame["correct_answer"].map(normalize_gold_answer)
    frame["sample_id"] = frame["Unique_Serial"].map(lambda value: f"bnmmlu-full-{int(value):05d}")
    counts = frame.groupby(STRATIFICATION_COLUMN, sort=True).size()
    allocations = proportional_allocations(counts, SAMPLE_SIZE)

    sampled_groups = []
    for group_number, (stratum, group) in enumerate(frame.groupby(STRATIFICATION_COLUMN, sort=True)):
        sampled_groups.append(group.sample(n=int(allocations[stratum]), random_state=SAMPLE_SEED + group_number))
    sampled = pd.concat(sampled_groups, ignore_index=True).sort_values("Unique_Serial", kind="stable").reset_index(drop=True)

    if len(sampled) != SAMPLE_SIZE or sampled["sample_id"].duplicated().any():
        raise RuntimeError("Sampling validation failed: expected 10,000 unique sampled rows.")
    if sampled["Unique_Serial"].isin(hard_serials).any():
        raise RuntimeError("Sampling validation failed: sampled rows include the hard split.")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    sampled["options"] = sampled["options"].map(lambda value: json.dumps(list(value), ensure_ascii=False))
    sampled.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    metadata = {
        "source_dataset_path": str(SOURCE_PARQUET),
        "hard_split_excluded_path": str(HARD_PARQUET),
        "full_source_row_count": int(len(frame) + excluded_count),
        "hard_rows_excluded_from_full": excluded_count,
        "eligible_source_row_count": int(len(frame)),
        "sampled_row_count": int(len(sampled)),
        "seed": SAMPLE_SEED,
        "stratification_columns": [STRATIFICATION_COLUMN],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "gold_answer_normalization": "correct_answer lowercase a-d -> gold_answer uppercase A-D",
        "sampling_distribution": [
            {"subject_name": str(name), "source_count": int(counts[name]), "sample_count": int(allocations[name])}
            for name in counts.index
        ],
    }
    METADATA_JSON.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Excluded {excluded_count:,} hard-split rows; {len(frame):,} rows remain eligible.")
    print(f"Saved {len(sampled):,} unique rows: {OUTPUT_CSV}")
    print(f"Metadata: {METADATA_JSON}")
    print("Gold-label distribution:", sampled["gold_answer"].value_counts().sort_index().to_dict())
    print("Subject distribution (source -> sample):")
    for item in metadata["sampling_distribution"]:
        print(f"  {item['subject_name']}: {item['source_count']} -> {item['sample_count']}")


if __name__ == "__main__":
    main()
