import numpy as np
import pandas as pd

from . import data, stats

MODELS = ["gemma4-12b", "qwen3-8b"]
NAMED_TAGS = {"untranslated_text": "Untranslated text", "option_meaning_change": "Option meaning change",
              "number_change": "Number change"}
INTERVENTIONS = {
    "corrupt_number": "Change one digit in the first number",
    "strip_symbols": "Remove math / formatting symbols",
    "pad_1p5x": "Add filler: +50% more question words",
    "pad_2x": "Add filler: +100% more question words",
    "preamble_meta": "Add translation preamble and note",
    "drop_10": "Randomly delete ~10% of question words",
    "drop_25": "Randomly delete ~25% of question words",
}
CONTROLS = {"direct_en_instruction": "DP content with English instruction",
            "mt_bn_instruction": "MTBP content with Bengali instruction"}
LANGUAGE_MIX = {"source_stem": "Bengali question stem restored", "source_options": "Bengali options restored"}
LETTERS = list("ABCD")


def human_table():
    reviews = data.table("rq2/human/reviews.parquet")
    rows = []
    for reviewer in [1, 2]:
        col = lambda field: reviews[f"reviewer{reviewer}_{field}"]
        for item, field, values in [
            ("Meaning preservation", "meaning_preservation", ["preserved", "minor_change", "major_change"]),
            ("Omission", "omission_severity", ["none", "minor", "major"]),
            ("Language of translated prompt", "mtbp_language", ["English", "Bengali", "mixed"]),
        ]:
            counts = col(field).value_counts()
            for value in values:
                rows.append({"item": item, "judgement": value.replace("_", " "), "reviewer": reviewer,
                             "count": int(counts.get(value, 0))})
        tags = col("artifact_types").str.split(";").explode()
        for tag, label in NAMED_TAGS.items():
            rows.append({"item": "Artifact found", "judgement": label, "reviewer": reviewer, "count": int((tags == tag).sum())})
        other = int((~tags.isin(list(NAMED_TAGS) + ["none"])).sum())
        rows.append({"item": "Artifact found", "judgement": "Other (tag occurrences)", "reviewer": reviewer, "count": other})
        rows.append({"item": "Artifact found", "judgement": "None", "reviewer": reviewer, "count": int(col("artifact_types").eq("none").sum())})
        rows.append({"item": "Harmless paraphrasing", "judgement": "Yes", "reviewer": reviewer,
                     "count": int(col("harmless_paraphrase").eq("yes").sum())})
    table = pd.DataFrame(rows).pivot_table(index=["item", "judgement"], columns="reviewer", values="count", sort=False)
    table.columns = ["Reviewer 1", "Reviewer 2"]
    meaning_agreement = 100 * (reviews.reviewer1_meaning_preservation == reviews.reviewer2_meaning_preservation).mean()
    composition = reviews.benchmark.value_counts().to_dict()
    return table.astype(int), meaning_agreement, composition


def _predicted(frame):
    probabilities = frame[[f"p_{l}" for l in LETTERS]].astype(float).to_numpy()
    return np.array(LETTERS)[probabilities.argmax(1)]


def _correct(frame, keys, gold):
    frame = frame.set_index("item_key").reindex(keys)
    if frame.p_A.isna().any():
        raise ValueError("missing scores")
    return (_predicted(frame) == gold.reindex(keys).to_numpy()).astype(int)


def interventions():
    sample = data.table("rq2/interventions/sample.parquet").set_index("item_key")
    groups = pd.Series(stats.source_groups(sample.direct_prompt).to_numpy(), index=sample.index)
    rows = []
    for model in MODELS:
        scores = data.table(f"rq2/interventions/{model}_original.parquet")
        mt = scores[scores.condition.eq("mt")]
        for variant in INTERVENTIONS:
            v = data.table(f"rq2/interventions/{model}_{variant}.parquet")
            keys = v.item_key
            s = stats.paired(_correct(mt, keys, sample.gold), _correct(v, keys, sample.gold), groups.reindex(keys), keys)
            rows.append({"model": model, "variant": variant, **s})
        for variant, base in [("direct_en_instruction", "direct"), ("mt_bn_instruction", "mt")]:
            v = (data.table(f"rq2/interventions/{model}_mt_bn_instruction.parquet") if variant == "mt_bn_instruction"
                 else scores[scores.condition.eq(variant)])
            keys = sample.index
            s = stats.paired(_correct(scores[scores.condition.eq(base)], keys, sample.gold),
                             _correct(v, keys, sample.gold), groups, keys)
            rows.append({"model": model, "variant": variant, **s})
    out = stats.holm(pd.DataFrame(rows))
    out["label"] = out.variant.map({**INTERVENTIONS, **CONTROLS})
    return out


def language_mix_effects(model):
    items = data.table(f"rq2/language_mix/{model}.parquet")
    items["correct"] = data.truth(items.correct).astype(bool)
    base = items[items.variant.eq("baseline")][["original_key", "correct"]].rename(columns={"correct": "baseline_correct"})
    changed = items[items.variant.ne("baseline")].merge(base, on="original_key", validate="many_to_one")
    rng = np.random.default_rng(20261103)
    rows = []
    for (variant, benchmark), g in pd.concat([changed, changed.assign(benchmark="ALL")]).groupby(["variant", "benchmark"]):
        delta = g.correct.astype(int).to_numpy() - g.baseline_correct.astype(int).to_numpy()
        boot = np.array([rng.choice(delta, len(delta), replace=True).mean() * 100 for _ in range(2000)])
        rows.append({"model": model, "variant": variant, "benchmark": benchmark, "n": len(g),
                     "before": 100 * g.baseline_correct.mean(), "after": 100 * g.correct.mean(),
                     "gain": 100 * delta.mean(), "lo": np.quantile(boot, .025), "hi": np.quantile(boot, .975),
                     "rescues": int((~g.baseline_correct & g.correct).sum()),
                     "harms": int((g.baseline_correct & ~g.correct).sum())})
    return pd.DataFrame(rows)


def language_mix():
    out = pd.concat([language_mix_effects(m) for m in MODELS], ignore_index=True)
    out = out[out.benchmark.eq("ALL") & out.variant.isin(list(LANGUAGE_MIX))].copy()
    out["label"] = out.variant.map(LANGUAGE_MIX)
    out["eligible_items"] = out.model.map(clean_translation_count())
    return out.reset_index(drop=True)


COMPLEXITY = {"c_stem_words": "Stem word count", "c_stem_number_count": "Numbers in stem",
              "c_negation_count": "Negation markers", "c_option_overlap_max": "Maximum option token overlap",
              "c_conditional_count": "Conditional markers"}


def training_cuts(values):
    values = values.dropna()
    if len(values) == 0:
        return []
    if values.nunique() <= 5:
        return [float(x) for x in sorted(values.unique())[:-1]]
    return sorted(set(float(x) for x in values.quantile([.25, .5, .75])))


def bin_label(cuts, bucket):
    if bucket == 0 and cuts:
        return f"\u2264 {cuts[0]:.3g}"
    if bucket == len(cuts):
        return f"> {cuts[bucket - 1]:.3g}"
    return f"({cuts[bucket - 1]:.3g}, {cuts[bucket]:.3g}]"


def complexity(features=COMPLEXITY):
    population = data.table("rq3/population_features.parquet", ["model", "item_key", "split", "dp", "mt", "source_sha256"])
    population = data.numeric(population, ["dp", "mt"])
    source = data.numeric(data.table("rq2/complexity/source_features.parquet"), list(features))
    merged = population.merge(source[["item_key", *features]], on="item_key", validate="many_to_one")
    rows = []
    for model, g in merged.groupby("model"):
        train, validation = g[g.split.eq("train")], g[g.split.eq("val")]
        for column, label in features.items():
            cuts = training_cuts(train[column])
            buckets = np.searchsorted(cuts, validation[column].to_numpy(float), side="left")
            for bucket in sorted(set(buckets)):
                h = validation[buckets == bucket]
                rows.append({"model": model, "measurement": label, "bucket": int(bucket),
                             "bin": bin_label(cuts, bucket), **stats.paired_items(h.dp, h.mt, h.source_sha256)})
    return pd.DataFrame(rows)


def complexity_extremes():
    table = complexity()
    keep = table.groupby(["model", "measurement"]).bucket.transform(lambda b: b.isin([b.min(), b.max()]))
    return table[keep]


def clean_translation_count():
    rows = {}
    for model in MODELS:
        items = data.table(f"rq2/language_mix/{model}.parquet", ["original_key", "variant"])
        rows[model] = int(items[items.variant.eq("baseline")].original_key.nunique())
    return rows


def roundtrip():
    quality = data.table("rq2/roundtrip/script_quality.parquet")
    valid = data.truth(quality.generation_valid).astype(bool)
    stem = data.truth(quality.stem_nonempty).astype(bool)
    low = data.truth(quality.low_Bengali_BT_flag).astype(bool)
    return {"sample": len(quality), "generated": int(valid.sum()), "empty_stems": int((valid & ~stem).sum()),
            "not_bengali": int((valid & low).sum()), "usable": int((valid & stem & ~low).sum())}
