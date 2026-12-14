import re
from collections import Counter
from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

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
BENGALI = re.compile(r"[ঀ-৿]")
INSTRUCTIONS = ("শুধু একটি অপশন", "Return only one option", "সঠিক বিকল্পটি", "Choose the correct option")
OPTION_LINE = re.compile(r"^\s*\(?[A-D][\.\)]", re.MULTILINE)
ARTIFACTS = {"untranslated_text": "Untranslated text", "option_meaning_change": "Option meaning changed",
             "number_change": "Numbers changed", "omission": "Omission", "added_content": "Added content",
             "reference_marker_loss": "Reference marker lost", "relationship_change": "Relationship changed",
             "none": "No artifact tag"}
PATTERNS = {"bn_in_mt": "Bengali text in MT", "symbols_changed": "Math symbols changed",
            "numbers_changed": "Numbers changed", "long_source": "Long Bengali (≥100 words)",
            "long_mt": "Long MT (≥100 words)", "angle_in_mt": "< or > in MT", "blank_lost": "Blank lost in MT",
            "placeholder": "Placeholder in MT"}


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


def roundtrip():
    quality = data.table("rq2/roundtrip/script_quality.parquet")
    valid = data.truth(quality.generation_valid).astype(bool)
    stem = data.truth(quality.stem_nonempty).astype(bool)
    low = data.truth(quality.low_Bengali_BT_flag).astype(bool)
    return {"sample": len(quality), "generated": int(valid.sum()), "empty_stems": int((valid & ~stem).sum()),
            "not_bengali": int((valid & low).sum()), "usable": int((valid & stem & ~low).sum())}


def _share(text):
    return len(BENGALI.findall(text)) / max(1, len(text))


def _stem_options(prompt):
    parts = str(prompt).rsplit("\n\n", 1)
    body = parts[0] if len(parts) == 2 and parts[1].strip().startswith(INSTRUCTIONS) else str(prompt)
    match = OPTION_LINE.search(body)
    return (body, "") if match is None else (body[:match.start()], body[match.start():])


def clean_translation_count(threshold=0.05):
    signals = data.table("rq3/population_signals.parquet", ["item_key", "model", "split", "version"])
    train = signals[signals.version.eq("v3") & signals.model.eq("gemma4-12b") & signals.split.eq("train")]
    prompts = data.table("rq3/population_prompts.parquet", ["item_key", "benchmark", "mt_prompt"]).merge(train[["item_key"]], on="item_key")
    parts = prompts.mt_prompt.map(_stem_options)
    clean = [(_share(a) < threshold) and (_share(b) < threshold) for a, b in parts]
    return prompts[clean].benchmark.value_counts().to_dict() | {"total": int(sum(clean))}


def artifact_types():
    reviews = data.table("rq2/human/reviews.parquet", ["reviewer1_artifact_types"])
    tags = reviews.reviewer1_artifact_types.str.split(";")
    return pd.DataFrame([{"artifact": label, "prompts": int(tags.map(lambda t: key in t).sum()), "of": len(reviews)}
                         for key, label in ARTIFACTS.items()])


def roundtrip_meaning():
    reviews = data.table("rq2/human/reviews.parquet")
    order = ["preserved", "minor_change", "major_change"]
    table = pd.crosstab(reviews.reviewer1_meaning_preservation, reviews.reviewer1_backtranslation_meaning)
    return table.reindex(index=order, columns=[c for c in order + sorted(set(table.columns) - set(order)) if c in table.columns])


def roundtrip_detection():
    reviews = data.table("rq2/human/reviews.parquet", ["item_key", "reviewer1_meaning_preservation"])
    features = data.table("rq2/roundtrip/features.parquet", ["item_key", "bt_chrf", "bt_unavailable"])
    frame = reviews.merge(features[pd.to_numeric(features.bt_unavailable).eq(0)], on="item_key")
    changed = frame.reviewer1_meaning_preservation.ne("preserved")
    return {"n": len(frame), "changed": int(changed.sum()), "auc": float(roc_auc_score(changed, pd.to_numeric(frame.bt_chrf)))}


def _body(text):
    parts = str(text).rsplit("\n\n", 1)
    if len(parts) == 2 and re.match(r"(Return only|Choose the correct|শুধু একটি|সঠিক বিকল্প|একটি বিকল্প)", parts[1].strip()):
        text = parts[0]
    text = text.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))
    return re.sub(r"(?:Question|প্রশ্ন)\s*\d+\s*:", "", text, flags=re.I)


def _numbers(text):
    return Counter(str(Decimal(m.replace(",", "")).normalize()) for m in re.findall(r"(?<![\w])\d+(?:,\d{3})*(?:\.\d+)?", text))


def _symbols(text):
    return Counter(re.findall(r"[<>≤≥=≠±+×÷/^%√∞]", text))


def _wilson(k, n, z=1.95996398454):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def pattern_flags():
    signals = data.table("rq3/population_features.parquet", ["item_key", "model", "split", "version", "dp", "mt"])
    test = signals[signals.split.eq("test") & signals.version.eq("v3") & signals.model.isin(MODELS)]
    prompts = data.table("rq3/population_prompts.parquet", ["item_key", "direct_prompt", "mt_prompt"])
    prompts = prompts[prompts.item_key.isin(test.item_key)].copy()
    source = prompts.direct_prompt.map(_body)
    target = prompts.mt_prompt.map(_body)
    prompts["long_source"] = source.str.split().str.len().ge(100)
    prompts["long_mt"] = target.str.split().str.len().ge(100)
    prompts["bn_in_mt"] = target.str.contains(r"[ঀ-৿]")
    prompts["angle_in_mt"] = target.str.contains(r"[<>]")
    prompts["symbols_changed"] = [_symbols(a) != _symbols(b) for a, b in zip(source, target)]
    prompts["numbers_changed"] = [_numbers(a) != _numbers(b) for a, b in zip(source, target)]
    prompts["blank_lost"] = source.str.contains(r"_{2,}") & ~target.str.contains(r"_{2,}")
    prompts["placeholder"] = target.str.contains(r"__MT_KEEP(?:_\d+)?__|<\s*(?:unk|mask|pad)\s*>|\[\s*(?:UNK|MASK|PAD)\s*\]", case=False)
    frame = test.merge(prompts.drop(columns=["direct_prompt", "mt_prompt"]), on="item_key", validate="many_to_one")
    frame["dp"] = pd.to_numeric(frame.dp).astype(int)
    frame["mt"] = pd.to_numeric(frame.mt).astype(int)
    return frame


def automatic_patterns():
    frame = pattern_flags()
    rows = []
    for pattern, label in PATTERNS.items():
        for model in MODELS:
            for present in [True, False]:
                group = frame[frame.model.eq(model) & frame[pattern].eq(present)]
                dp_correct = group[group.dp.eq(1)]
                harms = int(dp_correct.mt.eq(0).sum())
                low, high = _wilson(harms, len(dp_correct)) if len(dp_correct) else (np.nan, np.nan)
                rows.append({"pattern": label, "model": model, "present": present, "n": len(group),
                             "dp_correct": len(dp_correct), "mtbp_fails": harms,
                             "fail_rate": 100 * harms / len(dp_correct) if len(dp_correct) else np.nan,
                             "lo": low, "hi": high})
    return pd.DataFrame(rows)
