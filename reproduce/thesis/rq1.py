import re

import numpy as np
import pandas as pd

from . import data, stats

MODELS = {"gemma4-12b": "Gemma 4 12B", "qwen3-8b": "Qwen3 8B", "tiny-aya-fire": "Tiny Aya Fire",
          "claude-haiku-4.5": "Claude Haiku 4.5"}
BENCHMARKS = {"belebele": "Belebele", "bennumeval": "BenNumEval", "bluck": "BLUCK", "bnmmlu": "BnMMLU"}
OUTCOME_COLUMNS = ["sample_id", "direct_correct", "sarvam_correct", "translation_error", "direct_error",
                   "sarvam_error", "evaluation_valid", "direct_prompt_bn", "translated_prompt_en"]
TAXONOMY_COLUMNS = ["question", "category", "topic", "subject_name", "task_type", "domain", "sub_domain"]


def runs(population="full"):
    if population == "full":
        return [key.split("/") for key in data.load_json("rq1/full/metadata.json")]
    return [(m, b) for m in MODELS for b in BENCHMARKS]


def load_run(model, benchmark, population="full", extra=()):
    path = f"rq1/{population}/{model}_{benchmark}.parquet"
    available = set(data.columns(path))
    columns = [c for c in dict.fromkeys(OUTCOME_COLUMNS + list(extra)) if c in available]
    return data.table(path, columns)


def valid_pairs(frame, population="full"):
    dp, mt = data.truth(frame.direct_correct), data.truth(frame.sarvam_correct)
    valid = dp.notna() & mt.notna()
    for column in ["translation_error", "direct_error", "sarvam_error"]:
        valid &= frame[column].astype(str).str.strip().eq("")
    if "evaluation_valid" in frame:
        valid &= data.truth(frame.evaluation_valid).fillna(False).astype(bool)
    if population == "cleaned":
        valid &= frame.translated_prompt_en.ne("")
    out = frame.loc[valid].copy()
    out["dp"] = dp[valid].astype(int).to_numpy()
    out["mt"] = mt[valid].astype(int).to_numpy()
    return out, int((~valid).sum())


def benchmark_table(population="full", with_statistics=True):
    rows = []
    for model, benchmark in runs(population):
        frame, excluded = valid_pairs(load_run(model, benchmark, population), population)
        assert frame.sample_id.is_unique
        dp, mt = frame.dp.to_numpy(), frame.mt.to_numpy()
        row = {"model": model, "benchmark": benchmark, "n": len(frame), "excluded": excluded,
               "dp": 100 * dp.mean(), "mtbp": 100 * mt.mean(), "oracle": 100 * np.maximum(dp, mt).mean(),
               "available_gain": 100 * ((1 - dp) * mt).mean(),
               "rescues": int(((dp == 0) & (mt == 1)).sum()), "harms": int(((dp == 1) & (mt == 0)).sum())}
        if with_statistics:
            s = stats.paired(dp, mt, stats.source_groups(frame.direct_prompt_bn), frame.sample_id)
            row.update({"mtbp_minus_dp": s["gain"], "ci_low": s["lo"], "ci_high": s["hi"],
                        "unique_sources": s["unique_n"], "p": s["p"]})
        rows.append(row)
    out = pd.DataFrame(rows)
    if with_statistics:
        out = stats.holm(out)
        out["significant"] = out.p_holm < .05
    return out


SUBJECT_GROUPS = {
    "Mathematics": ["Elementary Mathematics"],
    "Probability & statistics": ["Statistics: Probability & Inference"],
    "Physics": ["Conceptual Physics (basic laws)", "Thermodynamics & Electromagnetism", "Mechanics",
                "Relativity & Modern Physics"],
    "Chemistry": ["Physical & Analytical Chemistry", "Inorganic Chemistry", "Organic Chemistry"],
    "Computing": ["Programming & Algorithms", "Networking & Security", "AI & Data Science Basics"],
    "Biology & agriculture": ["Agricultural Sciences", "Cell Biology & Genetics", "Human Biology & Anatomy",
                              "Ecology & Environmental Biology"],
    "Business & economics": ["Entrepreneurship", "Banking & Investment", "Production & Operations",
                             "Business Strategy & Management", "Economics", "Corporate Finance"],
    "History & cultural knowledge": ["History & Culture (Bangladesh/World basics)",
                                     "Miscellaneous GK (sports, arts, pop culture)"],
    "Literature & poetry": ["Bengali Literature", "Bengali Poetry"],
    "Civics, law & governance": ["Civics & Governance"],
    "Geography & resources": ["Geography"],
    "Religion & ethics": ["Comparative Religion", "Moral & Ethical Studies"],
    "Psychology & social welfare": ["Cognitive Psychology", "Behavioral Psychology", "Social Work & Welfare"],
    "Logic concepts & inference": ["Critical Thinking", "Formal Logic"],
    "General science": ["General Science"],
    "World facts & current affairs": ["Global Facts & Current Affairs"],
}
SUBJECT_MAP = {s: family for family, subjects in SUBJECT_GROUPS.items() for s in subjects}
LANGUAGE_RULES = [
    ("Idioms & proverbs", r"বাগ[ধ্‌]*ধারা|বাগধারা|প্রবাদ|প্রবচন|বাগবিধি"),
    ("Vocabulary & lexical meaning",
     r"সমার্থ|সমার্থক|বিপরীত|প্রতিশব্দ|এক কথায়|এক টাকায়|এককথা|এককথায়|এককথায়|এক কথায়|বাক্য সংকোচন"),
    ("Spelling, letters & sound", r"বানান|উচ্চারণ|ধ্বনি|বর্ণ|সন্ধি|ণত্ব|ষত্ব|যুক্তাক্ষর|অক্ষর"),
    ("Grammar & word formation",
     r"সমাস|কারক|বিভক্তি|প্রত্যয়|প্রত্যয়|উপসর্গ|পদ প্রকরণ|ব্যাকরণ|ব্যাকরন|ক্রিয়া|ক্রিয়া|বিশেষ্য|বিশেষণ|সর্বনাম|অব্যয়|অব্যয়|বাচ্য"),
]
EXCLUDED_FROM_RANKING = ["Mixed Bengali language", "Unlabelled subject"]


def language_family(question, fallback):
    for family, pattern in LANGUAGE_RULES:
        if re.search(pattern, question):
            return family, "Bengali question cue: " + pattern
    return fallback, "Source topic fallback"


def assign_family(row, benchmark):
    question = str(row.get("question", ""))
    if benchmark == "belebele":
        return "Passage comprehension", "Passage-based benchmark"
    if benchmark == "bennumeval":
        task, domain, sub = row["task_type"], row["domain"], row["sub_domain"]
        if task in ["CA", "AWP", "FiB"]:
            return "Arithmetic word problems", "CA + AWP + FiB"
        if task == "CQ":
            return "Quantitative comparison", "CQ task"
        if task == "QNLI":
            return "Quantitative entailment", "QNLI task"
        if task != "DS":
            raise ValueError(task)
        if sub == "Probability":
            return "Probability & statistics", "DS probability"
        return {"Math": "Mathematics", "Physics": "Physics", "Chemistry": "Chemistry", "CS": "Computing",
                "": "Unlabelled subject"}[domain], "DS domain"
    if benchmark == "bnmmlu":
        subject = row["subject_name"]
        if subject == "Bengali Language & Syntax":
            return language_family(question, "Mixed Bengali language")
        if not subject:
            return "Unlabelled subject", "Missing source subject"
        return SUBJECT_MAP[subject], "Merged source subject"
    topic, source = row["topic"], row["category"]
    if source in ["Phonetics", "Semantics"]:
        fallback = ("Spelling, letters & sound" if source == "Phonetics" else
                    "Vocabulary & lexical meaning" if topic in ["Antonyms", "Synonyms", "One Word Expressions"] else
                    "Idioms & proverbs" if topic in ["Idioms", "Proverbs"] else "Mixed Bengali language")
        return language_family(question, fallback)
    if source == "History":
        return "History & cultural knowledge", "Merged history topics"
    if source != "Culture":
        raise ValueError(source)
    if topic in ["Constitution", "Law"]:
        return "Civics, law & governance", "Culture topic reclassified"
    if topic in ["Geography", "Resources"]:
        return "Geography & resources", "Culture topic reclassified"
    if topic == "Art, Heritage, & Media" and re.search(r"রচয়িতা|রচয়িতা|রচনা|লেখক|কাব্য|কবিতা|উপন্যাস|নাটক|গদ্য", question):
        return "Literature & poetry", "Explicit literary cue"
    if topic not in ["Art, Heritage, & Media", "Indigenous People", "National Issues"]:
        raise ValueError(topic)
    return "History & cultural knowledge", "Cultural knowledge topic"


def category_items():
    parts, audits = [], []
    taxonomies = {}
    for model, benchmark in runs("full"):
        frame = load_run(model, benchmark, "full", TAXONOMY_COLUMNS)
        if benchmark not in taxonomies:
            fields = frame.set_index("sample_id")[[c for c in TAXONOMY_COLUMNS if c in frame]]
            assigned = [assign_family(row, benchmark) for row in fields.to_dict("records")]
            taxonomy = pd.DataFrame(assigned, index=fields.index, columns=["family", "rule"])
            taxonomies[benchmark] = taxonomy
            audits.append(taxonomy.reset_index().assign(benchmark=benchmark))
        valid, _ = valid_pairs(frame)
        item = valid[["sample_id", "dp", "mt"]].join(taxonomies[benchmark], on="sample_id")
        parts.append(item.assign(model=model, benchmark=benchmark))
    return pd.concat(parts, ignore_index=True), pd.concat(audits, ignore_index=True)


def category_table():
    items, audit = category_items()
    items["delta"] = items.mt - items.dp
    cells = items.groupby(["family", "model", "benchmark"])[["dp", "mt", "delta"]].mean() * 100
    per_model = cells.groupby(["family", "model"]).mean()
    summary = per_model.groupby("family").mean()
    summary["distinct_items_all_rows"] = audit.drop_duplicates(["benchmark", "sample_id"]).groupby("family").size()
    summary["distinct_items_valid"] = items.drop_duplicates(["benchmark", "sample_id"]).groupby("family").size()
    summary["models"] = per_model.reset_index().groupby("family").size()
    summary["benchmarks"] = items.groupby("family").benchmark.agg(lambda x: ", ".join(BENCHMARKS[b] for b in sorted(set(x))))
    summary["models_favour_mtbp"] = per_model.delta.gt(0).groupby("family").sum()
    summary["models_favour_dp"] = per_model.delta.lt(0).groupby("family").sum()
    summary["eligible"] = ((summary.distinct_items_valid >= 100) & (summary.models >= 3)
                           & ~summary.index.isin(EXCLUDED_FROM_RANKING))
    per_model = per_model.delta.unstack("model")
    return summary.sort_values("delta", ascending=False), per_model, audit
