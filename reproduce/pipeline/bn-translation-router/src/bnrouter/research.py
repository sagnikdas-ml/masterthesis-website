from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss

from .classifier_sweep import FEATURES, MODELS, wide
from .config import REPO_ROOT
from .research_features import GROUPS, body, pair_features
from .text import normalize

RUN = REPO_ROOT / "runs/rq2_rq3"
OWN = ["conf_d", "conf_m", "own_gap", "own_margin_d", "own_margin_m", "own_entropy_d",
       "own_entropy_m", "own_mass_d", "own_mass_m", "agree"]
CROSS = list(dict.fromkeys(FEATURES + OWN + ["other_gap", "other_mass_d", "other_mass_m"]))
STRUCTURE = sum(GROUPS.values(), [])


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def extra_confidence(paths: dict[str, Path]) -> pd.DataFrame:
    frames = []
    for model, path in paths.items():
        d = pd.read_csv(path, dtype={"item_key": str})
        d = d[d.condition.isin(["direct", "mt"])].copy()
        if d.duplicated(["item_key", "condition"]).any():
            raise ValueError(f"Duplicate scores: {path}")
        p = d[[f"p_{x}" for x in "ABCD"]].to_numpy(float)
        if not (np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5)):
            raise ValueError(f"Invalid probabilities: {path}")
        if not np.array_equal(np.array(list("ABCD"))[p.argmax(1)], d.pred.to_numpy()):
            raise ValueError(f"Prediction/probability mismatch: {path}")
        d["margin"] = np.sort(p, axis=1)[:, -1] - np.sort(p, axis=1)[:, -2]
        d["entropy"] = -(p * np.log(np.maximum(p, 1e-12))).sum(1)
        w = d.pivot(index="item_key", columns="condition", values=["margin", "entropy", "mass_on_letters"])
        w.columns = [f"{a}_{b}" for a, b in w.columns]
        w["model"] = model
        frames.append(w.reset_index())
    combined = pd.concat(frames)
    out = []
    for model in MODELS:
        own = combined[combined.model == model].set_index("item_key")
        other = combined[combined.model != model].set_index("item_key").reindex(own.index)
        t = pd.DataFrame(index=own.index)
        for condition, suffix in [("direct", "d"), ("mt", "m")]:
            for feature in ["margin", "entropy"]:
                t[f"own_{feature}_{suffix}"] = own[f"{feature}_{condition}"]
            t[f"own_mass_{suffix}"] = own[f"mass_on_letters_{condition}"]
            t[f"other_mass_{suffix}"] = other[f"mass_on_letters_{condition}"]
        t["model"] = model
        out.append(t.reset_index())
    return pd.concat(out, ignore_index=True)


def load_population(version: str) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    split_path = REPO_ROOT / "runs/splits/split_seed20261022.csv"
    split = pd.read_csv(split_path, dtype={"sample_id": str})
    if split.duplicated(["benchmark", "sample_id"]).any() or not set(split.split).issubset({"train", "val", "test"}):
        raise ValueError("Invalid item-level split")
    if version in ("v2", "v3"):
        directory = REPO_ROOT / ("runs/v2_population_v2" if version == "v2" else "runs/v2_population")
        input_path = directory / "input.csv"
        items = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    else:
        directory = REPO_ROOT / "runs/population_mcq"
        input_path = directory / "input.csv"
        items = pd.read_csv(input_path, dtype=str, keep_default_na=False)
        for model in MODELS:
            copy = pd.read_csv(directory / model / "input.csv", dtype=str, keep_default_na=False)
            cols = ["item_key", "gold", "direct_prompt", "mt_prompt"]
            if not items[cols].sort_values("item_key").reset_index(drop=True).equals(copy[cols].sort_values("item_key").reset_index(drop=True)):
                raise ValueError(f"v1 prompts differ across models: {model}")
    if items.item_key.duplicated().any():
        raise ValueError("Duplicate item keys")
    items["gold"] = items.gold.str.strip().str.upper()
    paths = {m: directory / m / "logprobs.csv" for m in MODELS}
    for model, path in paths.items():
        scores = pd.read_csv(path, usecols=["item_key", "condition"], dtype=str)
        keys = set(scores[scores.condition == "direct"].item_key)
        mtkeys = set(scores[scores.condition == "mt"].item_key)
        if keys != mtkeys or keys != set(items.item_key):
            raise ValueError(f"Incomplete or mismatched {version} scores for {model}")
    W = wide(paths, items.set_index("item_key").gold, split)
    W = W.merge(extra_confidence(paths), on=["item_key", "model"], validate="one_to_one")
    W["own_gap"] = W.conf_m - W.conf_d
    W["other_gap"] = W.o_conf_m - W.o_conf_d
    W["benchmark"] = W.item_key.str.split(":").str[0]
    W["version"] = version
    W["delta"] = W.mt - W.dp
    W["harm"] = (W.delta == -1).astype(int)
    W["rescue"] = (W.delta == 1).astype(int)
    return W, items, [split_path, input_path, *paths.values()]


def add_structure(W: pd.DataFrame, items: pd.DataFrame, out: Path, version: str) -> pd.DataFrame:
    cache = out / f"features_{version}.csv"
    identity = hashlib.sha256(items[["item_key", "direct_prompt", "mt_prompt"]].to_csv(index=False).encode()).hexdigest()
    stamp = out / f"features_{version}.json"
    if cache.exists() and stamp.exists() and json.loads(stamp.read_text()).get("input_sha256") == identity and json.loads(stamp.read_text()).get("code_sha256") == digest(Path(__file__).with_name("research_features.py")):
        features = pd.read_csv(cache)
    else:
        rows = [dict(item_key=r.item_key, **pair_features(r.direct_prompt, r.mt_prompt)) for r in items.itertuples()]
        features = pd.DataFrame(rows)
        features.to_csv(cache, index=False)
        stamp.write_text(json.dumps({"input_sha256": identity, "code_sha256": digest(Path(__file__).with_name("research_features.py"))}, indent=2))
    source_hash = items.set_index("item_key").direct_prompt.map(lambda x: hashlib.sha256(normalize(body(x)).encode()).hexdigest())
    result = W.merge(features, on="item_key", validate="many_to_one")
    result["source_sha256"] = result.item_key.map(source_hash)
    return result


def bootstrap_mean(values: np.ndarray, seed: int = 17, repetitions: int = 1000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return np.nan, np.nan
    unique, counts = np.unique(values, return_counts=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(values), counts / counts.sum(), size=repetitions) @ unique / len(values)
    return tuple(np.percentile(draws, [2.5, 97.5]))


def policy_metrics(frame: pd.DataFrame, route: np.ndarray) -> dict:
    route = np.asarray(route, dtype=bool)
    if len(route) != len(frame):
        raise ValueError("One observable routing decision required per item")
    dp, mt = frame.dp.to_numpy(float), frame.mt.to_numpy(float)
    routed = np.where(route, mt, dp)
    oracle = np.maximum(dp, mt)
    gain = 100 * (routed - dp)
    low, high = bootstrap_mean(gain)
    mtlow, mthigh = bootstrap_mean(100 * (routed - mt))
    headroom = (oracle - dp).sum()
    return {"n": len(frame), "DP": 100 * dp.mean(), "MT": 100 * mt.mean(),
            "router": 100 * routed.mean(), "oracle": 100 * oracle.mean(), "gain_pp": gain.mean(),
            "gain_low": low, "gain_high": high, "gain_over_MT_pp": 100 * (routed - mt).mean(),
            "gain_over_MT_low": mtlow, "gain_over_MT_high": mthigh,
            "oracle_gap_closed_pct": 100 * (routed - dp).sum() / headroom if headroom else np.nan,
            "remaining_oracle_gap_pp": 100 * (oracle - routed).mean(),
            "rescue_capture_pct": 100 * route[mt > dp].mean() if (mt > dp).any() else np.nan,
            "harm_routed_pct": 100 * route[dp > mt].mean() if (dp > mt).any() else np.nan,
            "MT_share_pct": 100 * route.mean(),
            "net_items_gained": int((routed - dp).sum())}


def adjusted_effect(frame: pd.DataFrame, flag: np.ndarray) -> dict:
    t = pd.DataFrame({"benchmark": frame.benchmark.to_numpy(), "x": np.asarray(flag, float), "y": frame.delta.to_numpy(float)})
    centered = t[["x", "y"]] - t.groupby("benchmark")[["x", "y"]].transform("mean")
    x, y = centered.x.to_numpy(), centered.y.to_numpy()
    denom = x @ x
    if denom < 1e-8:
        return {"adjusted_effect_pp": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
    beta = x @ y / denom
    se = np.sqrt(np.sum((x * (y - beta * x)) ** 2)) / denom
    return {"adjusted_effect_pp": 100 * beta, "ci_low": 100 * (beta - 1.96 * se),
            "ci_high": 100 * (beta + 1.96 * se), "p": float(2 * norm.sf(abs(beta) / se)) if se else 1.0}


def source_adjusted_effect(frame: pd.DataFrame, flag: np.ndarray, feature: str) -> dict:
    controls = [c for c in ["s_log_chars", "s_log_words", "s_numbers", "s_math", "s_option_count",
                           "s_option_similarity", "s_language_task", "s_latin_fraction"] if c != feature]
    X = np.column_stack([np.ones(len(frame)), pd.get_dummies(frame.benchmark, drop_first=True).to_numpy(float),
                         frame[controls].to_numpy(float)])
    x = np.asarray(flag,float)
    y = frame.delta.to_numpy(float)
    xr = x - X @ np.linalg.lstsq(X,x,rcond=None)[0]
    yr = y - X @ np.linalg.lstsq(X,y,rcond=None)[0]
    denom = xr @ xr
    if denom < 1e-8:
        return {"source_adjusted_effect_pp":np.nan,"source_ci_low":np.nan,"source_ci_high":np.nan,"source_p":np.nan}
    beta = xr @ yr / denom
    se = np.sqrt(np.sum((xr*(yr-beta*xr))**2))/denom
    return {"source_adjusted_effect_pp":100*beta,"source_ci_low":100*(beta-1.96*se),
            "source_ci_high":100*(beta+1.96*se),"source_p":float(2*norm.sf(abs(beta)/se)) if se else 1.0}


def fdr(pvalues: pd.Series) -> np.ndarray:
    p = pvalues.fillna(1).to_numpy(float)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)
    return out


def pattern_tables(W: pd.DataFrame, out: Path, features: list[str] | None = None) -> None:
    rows, strata, cuts = [], [], []
    pattern_features = features if features is not None else STRUCTURE + ["own_gap", "other_gap", "own_mass_d", "own_mass_m", "own_entropy_d", "own_entropy_m"]
    for (version, model), group in W.groupby(["version", "model"]):
        train, val = group[group.split == "train"], group[group.split == "val"]
        for feature in pattern_features:
            if train[feature].nunique() < 2:
                continue
            if set(train[feature].unique()).issubset({0, 1}):
                masks = {"present": val[feature].to_numpy() > 0}
            else:
                masks = {}
                for label, quantile in [("low", .25), ("high", .75)]:
                    thresholds = train.groupby("benchmark")[feature].quantile(quantile)
                    mapped = val.benchmark.map(thresholds)
                    masks[label] = (val[feature] < mapped if label == "low" else val[feature] > mapped).to_numpy()
                    cuts.extend({"version": version, "model": model, "feature": feature, "bin": label, "benchmark": b, "threshold": v} for b, v in thresholds.items())
            for label, flag in masks.items():
                if min(flag.sum(), (~flag).sum()) < 20:
                    continue
                flagged, rest = val[flag], val[~flag]
                row = {"version": version, "model": model, "split": "val", "feature": feature,
                       "pattern": label, "n_flag": len(flagged), "n_rest": len(rest),
                       "flag_harm_pct": 100 * flagged.harm.mean(), "flag_rescue_pct": 100 * flagged.rescue.mean(),
                       "flag_MT_minus_DP_pp": 100 * flagged.delta.mean(),
                       "rest_MT_minus_DP_pp": 100 * rest.delta.mean(), **adjusted_effect(val, flag),
                       **source_adjusted_effect(val, flag, feature)}
                rows.append(row)
                for b, sub in val.assign(pattern_flag=flag).groupby("benchmark"):
                    for present, g in sub.groupby("pattern_flag"):
                        strata.append({"version": version, "model": model, "feature": feature, "pattern": label,
                                       "benchmark": b, "present": bool(present), "n": len(g),
                                       "harm_pct": 100*g.harm.mean(), "rescue_pct": 100*g.rescue.mean(),
                                       "MT_minus_DP_pp": 100*g.delta.mean()})
    table = pd.DataFrame(rows)
    if len(table):
        table["q_BH"] = table.groupby(["version", "model"])["p"].transform(fdr)
        table["source_q_BH"] = table.groupby(["version", "model"])["source_p"].transform(fdr)
    table.to_csv(out / "rq2_patterns_validation.csv", index=False)
    pd.DataFrame(strata).to_csv(out / "rq2_pattern_strata.csv", index=False)
    pd.DataFrame(cuts).to_csv(out / "rq2_train_quantiles.csv", index=False)


def baseline_tables(W: pd.DataFrame, out: Path) -> None:
    rows = []
    for (version, model, split, benchmark), frame in W.groupby(["version", "model", "split", "benchmark"]):
        rows.append({"version": version, "model": model, "split": split, "benchmark": benchmark,
                     **policy_metrics(frame, frame.conf_m.to_numpy() > frame.conf_d.to_numpy())})
    pd.DataFrame(rows).to_csv(out / "rq2_baselines_by_benchmark.csv", index=False)


def fit_classifier(train: pd.DataFrame, features: list[str], seed: int = 0, jobs: int = 2):
    informative = train[train.dp != train.mt]
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=60, random_state=seed, n_jobs=jobs)
    clf.fit(informative[features].to_numpy(float), informative.mt.to_numpy(int))
    return clf


def probability(clf, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    proba = clf.predict_proba(frame[features].to_numpy(float))
    classes = list(clf.classes_)
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(frame))


def variants() -> dict[str, list[str]]:
    source = [x for x in STRUCTURE if x.startswith("s_")]
    result = {"source_only": source, "source_translation": STRUCTURE, "own_confidence": OWN,
              "cross_confidence": CROSS, "cross_plus_all": CROSS + STRUCTURE}
    for name, cols in GROUPS.items():
        result[f"cross_plus_{name}"] = CROSS + cols
        result[f"all_minus_{name}"] = CROSS + [x for x in STRUCTURE if x not in cols]
    return result


def router_experiments(W: pd.DataFrame, out: Path, jobs: int = 2) -> None:
    rows, predictions, importance, calibration = [], [], [], []
    manifest = variants()
    for (version, model), s in W.groupby(["version", "model"]):
        train, val, test = [s[s.split == part].copy() for part in ["train", "val", "test"]]
        prior = train.groupby("benchmark").delta.mean()
        for part, sample in [("val", val), ("test", test)]:
            for name, route in [("always_DP", np.zeros(len(sample), bool)),
                                ("always_MT", np.ones(len(sample), bool)),
                                ("benchmark_prior", sample.benchmark.map(prior).to_numpy() > 0),
                                ("confidence_rule", sample.own_gap.to_numpy() > 0)]:
                rows.append({"version": version, "model": model, "variant": name, "split": part,
                             **policy_metrics(sample, route)})
        for name, features in manifest.items():
            print(f"fit {version} {model} {name}: {len(features)} signals", flush=True)
            clf = fit_classifier(train, features, jobs=jobs)
            for part, sample in [("val", val), ("test", test)]:
                p = probability(clf, sample, features)
                route = (p > .5) & sample.agree.eq(0).to_numpy()
                rows.append({"version": version, "model": model, "variant": name, "split": part,
                             **policy_metrics(sample, route)})
                pred = sample[["item_key", "benchmark", "model", "version", "split", "dp", "mt"]].copy()
                pred["variant"], pred["p_MT"], pred["route_MT"] = name, p, route
                predictions.append(pred)
                informative = sample.dp.ne(sample.mt).to_numpy()
                if informative.any():
                    calibration.append({"version": version, "model": model, "variant": name, "split": part,
                                        "n_informative": int(informative.sum()),
                                        "brier_informative": brier_score_loss(sample.mt.to_numpy()[informative], p[informative])})
            if name == "cross_plus_all":
                original = policy_metrics(val, (probability(clf, val, features) > .5) & val.agree.eq(0).to_numpy())["router"]
                for group, columns in {**GROUPS, "own_confidence": OWN, "cross_model": [c for c in CROSS if c not in OWN]}.items():
                    for repeat in range(3):
                        shuffled = val.copy()
                        rng = np.random.default_rng(500 + repeat)
                        for _, idx in val.groupby("benchmark").groups.items():
                            shuffled.loc[idx, columns] = val.loc[rng.permutation(idx), columns].to_numpy()
                        route = (probability(clf, shuffled, features) > .5) & val.agree.eq(0).to_numpy()
                        importance.append({"version": version, "model": model, "group": group, "repeat": repeat,
                                           "validation_accuracy_drop_pp": original - policy_metrics(val, route)["router"]})
    result = pd.DataFrame(rows)
    result.to_csv(out / "rq3_ablations.csv", index=False)
    pd.concat(predictions).to_csv(out / "rq3_predictions.csv", index=False)
    pd.DataFrame(importance).to_csv(out / "rq3_group_permutation_validation.csv", index=False)
    pd.DataFrame(calibration).to_csv(out / "rq3_calibration.csv", index=False)
    selected = result[result.split == "val"].sort_values(["version", "model", "router", "variant"], ascending=[True, True, False, True]).groupby(["version", "model"]).head(1)
    selected[["version", "model", "variant", "router"]].rename(columns={"router": "validation_accuracy"}).to_csv(out / "rq3_selected_on_validation.csv", index=False)
    paired = []
    P = pd.concat(predictions)
    for (version, model, split), g in P.groupby(["version", "model", "split"]):
        base = g[g.variant == "cross_confidence"].set_index("item_key")
        bcorrect = np.where(base.route_MT, base.mt, base.dp)
        for name, variant in g.groupby("variant"):
            variant = variant.set_index("item_key").reindex(base.index)
            gains = 100 * (np.where(variant.route_MT, variant.mt, variant.dp) - bcorrect)
            lo, hi = bootstrap_mean(gains)
            paired.append({"version": version, "model": model, "split": split, "variant": name,
                           "gain_over_confidence_pp": gains.mean(), "ci_low": lo, "ci_high": hi})
    pd.DataFrame(paired).to_csv(out / "rq3_paired_vs_confidence.csv", index=False)


def transfer_experiments(W: pd.DataFrame, out: Path, jobs: int = 2) -> None:
    rows = []
    for (version, model), s in W.groupby(["version", "model"]):
        dev = s[s.split.isin(["train", "val"])]
        for benchmark in sorted(dev.benchmark.unique()):
            train, held = dev[dev.benchmark != benchmark], dev[dev.benchmark == benchmark]
            for name, features in {"source_translation": STRUCTURE, "cross_confidence": CROSS,
                                   "cross_plus_all": CROSS + STRUCTURE}.items():
                clf = fit_classifier(train, features, jobs=jobs)
                route = (probability(clf, held, features) > .5) & held.agree.eq(0).to_numpy()
                rows.append({"version": version, "model": model, "held_benchmark": benchmark, "variant": name,
                             "evaluation": "leave_one_benchmark_out_development_only", **policy_metrics(held, route)})
        train = s[s.split == "train"].copy()
        rng = np.random.default_rng(128)
        for _, idx in train.groupby("benchmark").groups.items():
            train.loc[idx, ["dp", "mt"]] = train.loc[rng.permutation(idx), ["dp", "mt"]].to_numpy()
        clf = fit_classifier(train, CROSS + STRUCTURE, jobs=jobs)
        held = s[s.split == "val"]
        route = (probability(clf, held, CROSS + STRUCTURE) > .5) & held.agree.eq(0).to_numpy()
        rows.append({"version": version, "model": model, "held_benchmark": "all", "variant": "shuffled_label_control",
                     "evaluation": "validation_sanity_control", **policy_metrics(held, route)})
    pd.DataFrame(rows).to_csv(out / "rq3_transfer_and_controls.csv", index=False)


def version_comparison(populations: dict[str, pd.DataFrame], out: Path) -> None:
    rows = []
    versions = list(populations)
    for i, old in enumerate(versions):
        for new in versions[i+1:]:
            shared = populations[old].merge(populations[new], on=["item_key", "model", "benchmark", "split"], suffixes=("_old", "_new"), validate="one_to_one")
            for keys, s in shared.groupby(["model", "split", "benchmark"]):
                source_changed = s.source_sha256_new.ne(s.source_sha256_old)
                n_source_changed = int(source_changed.sum())
                s = s[~source_changed]
                if not len(s):
                    continue
                gains = 100 * (s.mt_new - s.mt_old).to_numpy()
                lo, hi = bootstrap_mean(gains)
                row = dict(zip(["model", "split", "benchmark"], keys), old_version=old, new_version=new, n=len(s),
                           n_excluded_source_changed=n_source_changed,
                           MT_change_pp=gains.mean(), ci_low=lo, ci_high=hi,
                           DP_change_pp=100*(s.dp_new-s.dp_old).mean(),
                           MT_wrong_to_right=int(((s.mt_old==0)&(s.mt_new==1)).sum()),
                           MT_right_to_wrong=int(((s.mt_old==1)&(s.mt_new==0)).sum()))
                for f in ["x_num_missing", "x_new_option_collapse", "x_meta", "x_option_missing"]:
                    row[f+"_old_rate"] = (s[f+"_old"]>0).mean()
                    row[f+"_new_rate"] = (s[f+"_new"]>0).mean()
                rows.append(row)
    pd.DataFrame(rows).to_csv(out / "rq2_paired_translation_versions.csv", index=False)


def overlap_audit(W: pd.DataFrame, out: Path) -> pd.DataFrame:
    counts = W.drop_duplicates(["version", "item_key"]).groupby(["version", "source_sha256"]).agg(
        n_items=("item_key", "nunique"), n_splits=("split", "nunique"))
    counts[counts.n_items > 1].to_csv(out / "source_duplicate_clusters.csv")
    clean = []
    for (_, _), s in W.groupby(["version", "model"]):
        train_hashes = set(s[s.split=="train"].source_sha256)
        dev_hashes = set(s[s.split.isin(["train","val"])].source_sha256)
        keep = s.split.eq("train") | (s.split.eq("val") & ~s.source_sha256.isin(train_hashes)) | (s.split.eq("test") & ~s.source_sha256.isin(dev_hashes))
        clean.append(s[keep])
    filtered = pd.concat(clean, ignore_index=True)
    pd.concat([W.groupby(["version","model","split"]).size().rename("before"),
               filtered.groupby(["version","model","split"]).size().rename("after")],axis=1).to_csv(out/"source_overlap_audit.csv")
    return filtered


def instruction_control(version: str, items: pd.DataFrame, paths: list[Path], split: pd.Series, out: Path) -> None:
    rows = []
    gold = items.set_index("item_key").gold
    benchmark = items.set_index("item_key").benchmark
    for path in paths[-2:]:
        d = pd.read_csv(path, dtype={"item_key": str})
        d["correct"] = d.pred.eq(d.item_key.map(gold)).astype(int)
        w = d.pivot(index="item_key", columns="condition", values="correct")
        if "direct_en_instruction" not in w:
            continue
        w["benchmark"], w["split"] = w.index.map(benchmark), w.index.map(split)
        for (b, part), s in w.groupby(["benchmark", "split"]):
            harm = s[(s.direct == 1) & (s.mt == 0)]
            rows.append({"version": version, "model": path.parent.name, "benchmark": b, "split": part,
                         "n": len(s), "n_harm": len(harm), "DP": 100*s.direct.mean(),
                         "BN_question_EN_instruction": 100*s.direct_en_instruction.mean(), "MT": 100*s.mt.mean(),
                         "harm_control_correct": int(harm.direct_en_instruction.sum()),
                         "harm_control_wrong": int((harm.direct_en_instruction==0).sum())})
    pd.DataFrame(rows).to_csv(out / f"rq2_instruction_control_{version}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", choices=["v1", "v2", "v3"], default=["v1", "v2"])
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--skip-transfer", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    populations, provenance = {}, {}
    for version in args.versions:
        print(f"load {version}", flush=True)
        W, items, paths = load_population(version)
        provenance[version] = {str(p): digest(p) for p in dict.fromkeys(paths)}
        populations[version] = add_structure(W, items, args.out, version)
        items.to_csv(args.out / f"items_{version}.csv", index=False)
        instruction_control(version, items, paths, W.drop_duplicates("item_key").set_index("item_key").split, args.out)
    W = pd.concat(populations.values(), ignore_index=True)
    clean = overlap_audit(W, args.out)
    W.to_csv(args.out / "population_signals.csv", index=False)
    manifest = {"seed": 0, "versions": args.versions, "classifier": "RandomForestClassifier",
                "n_estimators": 300, "min_samples_leaf": 60, "threshold": .5,
                "target": "MT correctness on training items where route correctness differs",
                "selection": "validation only; test has already been inspected in earlier work",
                "claims": "associations, exploratory reused-test replication; no causal claim from feature correlation",
                "features": variants(), "inputs_sha256": provenance,
                "code_sha256": {p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name("research_features.py")]}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pattern_tables(W, args.out)
    baseline_tables(W, args.out)
    version_comparison(populations, args.out)
    if not args.diagnostics_only:
        router_experiments(W, args.out, args.jobs)
        predictions = pd.read_csv(args.out / "rq3_predictions.csv")
        disjoint = predictions.merge(clean[["item_key","version","model","split"]], on=["item_key","version","model","split"], validate="many_to_one")
        sensitivity = []
        for keys,s in disjoint.groupby(["version","model","split","variant"]):
            sensitivity.append(dict(zip(["version","model","split","variant"],keys), **policy_metrics(s, s.route_MT.to_numpy(bool))))
        pd.DataFrame(sensitivity).to_csv(args.out / "rq3_source_disjoint_sensitivity.csv",index=False)
        if not args.skip_transfer:
            transfer_experiments(W, args.out, args.jobs)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
