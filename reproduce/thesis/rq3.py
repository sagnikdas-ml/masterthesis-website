import joblib
import numpy as np
import pandas as pd
from sklearn.tree import export_text

from . import data, stats

MODELS = {"gemma4-12b": "Gemma 4 12B", "qwen3-8b": "Qwen3 8B"}
ROUTERS = {"pareto_tree": "Decision tree", "random_forest": "Random forest"}
BENCHMARKS = {"belebele": "Belebele", "bennumeval": "BenNumEval", "bluck": "BLUCK", "bnmmlu": "BnMMLU"}
SPLITS = {"train": "Train", "val": "Validation", "test": "Test"}


def population():
    frame = data.table("rq3/population_features.parquet")
    keep = [c for c in frame.columns if c not in {"item_key", "model", "split", "benchmark", "version", "source_sha256"}]
    for column in keep:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().sum() == frame[column].ne("").sum():
            frame[column] = converted
        else:
            frame[column] = data.truth(frame[column]).astype(float)
    return frame


def split_table():
    frame = data.table("rq3/population_features.parquet", ["model", "split", "benchmark"])
    tables = {m: g.groupby(["benchmark", "split"]).size().unstack("split") for m, g in frame.groupby("model")}
    first = next(iter(tables.values()))
    assert all(t.equals(first) for t in tables.values())
    table = first[list(SPLITS)].rename(columns=SPLITS).loc[["bnmmlu", "bluck", "belebele", "bennumeval"]]
    table.index = table.index.map(BENCHMARKS)
    table.loc["Total"] = table.sum()
    return table


def reference_predictions():
    predictions = data.table("rq3/reference_predictions.parquet")
    predictions = predictions[predictions.features.eq("model_signals") & predictions.method.isin(list(ROUTERS))].copy()
    for column in ["correct", "dp_ok", "mt_ok"]:
        predictions[column] = data.truth(predictions[column]).astype(int).to_numpy()
    predictions["route_mt"] = data.truth(predictions.route_mt).astype(bool).to_numpy()
    sources = data.table("rq3/population_features.parquet", ["model", "item_key", "source_sha256", "benchmark"])
    return predictions.merge(sources, on=["model", "item_key"], validate="many_to_one")


def reference_routers():
    rows = []
    for (method, model), g in reference_predictions().groupby(["method", "model"]):
        s = stats.paired(g.dp_ok, g.correct, g.source_sha256, g.item_key)
        oracle_gain = 100 * (np.maximum(g.dp_ok, g.mt_ok) - g.dp_ok).mean()
        rows.append({"method": method, "model": model, **s, "mtbp": 100 * g.mt_ok.mean(),
                     "oracle": 100 * np.maximum(g.dp_ok, g.mt_ok).mean(), "oracle_gain": oracle_gain,
                     "captured": 100 * s["gain"] / oracle_gain, "to_mtbp": 100 * g.route_mt.mean(),
                     "outcome_changed": 100 * (g.route_mt.astype(bool) & g.dp_ok.ne(g.mt_ok)).mean()})
    out = stats.holm(pd.DataFrame(rows))
    return out.sort_values(["model", "method"]).reset_index(drop=True)


def per_benchmark():
    predictions = reference_predictions()
    rows = []
    for (model, benchmark), g in predictions.groupby(["model", "benchmark"]):
        tree, forest = g[g.method.eq("pareto_tree")], g[g.method.eq("random_forest")]
        rows.append({"model": model, "benchmark": benchmark, "n": len(tree), "dp": 100 * tree.dp_ok.mean(),
                     "mtbp": 100 * tree.mt_ok.mean(), "tree": 100 * tree.correct.mean(),
                     "forest": 100 * forest.correct.mean(),
                     "oracle": 100 * np.maximum(tree.dp_ok, tree.mt_ok).mean()})
    return pd.DataFrame(rows)


def load_router(model, method, features="model_signals"):
    return joblib.load(data.path(f"rq3/models/{model}_{method}_{features}.joblib"))


def decide(saved, frame):
    values = frame[saved["features"]].to_numpy(float)
    fitted, cut = saved["model"], saved["cut"]
    if hasattr(fitted, "estimators_"):
        if cut is None:
            return np.zeros(len(values), bool)
        return (fitted.predict_proba(values)[:, 1] > cut) & (values[:, saved["features"].index("agree")] == 0)
    return fitted.predict(values) == 1


def check_saved_routers():
    frame = population()
    predictions = reference_predictions()
    rows = []
    for model in MODELS:
        for method in ROUTERS:
            saved = load_router(model, method)
            for split in ["val", "test"]:
                part = frame[frame.model.eq(model) & frame.split.eq(split)]
                route = decide(saved, part)
                accuracy = 100 * np.where(route, part.mt, part.dp).mean()
                row = {"model": model, "method": method, "split": split, "n": len(part), "accuracy": accuracy,
                       "to_mtbp": 100 * route.mean()}
                if split == "test":
                    stored = predictions[predictions.model.eq(model) & predictions.method.eq(method)]
                    stored = stored.set_index("item_key").route_mt.reindex(part.item_key)
                    row["matches_stored_routes"] = bool((stored.to_numpy() == route).all())
                rows.append(row)
    return pd.DataFrame(rows)


def tree_text(model):
    saved = load_router(model, "pareto_tree")
    return export_text(saved["model"], feature_names=saved["features"], decimals=8, max_depth=20)


def tree_leaves(model):
    frame = population()
    validation = frame[frame.model.eq(model) & frame.split.eq("val")].reset_index(drop=True)
    saved = load_router(model, "pareto_tree")
    values = validation[saved["features"]].to_numpy(float)
    leaves = saved["model"].apply(values)
    route = decide(saved, validation)
    rows = []
    for leaf in sorted(set(leaves)):
        mask = leaves == leaf
        dp, mt = validation.dp[mask].to_numpy(), validation.mt[mask].to_numpy()
        rows.append({"leaf": int(leaf), "n": int(mask.sum()), "route": "MTBP" if route[mask][0] else "DP",
                     "dp": 100 * dp.mean(), "mtbp": 100 * mt.mean(),
                     "rescues": int(((mt > dp) & route[mask]).sum()), "harms": int(((mt < dp) & route[mask]).sum())})
    return pd.DataFrame(rows)


def routed_summary(model):
    leaves = tree_leaves(model)
    routed = leaves[leaves.route.eq("MTBP")]
    return {"routed": int(routed.n.sum()), "rescues": int(routed.rescues.sum()), "harms": int(routed.harms.sum()),
            "net": int(routed.rescues.sum() - routed.harms.sum())}


def agreement_reliability(model="qwen3-8b"):
    frame = population()
    validation = frame[frame.model.eq(model) & frame.split.eq("val")]
    agree = validation[validation.o_agree_dp.eq(1)]
    return {"n": len(agree), "dp": 100 * agree.dp.mean(), "mtbp": 100 * agree.mt.mean()}


def prompt_only():
    predictions = data.table("rq3/prompt_only/predictions.parquet")
    predictions = data.numeric(predictions, ["dp", "mt", "correct"])
    predictions["route_mt"] = data.truth(predictions.route_mt).astype(bool).to_numpy()
    selected = data.load_json("rq3/prompt_only/selected_on_validation.json")["selected"]
    rows = []
    for (model, regime, method), g in predictions.groupby(["model", "regime", "method"], sort=False):
        delta = 100 * (g.correct.to_numpy() - g.dp.to_numpy())
        lo, hi = stats.cluster_interval(delta, g.source_sha256)
        winner = max(["pareto_tree", "random_forest"], key=lambda m: selected[model][regime][m]["validation_correct"])
        rows.append({"model": model, "regime": regime, "method": method, "n": len(g), "accuracy": 100 * g.correct.mean(),
                     "dp": 100 * g.dp.mean(), "gain": delta.mean(), "lo": lo, "hi": hi, "to_mtbp": 100 * g.route_mt.mean(),
                     "validation_accuracy": selected[model][regime][method]["validation_accuracy"],
                     "validation_selected": method == winner})
    return pd.DataFrame(rows)


def cleaned():
    predictions = data.table("rq3/cleaned/predictions.parquet")
    predictions = data.numeric(predictions, ["dp", "mt", "correct"])
    selected = data.load_json("rq3/cleaned/selected_on_validation.json")
    rows = []
    for (model, method), g in predictions.groupby(["model", "router"]):
        arm = selected[f"{model}/{method}"]["selected"]
        h = g[g.arm.eq(arm)]
        rows.append({"model": model, "method": method, "arm": arm, **stats.paired(h.dp, h.correct, h.source_sha256, h.item_key)})
    return stats.holm(pd.DataFrame(rows))


def training_size():
    curves = data.table("rq3/training_size/learning_curves.parquet")
    curves = data.numeric(curves, ["fraction", "router_mean", "router_sd", "DP", "MTBP", "oracle", "gain_pp", "translation_rate"])
    selected = data.table("rq3/training_size/selected_test_results.parquet")
    selected = data.numeric(selected, ["fraction", "validation_accuracy", "n", "test_accuracy", "DP", "gain_pp", "ci_low", "ci_high"])
    return curves, selected


def task_cutoffs():
    table = data.table("rq3/ablations/task_cutoffs.parquet")
    return data.numeric(table, ["n", "before", "after", "gain", "lo", "hi", "p", "p_holm"])


def feature_families():
    return data.table("rq3/ablations/feature_families.parquet")


def tree_controls():
    return data.table("rq3/ablations/tree_controls.parquet")


def human_feature_router():
    table = data.table("rq3/ablations/human_feature_router.parquet")
    return data.numeric(table, ["n", "accuracy", "dp_accuracy", "mt_accuracy", "mt_share"])


def prompt_feature_ablation():
    table = data.table("rq3/ablations/prompt_feature_ablation.parquet")
    return data.numeric(table, ["n", "feature_count", "accuracy", "dp_accuracy", "gain_vs_dp_pp", "ci_low", "ci_high", "mt_share"])
