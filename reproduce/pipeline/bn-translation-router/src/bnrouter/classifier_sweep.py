from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS = ["gemma4-12b", "qwen3-8b"]
LETTERS = "ABCD"


def wide(paths: dict, gold: pd.Series | None, split: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for m, path in paths.items():
        d = pd.read_csv(path, dtype={"item_key": str})
        if gold is not None:
            d["correct"] = (d.pred == d.item_key.map(gold)).astype(float)
        cols = {"direct": "d", "mt": "m"}
        d = d[d.condition.isin(cols)]
        d["conf"] = d[[f"p_{L}" for L in LETTERS]].max(axis=1)
        keep = d.pivot_table(index="item_key", columns="condition", values=["conf", "pred", "correct"], aggfunc="first")
        keep.columns = [f"{a}_{b}" for a, b in keep.columns]
        keep = keep.reset_index()
        keep["model"] = m
        frames.append(keep)
    allm = pd.concat(frames, ignore_index=True)
    out = []
    for m in MODELS:
        own = allm[allm.model == m].set_index("item_key")
        other = allm[allm.model != m].set_index("item_key")
        o = other.reindex(own.index)
        t = pd.DataFrame(index=own.index)
        t["dp"] = own.correct_direct
        t["mt"] = own.correct_mt
        t["conf_d"] = own.conf_direct
        t["conf_m"] = own.conf_mt
        t["o_conf_d"] = o.conf_direct.values
        t["o_conf_m"] = o.conf_mt.values
        t["agree"] = (own.pred_direct == own.pred_mt).astype(float).values
        t["o_agree_mt"] = (o.pred_mt.values == own.pred_mt.values).astype(float)
        t["o_agree_dp"] = (o.pred_direct.values == own.pred_direct.values).astype(float)
        t["model"] = m
        out.append(t.reset_index())
    W = pd.concat(out, ignore_index=True)
    key = split[["benchmark", "sample_id", "split"]].copy()
    key["item_key"] = key.benchmark + ":" + key.sample_id.astype(str)
    W = W.merge(key[["item_key", "split"]], on="item_key", how="inner")
    return W


FEATURES = ["conf_d", "conf_m", "o_conf_d", "o_conf_m", "agree", "o_agree_mt", "o_agree_dp"]

CANDIDATES = {
    "logistic": [("C", c, lambda c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))) for c in (0.01, 0.1, 1.0)],
    "naive_bayes": [("", 0, lambda _: make_pipeline(StandardScaler(), GaussianNB()))],
    "knn": [("k", k, lambda k: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))) for k in (25, 75, 200)],
    "svm_rbf": [("C", c, lambda c: make_pipeline(StandardScaler(), SVC(C=c, probability=True, random_state=0))) for c in (0.3, 1.0)],
    "random_forest": [("min_leaf", n, lambda n: RandomForestClassifier(n_estimators=300, min_samples_leaf=n, random_state=0, n_jobs=-1)) for n in (20, 60)],
    "extra_trees": [("min_leaf", n, lambda n: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=n, random_state=0, n_jobs=-1)) for n in (20, 60)],
    "gradient_boosting": [("depth_leaves", n, lambda n: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=n, random_state=0)) for n in (7, 15)],
}


def gain(frame: pd.DataFrame, route: np.ndarray) -> np.ndarray:
    return 100 * (np.where(route, frame.mt.values, frame.dp.values) - frame.dp.values)


def run(W: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for name, grid in CANDIDATES.items():
        for m in MODELS:
            s = W[(W.model == m) & W.mt.notna()].reset_index(drop=True)
            tr = s[(s.split == "train") & (s.dp != s.mt)]
            va = s[s.split == "val"]
            te = s[s.split == "test"]
            best = None
            for pname, pval, make in grid:
                clf = make(pval)
                clf.fit(tr[FEATURES].values, tr.mt.values.astype(int))
                v = gain(va, (clf.predict_proba(va[FEATURES].values)[:, 1] > 0.5) & (va.dp != va.mt).values).mean()
                if best is None or v > best[0]:
                    best = (v, pname, pval, clf)
            v, pname, pval, clf = best
            route = (clf.predict_proba(te[FEATURES].values)[:, 1] > 0.5) & (te.dp != te.mt).values
            g = gain(te, route)
            bs = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(n_boot)])
            rows.append({"classifier": name, "model": m, "setting": f"{pname}={pval}", "val_gain": round(v, 2),
                         "test_gain": round(g.mean(), 2), "ci_low": round(np.percentile(bs, 2.5), 2),
                         "ci_high": round(np.percentile(bs, 97.5), 2), "n_test": len(te)})
    return pd.DataFrame(rows)
