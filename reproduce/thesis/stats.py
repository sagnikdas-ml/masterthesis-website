import hashlib
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest

DRAWS = 5000
SEED = 20261101


def source_groups(texts):
    return pd.Series(texts).astype(str).map(
        lambda s: hashlib.sha256(re.sub(r"\s+", " ", s).strip().encode()).hexdigest())


def paired(before, after, groups, keys):
    q = pd.DataFrame({"before": np.asarray(before, int), "after": np.asarray(after, int),
                      "group": np.asarray(groups).astype(str), "key": np.asarray(keys).astype(str)})
    q["delta"] = q.after - q.before
    agg = q.groupby("group").delta.agg(["sum", "size"]).to_numpy()
    patterns, counts = np.unique(agg, axis=0, return_counts=True)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(agg), counts / counts.sum(), size=DRAWS)
    boot = 100 * (draws @ patterns[:, 0]) / (draws @ patterns[:, 1])
    unique = q.sort_values("key").drop_duplicates("group")
    up, down = int((unique.delta > 0).sum()), int((unique.delta < 0).sum())
    return {"n": len(q), "unique_n": len(unique), "before": 100 * q.before.mean(), "after": 100 * q.after.mean(),
            "gain": 100 * q.delta.mean(), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
            "rescues": int((q.delta > 0).sum()), "harms": int((q.delta < 0).sum()),
            "p": float(binomtest(up, up + down, .5).pvalue) if up + down else 1.0}


def holm(frame, column="p"):
    frame = frame.copy()
    frame["p_holm"] = np.nan
    running = 0.0
    valid = frame[column].dropna().sort_values()
    for i, (index, p) in enumerate(valid.items()):
        running = max(running, min(1.0, p * (len(valid) - i)))
        frame.loc[index, "p_holm"] = running
    return frame


def paired_items(before, after, groups, repetitions=5000, seed=20261029):
    before = np.asarray(before, dtype=int)
    after = np.asarray(after, dtype=int)
    delta = after - before
    ids, inverse = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    boot = []
    for start in range(0, repetitions, 100):
        ix = rng.integers(0, len(ids), size=(min(100, repetitions - start), len(ids)))
        boot.extend(100 * sums[ix].sum(axis=1) / sizes[ix].sum(axis=1))
    up, down = int((delta > 0).sum()), int((delta < 0).sum())
    independent = len(ids) == len(delta)
    return {"n": len(delta), "before": 100 * before.mean(), "after": 100 * after.mean(), "gain": 100 * delta.mean(),
            "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5)),
            "rescues": up, "harms": down,
            "p": float(binomtest(up, up + down, .5).pvalue) if (up + down and independent) else np.nan}


def ci_text(gain, lo, hi):
    return f"{gain:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def p_text(p):
    if pd.isna(p):
        return "n/a"
    return "<0.001" if p < .001 else f"{p:.3f}"


def cluster_interval(delta, sources, repetitions=2000, seed=17):
    codes, unique = pd.factorize(pd.Series(sources))
    sums = np.bincount(codes, weights=np.asarray(delta, float))
    sizes = np.bincount(codes)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        ix = rng.integers(0, len(unique), len(unique))
        values.append(sums[ix].sum() / sizes[ix].sum())
    return np.percentile(values, [2.5, 97.5]).tolist()
