from pathlib import Path

import numpy as np
import pandas as pd

THESIS = Path(__file__).resolve().parents[1]
LETTERS = "ABCD"
MODELS = ["gemma4-12b", "qwen3-8b"]
POPULATION = THESIS / 'bn-translation-router/runs/rq2_rq3_v3/population_signals.csv'
SCORES = THESIS / 'bn-translation-router/runs/v2_population'

def probability_features(paths: dict[str, Path]) -> pd.DataFrame:
    frames = []
    for m, path in paths.items():
        d = pd.read_csv(path, dtype={"item_key": str})
        d = d[d.condition.isin(["direct", "mt"])]
        cols = [f"p_{L}" for L in LETTERS]
        w = d.pivot_table(index="item_key", columns="condition", values=cols, aggfunc="first")
        w.columns = [f"{c}_{cond}" for c, cond in w.columns]
        w = w.reset_index()
        w["model"] = m
        frames.append(w)
    allm = pd.concat(frames, ignore_index=True)
    rows = []
    for m in MODELS:
        own = allm[allm.model == m].set_index("item_key")
        other = allm[allm.model != m].set_index("item_key").reindex(own.index)
        t = own.drop(columns="model").add_prefix("own_")
        t = t.join(other.drop(columns="model").add_prefix("oth_"))
        t["model"] = m
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)

def distribution_features(frame):
    out = frame.copy()
    groups = {}
    for owner in ['own', 'oth']:
        for route in ['direct', 'mt']:
            key = f'{owner}_{route}'
            p = frame[[f'{owner}_p_{letter}_{route}' for letter in 'ABCD']].to_numpy(float)
            if not (np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5)):
                raise ValueError('Invalid option probabilities')
            groups[key] = p
            for i in range(4):
                out[f'dist_{key}_rank{i}'] = np.sort(p, axis=1)[:, -(i+1)]
    keys = list(groups)
    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            p, q = groups[a], groups[b]
            midpoint = (p + q) / 2
            klp = np.sum(p * (np.log(np.maximum(p, 1e-12)) - np.log(np.maximum(midpoint, 1e-12))), axis=1)
            klq = np.sum(q * (np.log(np.maximum(q, 1e-12)) - np.log(np.maximum(midpoint, 1e-12))), axis=1)
            out[f'dist_{a}_{b}_js'] = (klp + klq) / 2
            out[f'dist_{a}_{b}_overlap'] = np.minimum(p, q).sum(1)
            out[f'dist_{a}_{b}_dot'] = (p * q).sum(1)
    return out

def clean_split(frame):
    train = set(frame.loc[frame.split.eq('train'), 'source_sha256'])
    dev = set(frame.loc[frame.split.isin(['train', 'val']), 'source_sha256'])
    keep = (frame.split.eq('train') |
            (frame.split.eq('val') & ~frame.source_sha256.isin(train)) |
            (frame.split.eq('test') & ~frame.source_sha256.isin(dev)))
    return frame[keep].reset_index(drop=True)


def load():
    data = pd.read_csv(POPULATION).query("version == 'v3'")
    probabilities = probability_features({m: SCORES / m / 'logprobs.csv' for m in MODELS})
    data = data.merge(probabilities, on=['model', 'item_key'], how='left', validate='one_to_one')
    data = distribution_features(data)
    return pd.concat([clean_split(s) for _, s in data.groupby('model')], ignore_index=True)
