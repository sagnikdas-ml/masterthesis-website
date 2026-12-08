import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RQ2_BT = HERE.parent
sys.path.insert(0, str(HERE.parents[2] / 'bn-translation-router' / 'src'))
from bnrouter.signals import backtranslation_signals

REPS = 2000


def read_jsonl(path):
    return pd.DataFrame([json.loads(line) for line in path.open(encoding='utf-8')])


def scored(inp, out):
    frame = inp.merge(out[['item_key', 'bt_text']], on='item_key', how='inner')
    feats = [backtranslation_signals(s, b) for s, b in zip(frame.source_bn, frame.bt_text)]
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(feats)], axis=1)


def bootstrap(values, seed=17):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(REPS)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


if __name__ == '__main__':
    clean_in = pd.read_csv(RQ2_BT / 'input.csv', dtype=str, keep_default_na=False)
    clean = scored(clean_in, read_jsonl(RQ2_BT / 'results' / 'backtranslation.jsonl'))
    clean = clean.assign(key=clean.item_key)
    synth_in = pd.read_csv(HERE / 'input.csv', dtype=str, keep_default_na=False)
    synth = scored(synth_in, read_jsonl(HERE / 'results' / 'backtranslation.jsonl'))
    synth['base'] = synth.item_key.str.split('@').str[0]
    base = clean.set_index('item_key')
    rows = []
    for variant, g in synth.groupby('variant'):
        ref = base.loc[g.base, ['bt_chrf', 'bt_num_missing']].to_numpy(float)
        cur = g[['bt_chrf', 'bt_num_missing']].to_numpy(float)
        d_chrf = 100 * (cur[:, 0] - ref[:, 0])
        lo, hi = bootstrap(d_chrf)
        y = np.r_[np.ones(len(g)), np.zeros(len(g))]
        auc_chrf = roc_auc_score(y, -np.r_[cur[:, 0], ref[:, 0]])
        auc_num = roc_auc_score(y, np.r_[cur[:, 1], ref[:, 1]])
        rows.append(dict(variant=variant, n=len(g), chrF_clean=100 * ref[:, 0].mean(),
                         chrF_variant=100 * cur[:, 0].mean(), paired_drop_pp=d_chrf.mean(),
                         ci_low=lo, ci_high=hi, share_lower=100 * (d_chrf < 0).mean(),
                         AUC_chrF=auc_chrf, AUC_number_missing=auc_num))
    out = pd.DataFrame(rows)
    (HERE / 'results').mkdir(exist_ok=True)
    out.to_csv(HERE / 'results' / 'summary.csv', index=False)
    pd.set_option('display.width', 220)
    print(out.round(3).to_string(index=False))
