import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(THESIS / 'decision-tree-router'))
sys.path.insert(0, str(THESIS / 'bn-translation-router' / 'src'))
import common as C
from bnrouter.classifier_sweep import FEATURES
from bnrouter.research import bootstrap_mean
from mixture import MixtureOfLogistic
from synthetic import run_checks

OUT = HERE / 'results'
MODELS_FILE_TREE = THESIS / 'decision-tree-router' / 'results' / 'results.csv'
PREVIOUS_FILE = THESIS / 'router-experiments' / 'simple-routing-20261026' / 'results' / 'results.csv'


def compact_columns(frame):
    cols = list(dict.fromkeys(FEATURES + [c for c in frame.columns if c.startswith('x_')] + ['s_log_chars']))
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f'missing compact features: {missing}')
    return cols


def fit(name, hp, cols, train):
    X = train[cols].to_numpy(float)
    y = train.mt_ok.to_numpy()
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    feats = lambda f: f[cols].to_numpy(float)
    if name == 'stump_or_tree':
        tree = DecisionTreeClassifier(max_depth=hp, min_samples_leaf=20, random_state=0).fit(X, y)
        return dict(route=lambda f: tree.predict(feats(f)) == 1, text=export_text(tree, feature_names=cols),
                    table=None, size=int(tree.get_n_leaves()))
    if name in ('l1_logistic', 'scoring_system'):
        lr = LogisticRegression(l1_ratio=1, solver='saga', C=hp, max_iter=5000).fit(Z, y)
        coef = lr.coef_[0]
        active = np.flatnonzero(np.abs(coef) > 1e-9)
        if name == 'l1_logistic':
            table = pd.DataFrame({'feature': cols, 'coef_per_SD': coef, 'odds_ratio_per_SD': np.exp(coef)})
            table = table.iloc[active].sort_values('coef_per_SD', key=np.abs, ascending=False)
            return dict(route=lambda f: lr.predict_proba(scaler.transform(feats(f)))[:, 1] > 0.5,
                        text=table.to_string(index=False), table=table, size=len(active))
        med = np.median(X[:, active], axis=0)
        scale = 3.0 / np.max(np.abs(coef[active])) if len(active) else 0.0
        points = np.round(coef[active] * scale).astype(int)
        score = lambda f: ((feats(f)[:, active] > med).astype(int) * points).sum(1)
        totals = score(train)
        cuts = sorted(set(np.quantile(totals, np.linspace(0.1, 0.9, 17)).astype(int).tolist()))
        table = pd.DataFrame({'feature': [cols[i] for i in active], 'points_if_above_median': points,
                              'train_median': med.round(4)})
        return dict(score=score, cuts=cuts, text=table.to_string(index=False), table=table, size=len(active))
    if name == 'naive_bayes':
        nb = GaussianNB().fit(Z, y)
        shift = (nb.theta_[1] - nb.theta_[0]) / np.sqrt(nb.var_.mean(0))
        table = pd.DataFrame({'feature': cols, 'shift_SD_MT_correct_minus_DP_correct': shift})
        table = table.reindex(table.shift_SD_MT_correct_minus_DP_correct.abs().sort_values(ascending=False).index)
        return dict(route=lambda f: nb.predict_proba(scaler.transform(feats(f)))[:, 1] > 0.5,
                    text=table.head(12).to_string(index=False), table=table, size=12)
    if name == 'lda':
        lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(Z, y)
        table = pd.DataFrame({'feature': cols, 'weight_SD': lda.coef_[0]})
        table = table.reindex(table.weight_SD.abs().sort_values(ascending=False).index)
        return dict(route=lambda f: lda.predict_proba(scaler.transform(feats(f)))[:, 1] > 0.5,
                    text=table.head(12).to_string(index=False), table=table, size=12)
    if name == 'threshold_rule':
        best = None
        for j in range(len(cols)):
            for t in np.quantile(X[:, j], np.linspace(0.05, 0.95, 19)):
                for sign in (1, -1):
                    acc = np.mean(((sign * (X[:, j] - t)) > 0) == y)
                    if best is None or acc > best[0]:
                        best = (acc, j, t, sign)
        acc, j, t, sign = best
        op = '>' if sign > 0 else '<'
        return dict(route=lambda f: sign * (f[cols[j]].to_numpy(float) - t) > 0,
                    text=f'route to MT if {cols[j]} {op} {t:.4f}  (train accuracy {100 * acc:.2f}%)',
                    table=None, size=1)
    if name == 'mixture':
        mix = MixtureOfLogistic(k=hp['k'], c_expert=hp['c'], c_gate=1.0, iters=30, seed=0).fit(Z, y)
        rows = []
        for r, e in enumerate(mix.experts_):
            for c, w in zip(cols, e.coef_[0]):
                if abs(w) > 1e-9:
                    rows.append(dict(regime=r, feature=c, coef_per_SD=w, odds_ratio=np.exp(w)))
        table = pd.DataFrame(rows)
        shares = np.bincount(mix.regime(Z), minlength=hp['k']) / len(Z)
        gate = pd.DataFrame(mix.gate_.coef_, columns=cols)
        text = (table.to_string(index=False) + f'\nregime shares (train): {np.round(shares, 3).tolist()}\n'
                f'gate weights per SD:\n' + gate.round(3).T.to_string())
        return dict(route=lambda f: mix.predict_proba(scaler.transform(feats(f))) > 0.5, text=text,
                    table=table, size=len(table))
    raise ValueError(name)


CANDIDATES = [
    ('stump_or_tree', [1, 2, 3]),
    ('l1_logistic', [0.01, 0.03, 0.1, 0.3, 1.0]),
    ('scoring_system', [0.03, 0.1, 0.3, 1.0]),
    ('naive_bayes', [None]),
    ('lda', [None]),
    ('threshold_rule', [None]),
    ('mixture', [{'k': 2, 'c': 1.0}, {'k': 2, 'c': 0.1}, {'k': 3, 'c': 1.0}]),
]


def route_accuracy(route_fn, frame):
    r = route_fn(frame)
    return float(np.where(r, frame.mt_ok, frame.dp_ok).mean())


def select(name, cols, train, val):
    options = []
    for hp in dict(CANDIDATES)[name]:
        fitted = fit(name, hp, cols, train)
        if name == 'scoring_system':
            for cut in fitted['cuts']:
                route = (lambda f, s=fitted['score'], c=cut: s(f) >= c)
                options.append((route_accuracy(route, val), hp, cut, route, fitted))
        else:
            options.append((route_accuracy(fitted['route'], val), hp, None, fitted['route'], fitted))
    acc, hp, cut, route, fitted = max(options, key=lambda o: o[0])
    chosen = dict(hyperparameter=str(hp), cut=cut, validation_accuracy=100 * acc, explanation_size=fitted['size'])
    return chosen, route, fitted


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = run_checks()
    checks.to_csv(OUT / 'synthetic_check.csv', index=False)
    if not checks.passed.all():
        raise SystemExit('synthetic checks failed; real data not run')
    data = C.load()
    previous = pd.read_csv(PREVIOUS_FILE)
    previous = previous[previous.split.eq('test') & previous.benchmark.eq('all')
                        & previous.policy.eq('accuracy_winner')].set_index('model')
    tree_ref = pd.read_csv(MODELS_FILE_TREE).set_index('model')

    selected, fitted_all = {}, []
    for model in C.MODELS:
        frame = data[data.model.eq(model)].reset_index(drop=True)
        frame = frame.assign(mt_ok=frame.mt.astype(int), dp_ok=frame.dp.astype(int))
        cols = compact_columns(frame)
        train = frame[frame.split.eq('train') & frame.dp.ne(frame.mt)]
        val = frame[frame.split.eq('val')]
        test = frame[frame.split.eq('test')]
        selected[model] = {}
        for name, _ in CANDIDATES:
            chosen, route, fitted = select(name, cols, train, val)
            selected[model][name] = chosen
            tag = f'{name}_{model}'
            (OUT / f'explain_{tag}.txt').write_text(fitted['text'] + '\n')
            if fitted['table'] is not None:
                fitted['table'].to_csv(OUT / f'explain_{tag}.csv', index=False)
            fitted_all.append((model, name, route, test, chosen))
    (OUT / 'selected_on_validation.json').write_text(json.dumps(selected, indent=2))

    rows = []
    for model, name, route, test, chosen in fitted_all:
        correct = np.where(route(test), test.mt_ok, test.dp_ok).astype(float)
        dp = test.dp_ok.to_numpy(float)
        gain = 100 * (correct - dp)
        lo, hi = bootstrap_mean(gain)
        rows.append(dict(model=model, method=name, hyperparameter=chosen['hyperparameter'], cut=chosen['cut'],
                         explanation_size=chosen['explanation_size'], DP=100 * dp.mean(),
                         router=100 * correct.mean(), gain_vs_DP_pp=gain.mean(), ci_low=lo, ci_high=hi,
                         gain_vs_previous_RF_pp=100 * correct.mean() - previous.loc[model, 'router'],
                         gain_vs_unrestricted_tree_pp=100 * correct.mean() - tree_ref.loc[model, 'router'],
                         MT_route_share=100 * route(test).mean()))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'results.csv', index=False)
    print(table.round(2).to_string(index=False))
    (OUT / 'COMPLETE').write_text('Choices frozen on validation before test scoring. Test split exploratory.\n')


if __name__ == '__main__':
    main()
