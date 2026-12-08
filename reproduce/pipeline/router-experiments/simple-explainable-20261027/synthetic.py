import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from mixture import MixtureOfLogistic


def planted(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = (X[:, 3] + 0.3 * rng.normal(size=n) > 0).astype(int)
    return X, y


def two_regime(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    regime = X[:, 0] > 0
    logit = np.where(regime, 3.0 * X[:, 1], -3.0 * X[:, 2])
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y, regime


def run_checks():
    rows = []
    X, y = planted()
    best = max(range(X.shape[1]), key=lambda j: accuracy_score(y, (X[:, j] > 0) == 1))
    rows.append(dict(check='threshold rule finds planted feature', passed=best == 3, detail=f'chosen feature {best}'))
    recovered = []
    for c in [0.01, 0.03, 0.1, 0.3, 1.0]:
        lr = LogisticRegression(l1_ratio=1, solver='saga', C=c, max_iter=5000).fit(X, y)
        nz = np.flatnonzero(np.abs(lr.coef_[0]) > 1e-6).tolist()
        if nz == [3] and lr.coef_[0, 3] > 0:
            recovered.append(c)
    rows.append(dict(check='L1 logistic keeps only planted feature (some C in grid)', passed=bool(recovered),
                     detail=f'C values recovering it: {recovered}'))
    Xm, ym, regime = two_regime()
    mix = MixtureOfLogistic(k=2, c_expert=1.0, c_gate=1.0, iters=40, seed=0).fit(Xm, ym)
    assign = mix.regime(Xm)
    agree = max((assign == regime).mean(), (assign != regime).mean())
    rows.append(dict(check='mixture separates the two planted regimes', passed=agree > 0.9,
                     detail=f'regime agreement {agree:.3f}'))
    acc = accuracy_score(ym, mix.predict_proba(Xm) > 0.5)
    rows.append(dict(check='mixture accuracy beats a single logistic', passed=acc > accuracy_score(
        ym, LogisticRegression(max_iter=2000).fit(Xm, ym).predict(Xm)) + 0.05, detail=f'mixture acc {acc:.3f}'))
    out = pd.DataFrame(rows)
    return out
