import numpy as np
from sklearn.linear_model import LogisticRegression


class MixtureOfLogistic:
    def __init__(self, k=2, c_expert=1.0, c_gate=1.0, iters=30, seed=0):
        self.k, self.c_expert, self.c_gate, self.iters, self.seed = k, c_expert, c_gate, iters, seed

    def _gate_fit(self, X, R):
        n = X.shape[0]
        Xg = np.vstack([X] * self.k)
        yg = np.repeat(np.arange(self.k), n)
        sw = np.concatenate([R[:, j] for j in range(self.k)])
        return LogisticRegression(C=self.c_gate, max_iter=2000).fit(Xg, yg, sample_weight=sw)

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        R = rng.dirichlet(np.ones(self.k), size=n)
        for _ in range(self.iters):
            self.experts_ = [LogisticRegression(l1_ratio=1, solver='saga', C=self.c_expert,
                                                max_iter=2000).fit(X, y, sample_weight=R[:, j] + 1e-9)
                             for j in range(self.k)]
            self.gate_ = self._gate_fit(X, R)
            G = self.gate_.predict_proba(X)
            P = np.column_stack([e.predict_proba(X)[:, 1] for e in self.experts_])
            L = np.where(y[:, None] == 1, P, 1 - P)
            R = G * L
            R = R / R.sum(1, keepdims=True)
        return self

    def predict_proba(self, X):
        G = self.gate_.predict_proba(X)
        P = np.column_stack([e.predict_proba(X)[:, 1] for e in self.experts_])
        return (G * P).sum(1)

    def regime(self, X):
        return self.gate_.predict_proba(X).argmax(1)
