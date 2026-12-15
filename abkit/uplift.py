import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from abkit import config

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

def design_matrix(df, numeric, categorical, columns=None):
    """Numeric columns plus one-hot categoricals. Pass `columns` to align test with training."""
    x = pd.concat([df[numeric].astype(float), pd.get_dummies(df[categorical], dtype=float)], axis=1)
    return x if columns is None else x.reindex(columns=columns, fill_value=0.0)

def _model(binary, seed):
    cls = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
    return cls(max_depth=3, learning_rate=0.05, max_iter=150, random_state=seed)

def _predict(model, x, binary):
    return model.predict_proba(x)[:, 1] if binary else model.predict(x)

class TLearner:
    """One model on treated rows, one on control rows. Uplift = difference of predictions."""
    def __init__(self, binary=True, seed=None):
        self.binary, self.seed = binary, config.SEED if seed is None else seed

    def fit(self, x, y, treat):
        y, treat = np.asarray(y), np.asarray(treat)
        self.m1 = _model(self.binary, self.seed).fit(x[treat == 1], y[treat == 1])
        self.m0 = _model(self.binary, self.seed).fit(x[treat == 0], y[treat == 0])
        return self

    def predict_uplift(self, x):
        return _predict(self.m1, x, self.binary) - _predict(self.m0, x, self.binary)

class SLearner:
    """One model with the treatment flag as a feature. Uplift = prediction with flag 1 minus flag 0."""
    def __init__(self, binary=True, seed=None):
        self.binary, self.seed = binary, config.SEED if seed is None else seed

    def fit(self, x, y, treat):
        self.m = _model(self.binary, self.seed).fit(x.assign(treat=np.asarray(treat)), np.asarray(y))
        return self

    def predict_uplift(self, x):
        return (_predict(self.m, x.assign(treat=1), self.binary) -
                _predict(self.m, x.assign(treat=0), self.binary))

def decile_table(y, treat, score, n_bins=10):
    """Group by predicted uplift (best first) and measure the real treatment-control lift per group."""
    order = np.argsort(-np.asarray(score), kind="stable")
    y, t = np.asarray(y, dtype=float)[order], np.asarray(treat)[order]
    rows = []
    for i, idx in enumerate(np.array_split(np.arange(len(y)), n_bins), 1):
        y_t, y_c = y[idx][t[idx] == 1], y[idx][t[idx] == 0]
        se = np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c))
        rows.append({
            "decile": i, "n": len(idx), "n_treat": len(y_t), "n_control": len(y_c),
            "lift": y_t.mean() - y_c.mean(), "se": se
        })
    return pd.DataFrame(rows)

def qini_curve(y, treat, score):
    """Cumulative incremental outcome as we target more of the population, best predicted uplift first."""
    order = np.argsort(-np.asarray(score), kind="stable")
    y, t = np.asarray(y, dtype=float)[order], np.asarray(treat)[order]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    y_t, y_c = np.cumsum(y * t), np.cumsum(y * (1 - t))
    ratio = np.divide(n_t, n_c, out=np.zeros(len(y)), where=n_c > 0)
    gain = y_t - y_c * ratio
    x = np.arange(1, len(y) + 1) / len(y)
    return np.concatenate([[0.0], x]), np.concatenate([[0.0], gain])

def qini_auc(y, treat, score):
    """Area between the Qini curve and the random-targeting line. Positive = better than random."""
    x, gain = qini_curve(y, treat, score)
    return float(_trapezoid(gain - gain[-1] * x, x))

def uplift_at_k(y, treat, score, frac=0.3):
    """Treatment-control lift among the top `frac` of customers by predicted uplift."""
    k = int(round(frac * len(y)))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    y, t = np.asarray(y, dtype=float)[top], np.asarray(treat)[top]
    return float(y[t == 1].mean() - y[t == 0].mean())
