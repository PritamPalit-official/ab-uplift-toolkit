import numpy as np
import pandas as pd

from abkit import config


def policy_value(y, treat, score, frac, cost, margin=1.0):
    """Estimated net value of emailing the top `frac` by score, from a randomised hold-out.
    Inside the chosen group, treatment-control difference in mean outcome estimates the
    average gain per emailed customer. Value = (margin * gain - cost) * customers emailed.
    """
    y, treat = np.asarray(y, dtype=float), np.asarray(treat)
    k = int(round(frac * len(y)))
    if k == 0:
        return 0.0
    chosen = np.argsort(-np.asarray(score), kind="stable")[:k]
    y_s, t_s = y[chosen], treat[chosen]
    if t_s.sum() == 0 or (1 - t_s).sum() == 0:
        return float("nan")
    gain = y_s[t_s == 1].mean() - y_s[t_s == 0].mean()
    return float((margin * gain - cost) * k)

def policy_table(y, treat, score, fracs, cost=None, margin=None, n_boot=300, seed=None):
    cost = config.COST_PER_EMAIL if cost is None else cost
    margin = config.MARGIN_RATE if margin is None else margin
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    y, treat, score = np.asarray(y, dtype=float), np.asarray(treat), np.asarray(score)
    rows = []
    for frac in fracs:
        value = policy_value(y, treat, score, frac, cost, margin)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            boots.append(policy_value(y[idx], treat[idx], score[idx], frac, cost, margin))
        low, high = np.nanquantile(boots, [0.025, 0.975])
        rows.append({"frac_emailed": frac, "net_value": value, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)
