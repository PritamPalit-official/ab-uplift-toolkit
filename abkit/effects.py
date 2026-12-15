import numpy as np
from scipy import stats

from abkit import config


def two_prop(x_t, n_t, x_c, n_c, alpha=None):
    """Difference in proportions (treatment minus control) with a Wald interval and a pooled z-test."""
    alpha = config.ALPHA if alpha is None else alpha
    p_t, p_c = x_t / n_t, x_c / n_c
    diff = p_t - p_c
    se_unpooled = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))
    z = diff / se_pool if se_pool > 0 else 0.0
    return {
        "p_treat": p_t, "p_control": p_c, "diff": diff,
        "ci_low": diff - z_crit * se_unpooled, "ci_high": diff + z_crit * se_unpooled,
        "z": z, "p_value": 2 * (1 - stats.norm.cdf(abs(z))), "n_treat": n_t, "n_control": n_c
    }

def prop_effect(y_t, y_c, alpha=None):
    y_t, y_c = np.asarray(y_t), np.asarray(y_c)
    return two_prop(int(y_t.sum()), len(y_t), int(y_c.sum()), len(y_c), alpha)

def welch_effect(y_t, y_c, alpha=None):
    """Difference in means with Welch's t-test and a Welch-Satterthwaite interval."""
    alpha = config.ALPHA if alpha is None else alpha
    y_t, y_c = np.asarray(y_t, dtype=float), np.asarray(y_c, dtype=float)
    diff = y_t.mean() - y_c.mean()
    v_t, v_c = y_t.var(ddof=1) / len(y_t), y_c.var(ddof=1) / len(y_c)
    se = np.sqrt(v_t + v_c)
    df = (v_t + v_c) ** 2 / (v_t ** 2 / (len(y_t) - 1) + v_c ** 2 / (len(y_c) - 1))
    crit = stats.t.ppf(1 - alpha / 2, df)
    t = diff / se if se > 0 else 0.0
    return {
        "mean_treat": y_t.mean(), "mean_control": y_c.mean(), "diff": diff,
        "ci_low": diff - crit * se, "ci_high": diff + crit * se, "t": t,
        "p_value": 2 * (1 - stats.t.cdf(abs(t), df)), "n_treat": len(y_t), "n_control": len(y_c)
    }

def bootstrap_diff(y_t, y_c, n_boot=2000, alpha=None, seed=None):
    """Percentile bootstrap interval for a difference in means. Useful when the outcome is skewed."""
    alpha = config.ALPHA if alpha is None else alpha
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    y_t, y_c = np.asarray(y_t, dtype=float), np.asarray(y_c, dtype=float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(y_t, len(y_t)).mean() - rng.choice(y_c, len(y_c)).mean()
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": y_t.mean() - y_c.mean(), "ci_low": low, "ci_high": high}

def two_part_spend(y_t, y_c, n_boot=2000, seed=None):
    """Split a mostly-zero outcome into (conversion rate) x (mean spend given a purchase)."""
    y_t, y_c = np.asarray(y_t, dtype=float), np.asarray(y_c, dtype=float)
    buy_t, buy_c = y_t > 0, y_c > 0
    out = {
        "conv_treat": buy_t.mean(), "conv_control": buy_c.mean(),
        "avg_spend_given_buy_treat": y_t[buy_t].mean() if buy_t.any() else np.nan,
        "avg_spend_given_buy_control": y_c[buy_c].mean() if buy_c.any() else np.nan
    }
    out["spend_per_customer_diff"] = bootstrap_diff(y_t, y_c, n_boot=n_boot, seed=seed)
    return out
