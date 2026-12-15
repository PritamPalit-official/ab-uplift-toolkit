import numpy as np

from abkit import effects


def cuped_adjust(y, x):
    """Return y minus theta * (x - mean(x)), theta, and the variance reduction.
    x must be measured BEFORE the experiment (or be unaffected by it), otherwise the
    adjustment can remove part of the real effect.
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    var_x = np.var(x, ddof=1)
    theta = 0.0 if var_x == 0 else np.cov(x, y, ddof=1)[0, 1] / var_x
    adjusted = y - theta * (x - x.mean())
    reduction = 1 - np.var(adjusted, ddof=1) / np.var(y, ddof=1)
    return adjusted, theta, reduction

def cuped_effect(y_t, x_t, y_c, x_c):
    """Effect with and without CUPED. theta uses both arms pooled; x is centred on the pooled mean."""
    y_all = np.concatenate([y_t, y_c])
    x_all = np.concatenate([x_t, x_c])
    adjusted, theta, reduction = cuped_adjust(y_all, x_all)
    a_t, a_c = adjusted[:len(y_t)], adjusted[len(y_t):]
    raw = effects.welch_effect(y_t, y_c)
    adj = effects.welch_effect(a_t, a_c)
    return {
        "theta": theta, "variance_reduction": reduction, "raw": raw, "adjusted": adj,
        "ci_width_raw": raw["ci_high"] - raw["ci_low"],
        "ci_width_adjusted": adj["ci_high"] - adj["ci_low"]
    }
