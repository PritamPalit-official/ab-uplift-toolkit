"""Simulations with a KNOWN truth. They are how you prove your own code is trustworthy."""
import numpy as np

from abkit import cuped, effects
from abkit.audit import srm_test


def aa_false_positive_rate(n_sims=2000, n_per_arm=2000, p0=0.1, alpha=0.05, seed=0):
    """Both arms share one true rate. The share of 'significant' results should be about alpha."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_sims):
        x_t, x_c = rng.binomial(n_per_arm, p0), rng.binomial(n_per_arm, p0)
        res = effects.two_prop(x_t, n_per_arm, x_c, n_per_arm, alpha)
        hits += res["p_value"] < alpha
    return hits / n_sims

def ci_coverage(n_sims=2000, n_per_arm=2000, p0=0.1, lift=0.02, alpha=0.05, seed=1):
    """How often the interval contains the true lift. Should be about 1 - alpha."""
    rng = np.random.default_rng(seed)
    inside = 0
    for _ in range(n_sims):
        x_t, x_c = rng.binomial(n_per_arm, p0 + lift), rng.binomial(n_per_arm, p0)
        res = effects.two_prop(x_t, n_per_arm, x_c, n_per_arm, alpha)
        inside += res["ci_low"] <= lift <= res["ci_high"]
    return inside / n_sims

def cuped_simulation(n_sims=300, n=2000, rho=0.7, effect=0.1, seed=2):
    """Outcome correlated (rho) with a pre-experiment covariate. Returns bias and variance numbers."""
    rng = np.random.default_rng(seed)
    raw, adj, widths_raw, widths_adj, reductions = [], [], [], [], []
    for _ in range(n_sims):
        x = rng.normal(size=n)
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
        treat = rng.integers(0, 2, n)
        y = y + effect * treat
        res = cuped.cuped_effect(y[treat == 1], x[treat == 1], y[treat == 0], x[treat == 0])
        raw.append(res["raw"]["diff"])
        adj.append(res["adjusted"]["diff"])
        widths_raw.append(res["ci_width_raw"])
        widths_adj.append(res["ci_width_adjusted"])
        reductions.append(res["variance_reduction"])
    return {
        "mean_raw_estimate": float(np.mean(raw)),
        "mean_adjusted_estimate": float(np.mean(adj)),
        "true_effect": effect,
        "mean_variance_reduction": float(np.mean(reductions)),
        "ci_width_ratio": float(np.mean(widths_adj) / np.mean(widths_raw))
    }

def srm_detection_rate(n_sims=500, n=10000, true_props=(0.55, 0.45), seed=3):
    """With a skewed split, how often does the SRM test flag it?"""
    rng = np.random.default_rng(seed)
    flagged = 0
    for _ in range(n_sims):
        counts = rng.multinomial(n, true_props)
        flagged += srm_test(counts)[1]
    return flagged / n_sims
