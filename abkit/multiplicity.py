import numpy as np


def holm(pvalues, alpha=0.05):
    """Holm-Bonferroni (controls the chance of ANY false positive). Returns adjusted p and reject flags."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted, adjusted <= alpha

def benjamini_hochberg(pvalues, alpha=0.05):
    """Benjamini-Hochberg (controls the share of false positives among discoveries)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adjusted = np.empty(m)
    running = 1.0
    for rank, idx in enumerate(order):
        running = min(running, p[idx] * m / (m - rank))
        adjusted[idx] = running
    return adjusted, adjusted <= alpha
