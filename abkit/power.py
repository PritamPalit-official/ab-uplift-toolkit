import numpy as np
from scipy import stats


def sample_size_two_prop(p0, mde_abs, alpha=0.05, power=0.8):
    """Per-arm sample size to detect an absolute lift of `mde_abs` over baseline `p0` (two-sided)."""
    p1 = p0 + mde_abs
    p_bar = (p0 + p1) / 2
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    numerator = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(np.ceil(numerator / mde_abs ** 2))

def mde_two_prop(p0, n_per_arm, alpha=0.05, power=0.8):
    """Smallest absolute lift detectable with n_per_arm per arm. Solved by bisection."""
    low, high = 1e-9, 1 - p0 - 1e-9
    for _ in range(80):
        mid = (low + high) / 2
        if sample_size_two_prop(p0, mid, alpha, power) > n_per_arm:
            low = mid
        else:
            high = mid
    return high

def sample_size_two_mean(sd, mde, alpha=0.05, power=0.8):
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil(2 * ((z_a + z_b) * sd / mde) ** 2))
