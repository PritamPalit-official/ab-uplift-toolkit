import numpy as np
import pandas as pd
from scipy import stats

from abkit import config


def smd_numeric(a, b):
    """Standardised mean difference between two samples."""
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return 0.0 if pooled == 0 else (np.mean(a) - np.mean(b)) / pooled

def balance_table(df, arm_col, control, treat, numeric, categorical):
    """SMD per covariate, control versus one arm. Categorical covariates give one row per level."""
    c, t = df[df[arm_col] == control], df[df[arm_col] == treat]
    rows = []
    for col in numeric:
        rows.append({"covariate": col, "smd": smd_numeric(t[col], c[col])})
    for col in categorical:
        for level in sorted(df[col].dropna().unique()):
            smd = smd_numeric((t[col] == level).astype(float), (c[col] == level).astype(float))
            rows.append({"covariate": f"{col}={level}", "smd": smd})
    out = pd.DataFrame(rows)
    out["flag"] = out["smd"].abs() > config.SMD_FLAG
    return out

def chi2_balance(df, arm_col, categorical):
    """Chi-square test of independence between arm and each categorical covariate."""
    rows = []
    for col in categorical:
        table = pd.crosstab(df[arm_col], df[col])
        chi2, p, _, _ = stats.chi2_contingency(table)
        rows.append({"covariate": col, "chi2": chi2, "p_value": p})
    return pd.DataFrame(rows)

def srm_test(counts, expected_props=None, alpha=None):
    """Sample ratio mismatch: do arm sizes match the planned split? Returns (p_value, flagged)."""
    counts = np.asarray(counts, dtype=float)
    if expected_props is None:
        expected_props = np.full(len(counts), 1 / len(counts))
    expected = np.asarray(expected_props) * counts.sum()
    _, p = stats.chisquare(counts, expected)
    return p, bool(p < (alpha if alpha is not None else config.SRM_ALPHA))

def basic_audit(df):
    return {
        "rows": len(df),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_by_column": df.isna().sum()[lambda s: s > 0].to_dict(),
        "arm_counts": df[config.ARM_COL].value_counts().to_dict()
    }
