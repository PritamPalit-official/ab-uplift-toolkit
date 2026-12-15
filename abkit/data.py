import numpy as np
import pandas as pd

from abkit import config

REQUIRED = [
    "recency", "history", "mens", "womens", "zip_code", "newbie", "channel",
    "segment", "visit", "conversion", "spend"
]

def load_hillstrom(path):
    """Load the Hillstrom CSV, fix the known typo, and fail loudly if the layout is not what we expect."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}; found {list(df.columns)}")
    df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})
    found = set(df[config.ARM_COL].unique())
    expected = set(config.ARMS.values())
    if found != expected:
        raise ValueError(f"arm labels {sorted(found)} differ from config.ARMS {sorted(expected)}")
    return df

def make_synthetic_hillstrom(n=64000, seed=0):
    """A Hillstrom-SHAPED synthetic dataset for practice and tests. It is not real data."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history": np.round(rng.gamma(2.0, 120.0, n), 2),
        "mens": rng.integers(0, 2, n),
        "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Suburban", "Rural"], n, p=[0.4, 0.45, 0.15]),
        "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n, p=[0.45, 0.2, 0.35]),
        "segment": rng.choice(list(config.ARMS.values()), n),
    })
    treated = (df["segment"] != config.ARMS["control"]).astype(int)
    p_visit = 0.08 + 0.00008 * df["history"] + 0.07 * treated + 0.05 * treated * df["newbie"]
    df["visit"] = (rng.random(n) < p_visit.clip(0, 0.9)).astype(int)
    p_conv = (0.004 + 0.00003 * df["history"] + 0.004 * treated * df["newbie"]).clip(0, 0.5)
    df["conversion"] = ((rng.random(n) < p_conv) & (df["visit"] == 1)).astype(int)
    df["spend"] = np.where(df["conversion"] == 1, np.round(rng.gamma(2.0, 40.0, n), 2), 0.0)
    return df
