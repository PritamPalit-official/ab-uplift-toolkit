import numpy as np
import pandas as pd
import pytest

from abkit import audit, config, cuped, effects, multiplicity, policy, power, simulate, uplift
from abkit.data import REQUIRED, load_hillstrom, make_synthetic_hillstrom

# --- Data & Loader Tests ---

def test_make_synthetic_shape_and_columns():
    df = make_synthetic_hillstrom(n=1000, seed=42)
    assert len(df) == 1000
    assert set(REQUIRED).issubset(df.columns)
    assert set(df[config.ARM_COL].unique()) == set(config.ARMS.values())

def test_load_hillstrom_success(tmp_path):
    df = make_synthetic_hillstrom(n=100, seed=1)
    p = tmp_path / "test.csv"
    df.to_csv(p, index=False)
    loaded = load_hillstrom(p)
    assert len(loaded) == 100

def test_load_hillstrom_fixes_surburban_typo(tmp_path):
    df = make_synthetic_hillstrom(n=10, seed=1)
    df["zip_code"] = "Surburban"
    p = tmp_path / "test_typo.csv"
    df.to_csv(p, index=False)
    loaded = load_hillstrom(p)
    assert (loaded["zip_code"] == "Suburban").all()

def test_load_hillstrom_missing_columns_raises(tmp_path):
    df = pd.DataFrame({"recency": [1], "history": [100.0]})
    p = tmp_path / "bad.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_hillstrom(p)

def test_load_hillstrom_wrong_arms_raises(tmp_path):
    df = make_synthetic_hillstrom(n=50, seed=2)
    df["segment"] = "Wrong Arm"
    p = tmp_path / "bad_arms.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="differ from config.ARMS"):
        load_hillstrom(p)


# --- Audit & Randomization Tests ---

def test_smd_numeric_identical_and_known():
    a = np.array([10.0, 10.0, 10.0])
    assert audit.smd_numeric(a, a) == 0.0
    x, y = np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0])
    smd = audit.smd_numeric(y, x)
    assert np.isclose(smd, 1.0)

def test_balance_table():
    df = pd.DataFrame({
        "arm": ["A", "A", "B", "B"],
        "num": [10.0, 12.0, 10.0, 11.0],
        "cat": ["Urban", "Rural", "Urban", "Rural"]
    })
    bt = audit.balance_table(df, "arm", "A", "B", ["num"], ["cat"])
    assert len(bt) == 3  # num + cat=Rural + cat=Urban
    assert "flag" in bt.columns

def test_chi2_balance():
    df = pd.DataFrame({
        "arm": ["A", "A", "B", "B"] * 10,
        "channel": ["Web", "Phone", "Web", "Phone"] * 10
    })
    res = audit.chi2_balance(df, "arm", ["channel"])
    assert len(res) == 1
    assert "p_value" in res.columns

def test_srm_test_balanced_and_skewed():
    p_bal, flagged_bal = audit.srm_test([10000, 10005, 9995])
    assert p_bal > 0.05 and not flagged_bal

    p_skew, flagged_skew = audit.srm_test([15000, 10000, 5000])
    assert p_skew < 0.001 and flagged_skew

def test_basic_audit():
    df = pd.DataFrame({"segment": ["Mens E-Mail", "No E-Mail"], "x": [1, None]})
    info = audit.basic_audit(df)
    assert info["rows"] == 2
    assert "x" in info["missing_by_column"]


# --- Effects & Confidence Intervals ---

def test_two_prop_known_values():
    # 100 / 1000 vs 50 / 1000 -> 0.10 vs 0.05 -> diff = 0.05
    res = effects.two_prop(100, 1000, 50, 1000, alpha=0.05)
    assert np.isclose(res["diff"], 0.05)
    assert res["ci_low"] < 0.05 < res["ci_high"]
    assert res["p_value"] < 0.001

def test_prop_effect_arrays():
    y_t = np.array([1, 1, 0, 0, 1])
    y_c = np.array([0, 0, 0, 0, 1])
    res = effects.prop_effect(y_t, y_c)
    assert np.isclose(res["diff"], 0.6 - 0.2)

def test_welch_effect_known_values():
    y_t = np.array([10.0, 12.0, 14.0, 16.0])
    y_c = np.array([5.0, 7.0, 9.0, 11.0])
    res = effects.welch_effect(y_t, y_c)
    assert np.isclose(res["diff"], 5.0)
    assert res["ci_low"] < 5.0 < res["ci_high"]

def test_bootstrap_diff():
    y_t = np.array([10.0, 12.0, 14.0])
    y_c = np.array([5.0, 6.0, 7.0])
    res = effects.bootstrap_diff(y_t, y_c, n_boot=500, seed=42)
    assert res["ci_low"] < res["diff"] < res["ci_high"]

def test_two_part_spend():
    y_t = np.array([0.0, 0.0, 100.0, 200.0])
    y_c = np.array([0.0, 0.0, 0.0, 50.0])
    res = effects.two_part_spend(y_t, y_c, n_boot=100, seed=42)
    assert res["conv_treat"] == 0.5
    assert res["conv_control"] == 0.25
    assert res["avg_spend_given_buy_treat"] == 150.0
    assert res["avg_spend_given_buy_control"] == 50.0


# --- CUPED Tests ---

def test_cuped_adjust_preserves_mean():
    rng = np.random.default_rng(42)
    x = rng.normal(100, 15, 1000)
    y = 0.5 * x + rng.normal(0, 10, 1000)
    adj, theta, red = cuped.cuped_adjust(y, x)
    assert np.isclose(adj.mean(), y.mean(), atol=1e-5)
    assert red > 0.1

def test_cuped_effect_tighter_interval():
    rng = np.random.default_rng(42)
    n = 1000
    x_c = rng.normal(100, 15, n)
    y_c = 0.8 * x_c + rng.normal(0, 5, n)
    x_t = rng.normal(100, 15, n)
    y_t = 0.8 * x_t + rng.normal(0, 5, n) + 2.0
    res = cuped.cuped_effect(y_t, x_t, y_c, x_c)
    assert res["variance_reduction"] > 0.4
    assert res["ci_width_adjusted"] < res["ci_width_raw"]


# --- Multiplicity Tests ---

def test_holm_step_down():
    pvals = [0.005, 0.02, 0.04, 0.15]
    adj, flags = multiplicity.holm(pvals, alpha=0.05)
    assert len(adj) == 4
    assert np.all(adj[1:] >= adj[:-1])
    assert adj[0] == 0.005 * 4  # lowest p * 4

def test_benjamini_hochberg_step_up():
    pvals = [0.01, 0.04, 0.05, 0.20]
    adj, flags = multiplicity.benjamini_hochberg(pvals, alpha=0.05)
    assert len(adj) == 4
    assert np.all(adj <= 1.0)


# --- Power Analysis Tests ---

def test_sample_size_two_prop_known_guide_value():
    # Page 8: "sample size for 10% to 11% comes out near 14,750 per arm"
    n = power.sample_size_two_prop(0.10, 0.01, alpha=0.05, power=0.8)
    assert 14000 <= n <= 15500

def test_mde_two_prop_inversion():
    p0 = 0.05
    n_per_arm = 10000
    mde = power.mde_two_prop(p0, n_per_arm, alpha=0.05, power=0.8)
    n_recov = power.sample_size_two_prop(p0, mde, alpha=0.05, power=0.8)
    assert abs(n_recov - n_per_arm) < 100


# --- Uplift & Causal ML Tests ---

def test_tlearner_and_slearner():
    rng = np.random.default_rng(42)
    n = 400
    df = pd.DataFrame({"x": rng.normal(size=n)})
    treat = rng.integers(0, 2, n)
    y = 5.0 * df["x"] + 2.0 * treat + rng.normal(size=n)
    
    tl = uplift.TLearner(binary=False, seed=42).fit(df, y, treat)
    t_scores = tl.predict_uplift(df)
    assert len(t_scores) == n

    sl = uplift.SLearner(binary=False, seed=42).fit(df, y, treat)
    s_scores = sl.predict_uplift(df)
    assert len(s_scores) == n

def test_decile_table_and_qini():
    y = np.array([10.0, 0.0, 5.0, 0.0, 20.0, 0.0, 15.0, 0.0, 0.0, 0.0])
    treat = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    score = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
    dt = uplift.decile_table(y, treat, score, n_bins=2)
    assert len(dt) == 2
    auc = uplift.qini_auc(y, treat, score)
    assert isinstance(auc, float)


# --- Policy Value Tests ---

def test_policy_value_known_guide_example():
    # Page 13: "top 2 of 4 customers: value 18; all 4: value 28"
    y = np.array([10.0, 0.0, 10.0, 4.0])
    treat = np.array([1, 0, 1, 0])
    score = np.array([4, 3, 2, 1])
    # Top 2 customers (k=2):
    v2 = policy.policy_value(y, treat, score, frac=0.5, cost=1.0, margin=1.0)
    assert np.isclose(v2, 18.0)
# --- Simulation Tests ---

def test_simulation_srm_detection():
    # Extreme skew 60/40 should detect flagged easily in few runs
    rate = simulate.srm_detection_rate(n_sims=10, n=5000, true_props=(0.60, 0.40), seed=42)
    assert rate > 0.8

def test_simulation_aa_false_positive_bounds():
    # A small A/A test should return a reasonable rate within [0.0, 0.2]
    rate = simulate.aa_false_positive_rate(n_sims=50, n_per_arm=500, p0=0.1, alpha=0.05, seed=42)
    assert 0.0 <= rate <= 0.2

