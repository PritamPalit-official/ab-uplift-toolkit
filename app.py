"""Interactive Streamlit Dashboard for the A/B Test & Uplift Analytics Toolkit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from abkit import cuped, power

BASE_DIR = Path(__file__).resolve().parent
LIVE_READOUT = BASE_DIR / "results" / "readout.json"
SNAPSHOT_READOUT = BASE_DIR / "assets" / "readout_snapshot.json"
MONITORING_IMAGE = BASE_DIR / "images" / "psi_and_srm_monitor.png"

st.set_page_config(
    page_title="A/B Test & Uplift Analytics Explorer",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_readout() -> dict:
    path = LIVE_READOUT if LIVE_READOUT.exists() else SNAPSHOT_READOUT
    return json.loads(path.read_text(encoding="utf-8"))


readout = load_readout()
audit = readout["audit"]
srm = readout["srm"]

st.title("A/B Test & Causal Uplift Experimentation Explorer")
st.caption(
    "Hillstrom 64,000-customer campaign readout · SRM checks, Two-Part spend modeling, "
    "Holm/BH multiplicity control, CUPED variance reduction, and Qini targeting policy optimization."
)

# Top KPI Ribbon
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Randomized Users", f"{audit['rows']:,}")
k2.metric("SRM Chi-Square p-value", f"{srm['p_value']:.4f}", "Pass (No Skew)" if not srm["flagged"] else "Flagged")
k3.metric("Women's Spend Lift", "+$0.130 / user", "Holm & BH Significant")
k4.metric("T-Learner Qini AUC", f"{readout['uplift']['t_learner']['qini_auc']:.2f}", "vs 0.0 random baseline")

tab_srm, tab_effects, tab_uplift, tab_power, tab_governance = st.tabs(
    [
        "1. SRM & Randomization Audit",
        "2. Primary Effects & CUPED Lab",
        "3. Uplift Modeling & Policy Profit",
        "4. Live Power & MDE Calculator",
        "Governance & PSI Monitor",
    ]
)

with tab_srm:
    st.subheader("Arm Allocation & Sample Ratio Mismatch Check")
    arm_df = pd.DataFrame(
        [{"Arm": arm, "Customers": cnt} for arm, cnt in audit["arm_counts"].items()]
    ).set_index("Arm")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.bar_chart(arm_df)
    with c2:
        st.dataframe(arm_df, use_container_width=True)
        st.info(
            f"Duplicate rows detected: `{audit['duplicate_rows']}` | "
            f"SRM p-value: `{srm['p_value']:.4f}` (`flagged={srm['flagged']}`)."
        )

    st.subheader("Pre-Treatment Covariate Independence (Chi-Square)")
    st.dataframe(pd.DataFrame(readout["chi2"]), use_container_width=True)

with tab_effects:
    st.subheader("Multi-Arm Campaign Readout (All 6 Tests Significant After Holm & BH)")
    eff_rows = []
    for e in readout["effects"]:
        ci_l = e.get("bootstrap", {}).get("ci_low", e["ci_low"])
        ci_h = e.get("bootstrap", {}).get("ci_high", e["ci_high"])
        eff_rows.append(
            {
                "Arm": "Men's E-Mail" if e["arm"] == "mens" else "Women's E-Mail",
                "Outcome": e["outcome"].title(),
                "Absolute Lift": round(e["diff"], 5),
                "95% CI Low": round(ci_l, 5),
                "95% CI High": round(ci_h, 5),
                "Raw p-value": round(e["p_value"], 5),
                "Holm Reject": e["holm_reject"],
                "BH Reject": e["bh_reject"],
            }
        )
    st.dataframe(pd.DataFrame(eff_rows), use_container_width=True)

    st.divider()
    st.subheader("Interactive CUPED Variance Reduction Simulator")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        rho = st.slider("Pre-Experiment Covariate Correlation (rho)", 0.0, 0.90, 0.70, 0.05)
        n_sim = st.slider("Per-Arm Sample Size", 500, 10000, 2000, 500)
        true_lift = st.slider("True Simulated Lift ($)", 0.05, 1.00, 0.30, 0.05)
    rng = np.random.default_rng(42)
    x_c = rng.normal(0, 1, n_sim)
    x_t = rng.normal(0, 1, n_sim)
    noise_sd = float(np.sqrt(max(1.0 - rho ** 2, 1e-4)))
    y_c = rho * x_c + rng.normal(0, noise_sd, n_sim)
    y_t = true_lift + rho * x_t + rng.normal(0, noise_sd, n_sim)
    res = cuped.cuped_effect(y_t, x_t, y_c, x_c)
    with col_b:
        m1, m2, m3 = st.columns(3)
        m1.metric("Empirical Variance Reduction", f"{res['variance_reduction'] * 100:.1f}%", f"Theory: {(rho ** 2) * 100:.1f}%")
        m2.metric("Raw 95% CI Width", f"{res['ci_width_raw']:.4f}")
        m3.metric("CUPED 95% CI Width", f"{res['ci_width_adjusted']:.4f}", f"{(res['ci_width_adjusted'] / res['ci_width_raw']):.3f}x raw")

with tab_uplift:
    st.subheader("Decile Uplift Ranking: T-Learner vs. S-Learner")
    t_dec = pd.DataFrame(readout["uplift"]["t_learner"]["deciles"])[["decile", "lift"]].rename(columns={"lift": "T-Learner Lift"})
    s_dec = pd.DataFrame(readout["uplift"]["s_learner"]["deciles"])[["decile", "lift"]].rename(columns={"lift": "S-Learner Lift"})
    merged_dec = t_dec.merge(s_dec, on="decile").set_index("decile")
    st.bar_chart(merged_dec)

    st.subheader("Cost-Sensitive Targeting Policy Net Value ($)")
    cost_choice = st.selectbox(
        "Unit Contact Cost per E-Mail",
        options=["cost_0.01", "cost_0.05", "cost_0.1", "cost_0.25"],
        format_func=lambda k: "$" + k.split("_")[1] + " / email",
    )
    pol_df = pd.DataFrame(readout["policy"][cost_choice])
    pol_df["Targeting %"] = (pol_df["frac_emailed"] * 100).astype(int)
    best_row = pol_df.loc[pol_df["net_value"].idxmax()]
    st.line_chart(pol_df.set_index("Targeting %")[["net_value", "ci_low", "ci_high"]])
    st.success(
        f"Optimal volume at **{cost_choice.replace('cost_', '$')}/email**: "
        f"target top **{int(best_row['Targeting %'])}%** for expected net value **${best_row['net_value']:.2f}**."
    )

with tab_power:
    st.subheader("Analytical Sample Size & MDE Calculator (`abkit.power`)")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        p0 = st.number_input("Baseline Conversion Rate", min_value=0.0005, max_value=0.50, value=0.02, step=0.002, format="%.4f")
        mde_abs = st.number_input("Minimum Detectable Absolute Lift", min_value=0.0005, max_value=0.20, value=0.005, step=0.001, format="%.4f")
    with p_col2:
        alpha = st.select_slider("Significance Level (alpha)", options=[0.01, 0.05, 0.10], value=0.05)
        pwr = st.select_slider("Statistical Power (1 - beta)", options=[0.75, 0.80, 0.85, 0.90, 0.95], value=0.80)

    n_req = power.sample_size_two_prop(p0, mde_abs, alpha=alpha, power=pwr)
    st.metric("Required Customers per Arm", f"{n_req:,}", f"Total 2-arm test: {2 * n_req:,} customers")

with tab_governance:
    st.subheader("Governance & PSI Drift / Continuous SRM Monitor")
    mon = readout.get("monitoring")
    if mon:
        summary = mon["summary"]
        srm_g = mon["srm_guardrail"]
        g1, g2, g3 = st.columns(3)
        g1.metric("Max Observed PSI", f"{summary['max_psi']:.4f}", summary["overall_psi_status"])
        g2.metric("Continuous SRM Status", srm_g["alert_status"], f"Min p-value: {srm_g['min_p_value']:.4f}")
        g3.metric("Final Traffic SRM p-value", f"{srm_g['final_p_value']:.4f}", f"Chi2: {srm_g['final_chi2_stat']:.4f}")

        st.markdown("#### Covariate & Predicted Uplift PSI (Holdout vs. Training)")
        psi_df = pd.DataFrame(mon["psi"])[["feature", "kind", "psi", "status", "n_bins", "n_reference", "n_current"]]
        st.dataframe(psi_df, use_container_width=True)

        st.markdown("#### Continuous SRM Guardrail Checkpoints (Cumulative Traffic)")
        cp_df = pd.DataFrame(srm_g["checkpoints"])[["window", "pct_traffic", "n_users", "chi2_stat", "p_value", "flagged"]]
        st.line_chart(cp_df.set_index("pct_traffic")[["p_value"]])
        st.dataframe(cp_df, use_container_width=True)

        if MONITORING_IMAGE.exists():
            st.image(str(MONITORING_IMAGE), caption="PSI Drift & Continuous SRM Guardrail Snapshot", use_container_width=True)
    else:
        st.warning("Monitoring snapshot not found in readout JSON. Run `python -m scripts.run_readout data/raw/hillstrom.csv`.")
