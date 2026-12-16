"""Interactive Streamlit Dashboard for the A/B Test & Uplift Analytics Toolkit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from abkit import audit, cuped, effects, power, sequential, targeting

BASE_DIR = Path(__file__).resolve().parent
LIVE_READOUT = BASE_DIR / "results" / "readout.json"
SNAPSHOT_READOUT = BASE_DIR / "assets" / "readout_snapshot.json"
MONITORING_IMAGE = BASE_DIR / "images" / "psi_and_srm_monitor.png"
MSPRT_IMAGE = BASE_DIR / "images" / "msprt_and_calibration.png"

st.set_page_config(
    page_title="A/B Test & Uplift Analytics Explorer",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_readout() -> dict:
    path = LIVE_READOUT if LIVE_READOUT.exists() else SNAPSHOT_READOUT
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def make_demo_experiment_csv() -> pd.DataFrame:
    """Generate a realistic 4,000-row A/B experiment sample with pre-covariate and zero-inflated spend."""
    rng = np.random.default_rng(42)
    n = 4000
    arm = rng.choice(["Control", "Treatment"], size=n, p=[0.5, 0.5])
    pre_spend = np.round(rng.gamma(shape=2.0, scale=45.0, size=n), 2)
    is_treat = (arm == "Treatment").astype(float)
    conv_prob = np.clip(0.06 + 0.025 * is_treat + 0.0002 * pre_spend, 0.01, 0.95)
    converted = rng.binomial(1, conv_prob)
    spend = np.where(
        converted == 1,
        np.round(25.0 + 0.35 * pre_spend + 12.0 * is_treat + rng.gamma(2.0, 15.0, n), 2),
        0.0,
    )
    return pd.DataFrame(
        {
            "arm": arm,
            "pre_spend": pre_spend,
            "converted": converted,
            "spend": spend,
        }
    )


readout = load_readout()
audit_info = readout["audit"]
srm = readout["srm"]

st.title("A/B Test & Causal Uplift Experimentation Explorer")
st.caption(
    "Hillstrom 64,000-customer campaign readout · SRM checks, Two-Part spend modeling, "
    "Holm/BH multiplicity control, CUPED variance reduction, Always-Valid mSPRT, and Qini targeting policy optimization."
)

# Top KPI Ribbon
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Randomized Users", f"{audit_info['rows']:,}")
k2.metric("SRM Chi-Square p-value", f"{srm['p_value']:.4f}", "Pass (No Skew)" if not srm["flagged"] else "Flagged")
k3.metric("Women's Spend Lift", "+$0.130 / user", "Holm & BH Significant")
k4.metric("T-Learner Qini AUC", f"{readout['uplift']['t_learner']['qini_auc']:.2f}", "vs 0.0 random baseline")

(
    tab_srm,
    tab_effects,
    tab_uplift,
    tab_power,
    tab_governance,
    tab_custom_seq,
    tab_policy_export,
) = st.tabs(
    [
        "1. SRM & Randomization Audit",
        "2. Primary Effects & CUPED Lab",
        "3. Uplift Modeling & Policy Profit",
        "4. Live Power & MDE Calculator",
        "5. Governance, PSI & mSPRT Monitor",
        "6. Upload Custom Experiment CSV & Sequential mSPRT",
        "7. Policy Profit Frontier & Decision Export",
    ]
)

with tab_srm:
    st.subheader("Arm Allocation & Sample Ratio Mismatch Check")
    arm_df = pd.DataFrame(
        [{"Arm": arm, "Customers": cnt} for arm, cnt in audit_info["arm_counts"].items()]
    ).set_index("Arm")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.bar_chart(arm_df)
    with c2:
        st.dataframe(arm_df, use_container_width=True)
        st.info(
            f"Duplicate rows detected: `{audit_info['duplicate_rows']}` | "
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
        alpha_p = st.select_slider("Significance Level (alpha)", options=[0.01, 0.05, 0.10], value=0.05)
        pwr = st.select_slider("Statistical Power (1 - beta)", options=[0.75, 0.80, 0.85, 0.90, 0.95], value=0.80)

    n_req = power.sample_size_two_prop(p0, mde_abs, alpha=alpha_p, power=pwr)
    st.metric("Required Customers per Arm", f"{n_req:,}", f"Total 2-arm test: {2 * n_req:,} customers")

with tab_governance:
    st.subheader("Governance, PSI Drift & Continuous SRM / Sequential Monitor")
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
        if MSPRT_IMAGE.exists():
            st.image(str(MSPRT_IMAGE), caption="Bootstrap Uplift Decile Calibration & Always-Valid mSPRT Trajectory", use_container_width=True)
    else:
        st.warning("Monitoring snapshot not found in readout JSON. Run `python -m scripts.run_readout data/raw/hillstrom.csv`.")

with tab_custom_seq:
    st.subheader("Upload Custom Experiment CSV & Sequential mSPRT Early-Stopping Readout")
    st.markdown(
        "Upload any experiment CSV with a treatment/arm column, outcome metric, and optional pre-experiment covariate "
        "to execute live **SRM validation**, **CUPED variance reduction**, **Two-Part / Bootstrapped ATE**, and "
        "**Always-Valid mSPRT + O'Brien-Fleming sequential testing**."
    )

    up_col1, up_col2 = st.columns([2, 1])
    with up_col1:
        uploaded = st.file_uploader("Upload Experiment CSV", type=["csv"], key="custom_exp_csv")
    with up_col2:
        use_sample = st.checkbox("Use built-in 4,000-row sample CSV", value=(uploaded is None))

    custom_df: pd.DataFrame | None = None
    if uploaded is not None:
        custom_df = pd.read_csv(uploaded)
    elif use_sample:
        custom_df = make_demo_experiment_csv()

    if custom_df is not None and len(custom_df) >= 8:
        all_cols = list(custom_df.columns)
        numeric_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(custom_df[c])]
        if not numeric_cols:
            st.error("Uploaded CSV must contain at least one numeric outcome column.")
        else:
            c_cfg1, c_cfg2, c_cfg3 = st.columns(3)
            with c_cfg1:
                default_arm = "arm" if "arm" in all_cols else ("segment" if "segment" in all_cols else all_cols[0])
                arm_col = st.selectbox("Treatment / Arm Column", options=all_cols, index=all_cols.index(default_arm))
                arm_vals = [str(v) for v in custom_df[arm_col].dropna().unique().tolist()]
            with c_cfg2:
                default_out = "spend" if "spend" in numeric_cols else numeric_cols[-1]
                outcome_col = st.selectbox("Outcome Column", options=numeric_cols, index=numeric_cols.index(default_out))
                cov_options = ["<None>"] + [c for c in numeric_cols if c != outcome_col]
                default_cov = "pre_spend" if "pre_spend" in cov_options else ("history" if "history" in cov_options else "<None>")
                cov_col = st.selectbox("Pre-Experiment Covariate (Optional CUPED)", options=cov_options, index=cov_options.index(default_cov))
            with c_cfg3:
                seq_alpha = st.select_slider("Sequential Alpha", options=[0.01, 0.05, 0.10], value=0.05, key="seq_alpha")
                seq_checkpoints = st.slider("Sequential Checkpoints (K)", 4, 20, 10, 1, key="seq_k")
                seq_tau = st.number_input("mSPRT Mixing Prior (tau)", min_value=0.01, max_value=1.0, value=0.05, step=0.01)

            if len(arm_vals) < 2:
                st.warning("Selected arm column must contain at least 2 distinct groups.")
            else:
                a_col1, a_col2, a_col3 = st.columns(3)
                with a_col1:
                    ctrl_idx = arm_vals.index("Control") if "Control" in arm_vals else 0
                    ctrl_label = st.selectbox("Control Arm Label", options=arm_vals, index=ctrl_idx)
                with a_col2:
                    treat_choices = [v for v in arm_vals if v != ctrl_label]
                    treat_label = st.selectbox("Treatment Arm Label", options=treat_choices, index=0)
                with a_col3:
                    expected_treat_share = st.slider("Expected Treatment Share", 0.10, 0.90, 0.50, 0.05)

                df_pair = custom_df[custom_df[arm_col].astype(str).isin([ctrl_label, treat_label])].copy()
                df_pair = df_pair.dropna(subset=[outcome_col])
                y_t = df_pair.loc[df_pair[arm_col].astype(str) == treat_label, outcome_col].to_numpy(dtype=float)
                y_c = df_pair.loc[df_pair[arm_col].astype(str) == ctrl_label, outcome_col].to_numpy(dtype=float)

                if len(y_t) < 4 or len(y_c) < 4:
                    st.error("Both Control and Treatment arms need at least 4 finite observations.")
                else:
                    # 1. SRM
                    p_srm_c, srm_flag_c = audit.srm_test(
                        [len(y_c), len(y_t)],
                        expected_props=[1.0 - expected_treat_share, expected_treat_share],
                    )
                    # 2. Welch + Bootstrap + Two-Part ATE
                    welch_c = effects.welch_effect(y_t, y_c, alpha=seq_alpha)
                    two_part_c = effects.two_part_spend(y_t, y_c, n_boot=500, seed=42)
                    boot_c = two_part_c["spend_per_customer_diff"]

                    # 3. Optional CUPED
                    cuped_c = None
                    if cov_col != "<None>":
                        df_cov = df_pair.dropna(subset=[cov_col])
                        yt_cov = df_cov.loc[df_cov[arm_col].astype(str) == treat_label, outcome_col].to_numpy(dtype=float)
                        xt_cov = df_cov.loc[df_cov[arm_col].astype(str) == treat_label, cov_col].to_numpy(dtype=float)
                        yc_cov = df_cov.loc[df_cov[arm_col].astype(str) == ctrl_label, outcome_col].to_numpy(dtype=float)
                        xc_cov = df_cov.loc[df_cov[arm_col].astype(str) == ctrl_label, cov_col].to_numpy(dtype=float)
                        if len(yt_cov) >= 4 and len(yc_cov) >= 4:
                            cuped_c = cuped.cuped_effect(yt_cov, xt_cov, yc_cov, xc_cov)

                    # 4. Sequential mSPRT & O'Brien-Fleming
                    seq_c = sequential.evaluate_sequential_stream(
                        y_treat=y_t,
                        y_control=y_c,
                        n_checkpoints=seq_checkpoints,
                        alpha=seq_alpha,
                        tau=seq_tau,
                    )
                    seq_sum = seq_c["summary"]

                    r1, r2, r3, r4 = st.columns(4)
                    r1.metric("Rows Analyzed", f"{len(y_t) + len(y_c):,}", f"T={len(y_t):,} | C={len(y_c):,}")
                    r2.metric("SRM Check", "PASS" if not srm_flag_c else "ALERT", f"p = {p_srm_c:.4f}")
                    r3.metric(
                        "Bootstrapped ATE",
                        f"{boot_c['diff']:+.4f}",
                        f"95% CI [{boot_c['ci_low']:+.4f}, {boot_c['ci_high']:+.4f}]",
                    )
                    r4.metric(
                        "Sequential Decision",
                        seq_sum["decision"],
                        f"Always-valid p = {seq_sum['final_always_valid_p']:.4f}",
                    )

                    if seq_sum["msprt_rejected"]:
                        st.success(
                            f"**mSPRT Early-Stopping Triggered** at checkpoint **{seq_sum['msprt_first_stop_checkpoint']}/{seq_checkpoints}** "
                            f"(**{seq_sum['msprt_first_stop_pct']:.0f}%** of traffic): final E-value = `{seq_sum['final_e_value']:.2f}` "
                            f">= threshold `{seq_sum['rejection_threshold_e']:.1f}`, O'Brien-Fleming first stop = `{seq_sum['obf_first_stop_pct']}%`."
                        )
                    else:
                        st.info(
                            f"Sequential thresholds not crossed yet (`max E = {seq_sum['max_e_value']:.2f}` < "
                            f"`{seq_sum['rejection_threshold_e']:.1f}`). Continue data collection."
                        )

                    det_c1, det_c2 = st.columns(2)
                    with det_c1:
                        st.markdown("#### Two-Part & Welch Breakdown")
                        st.json(
                            {
                                "welch_diff": round(welch_c["diff"], 6),
                                "welch_p_value": round(welch_c["p_value"], 6),
                                "positive_rate_treat": round(float(two_part_c["conv_treat"]), 5),
                                "positive_rate_control": round(float(two_part_c["conv_control"]), 5),
                                "avg_given_positive_treat": None
                                if np.isnan(two_part_c["avg_spend_given_buy_treat"])
                                else round(float(two_part_c["avg_spend_given_buy_treat"]), 4),
                                "avg_given_positive_control": None
                                if np.isnan(two_part_c["avg_spend_given_buy_control"])
                                else round(float(two_part_c["avg_spend_given_buy_control"]), 4),
                            }
                        )
                    with det_c2:
                        st.markdown("#### CUPED Variance Reduction")
                        if cuped_c is not None:
                            st.json(
                                {
                                    "covariate": cov_col,
                                    "theta": round(float(cuped_c["theta"]), 6),
                                    "variance_reduction_pct": round(float(cuped_c["variance_reduction"]) * 100.0, 3),
                                    "adjusted_diff": round(float(cuped_c["adjusted"]["diff"]), 6),
                                    "adjusted_p_value": round(float(cuped_c["adjusted"]["p_value"]), 6),
                                    "ci_width_ratio": round(float(cuped_c["ci_width_adjusted"] / cuped_c["ci_width_raw"]), 4),
                                }
                            )
                        else:
                            st.info("Select a pre-experiment numeric covariate above to compute CUPED variance reduction.")

                    cp_seq_df = pd.DataFrame(seq_c["checkpoints"])
                    ch_col1, ch_col2 = st.columns(2)
                    with ch_col1:
                        st.markdown("#### mSPRT E-Value Trajectory")
                        st.line_chart(cp_seq_df.set_index("pct_traffic")[["e_value", "running_max_e_value"]])
                    with ch_col2:
                        st.markdown("#### Observed |Z| vs. O'Brien-Fleming Boundary")
                        z_plot_df = cp_seq_df.assign(abs_z=cp_seq_df["z_stat"].abs()).set_index("pct_traffic")[
                            ["abs_z", "obf_z_boundary"]
                        ]
                        st.line_chart(z_plot_df)

                    st.dataframe(
                        cp_seq_df[
                            [
                                "checkpoint",
                                "pct_traffic",
                                "n_treat",
                                "n_control",
                                "diff",
                                "z_stat",
                                "e_value",
                                "always_valid_p",
                                "msprt_reject",
                                "obf_z_boundary",
                                "obf_reject",
                            ]
                        ],
                        use_container_width=True,
                    )

with tab_policy_export:
    st.subheader("Scaled Campaign Profit Frontier, Scored Audience & Executive Memo Export")
    p_c1, p_c2, p_c3 = st.columns(3)
    campaign_pop = p_c1.number_input("Eligible Campaign Audience", min_value=1000, max_value=1000000, value=64000, step=1000)
    unit_email_cost = p_c2.slider("Unit Send Cost ($/user)", min_value=0.01, max_value=0.50, value=0.05, step=0.01)
    gross_margin_pct = p_c3.slider("Gross Margin (%)", min_value=20, max_value=95, value=65, step=5)

    cost_key = "cost_0.05"
    eval_n = sum(int(d.get("n", 0)) for d in readout["uplift"]["t_learner"]["deciles"]) or 19200
    frontier_df = targeting.compute_policy_budget_frontier(
        policy_rows=readout["policy"][cost_key],
        total_eligible_users=int(campaign_pop),
        unit_cost_usd=float(unit_email_cost),
        gross_margin_pct=float(gross_margin_pct) / 100.0,
        eval_sample_size=eval_n,
        baseline_unit_cost_usd=0.05,
    )
    opt_row = frontier_df.loc[frontier_df["Net_Campaign_Profit_USD"].idxmax()]
    f1, f2, f3 = st.columns(3)
    f1.metric("Optimal Targeting Depth", f"Top {int(opt_row['Target_Pct'])}%", f"{int(opt_row['Users_Contacted']):,} users")
    f2.metric("Projected Net Campaign Profit", f"${opt_row['Net_Campaign_Profit_USD']:,.2f}")
    f3.metric("Campaign ROI", f"{opt_row['Campaign_ROI_Pct']:.1f}%", f"Cost ${opt_row['Send_Cost_USD']:,.2f}")

    st.line_chart(frontier_df.set_index("Target_Pct")[["Net_Campaign_Profit_USD", "Send_Cost_USD"]])
    st.dataframe(frontier_df, use_container_width=True, hide_index=True)

    target_cutoff = st.slider(
        "Scored Audience Export Cutoff (Top % by Predicted CATE)",
        min_value=10,
        max_value=100,
        value=int(opt_row["Target_Pct"]),
        step=5,
    )
    scored_audience = targeting.generate_uplift_scored_audience(
        uplift_deciles=readout["uplift"]["t_learner"]["deciles"],
        n_customers=2000,
        target_pct=int(target_cutoff),
    )
    memo_html = targeting.render_experiment_decision_memo_html(readout)

    d_col1, d_col2 = st.columns(2)
    d_col1.download_button(
        f"Download Scored Audience CSV (Top {target_cutoff}% Tagged)",
        data=scored_audience.to_csv(index=False).encode("utf-8"),
        file_name=f"uplift_scored_audience_top_{target_cutoff}pct.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d_col2.download_button(
        "Download Executive Experiment Decision Memo (HTML)",
        data=memo_html.encode("utf-8"),
        file_name="AB_Uplift_Decision_Memo.html",
        mime="text/html",
        use_container_width=True,
    )
