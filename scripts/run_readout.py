"""Full readout. Run: python -m scripts.run_readout data/raw/hillstrom.csv"""

import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from abkit import (  # noqa: E402
    audit,
    config,
    cuped,
    effects,
    monitoring,
    multiplicity,
    policy,
    power,
    sequential,
    uplift,
)
from abkit.data import load_hillstrom  # noqa: E402

os.makedirs("results", exist_ok=True)
path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/hillstrom.csv"
df = load_hillstrom(path)
control = config.ARMS["control"]
result = {"audit": audit.basic_audit(df)}

# 1. Is the experiment valid?
p_srm, flagged = audit.srm_test(list(df[config.ARM_COL].value_counts().sort_index()))
result["srm"] = {"p_value": p_srm, "flagged": flagged}
for name in ("mens", "womens"):
    bal = audit.balance_table(
        df,
        config.ARM_COL,
        control,
        config.ARMS[name],
        config.COVARIATES_NUM,
        config.COVARIATES_CAT,
    )
    result[f"balance_{name}"] = bal[bal["flag"]].to_dict("records")
result["chi2"] = audit.chi2_balance(df, config.ARM_COL, config.COVARIATES_CAT).to_dict("records")

# 2. Effects, one row per (arm, outcome)
rows, pvals = [], []
for name in ("mens", "womens"):
    t, c = df[df[config.ARM_COL] == config.ARMS[name]], df[df[config.ARM_COL] == control]
    for outcome in config.OUTCOMES:
        if outcome in config.BINARY_OUTCOMES:
            res = effects.prop_effect(t[outcome], c[outcome])
        else:
            res = effects.welch_effect(t[outcome], c[outcome])
            res["bootstrap"] = effects.bootstrap_diff(t[outcome], c[outcome])
            res["two_part"] = effects.two_part_spend(t[outcome], c[outcome])
        # 3. CUPED with the pre-experiment covariate
        cu = cuped.cuped_effect(
            t[outcome].to_numpy(float),
            t[config.PRE_COVARIATE].to_numpy(float),
            c[outcome].to_numpy(float),
            c[config.PRE_COVARIATE].to_numpy(float),
        )
        res["cuped_variance_reduction"] = cu["variance_reduction"]
        res["cuped_ci_width_ratio"] = cu["ci_width_adjusted"] / cu["ci_width_raw"]
        rows.append({"arm": name, "outcome": outcome, **res})
        pvals.append(res["p_value"])

holm_p, holm_rej = multiplicity.holm(pvals, config.ALPHA)
bh_p, bh_rej = multiplicity.benjamini_hochberg(pvals, config.ALPHA)
for r, hp, hr, bp, br in zip(rows, holm_p, holm_rej, bh_p, bh_rej):
    r.update({"holm_p": hp, "holm_reject": bool(hr), "bh_p": bp, "bh_reject": bool(br)})
result["effects"] = rows

# 4. Power
n_arm = int(df[config.ARM_COL].value_counts().min())
base = df.loc[df[config.ARM_COL] == control, "conversion"].mean()
result["power"] = {
    "control_conversion": base,
    "n_per_arm": n_arm,
    "mde_abs_conversion": power.mde_two_prop(base, n_arm),
    "n_per_arm_for_20pct_relative_lift": power.sample_size_two_prop(base, 0.2 * base),
}

# 5. Uplift models on a fixed 70/30 split, any email versus none, outcome = spend
rng = np.random.default_rng(config.SEED)
df["treat"] = (df[config.ARM_COL] != control).astype(int)
is_train = rng.random(len(df)) < 0.7
train, test = df[is_train], df[~is_train]
x_train = uplift.design_matrix(train, config.COVARIATES_NUM, config.COVARIATES_CAT)
x_test = uplift.design_matrix(test, config.COVARIATES_NUM, config.COVARIATES_CAT, columns=x_train.columns)
y_test, t_test = test["spend"].to_numpy(float), test["treat"].to_numpy()
models = {"t_learner": uplift.TLearner(binary=False), "s_learner": uplift.SLearner(binary=False)}
random_score = rng.random(len(test))
result["uplift"] = {}
train_scores_t = None
for name, model in models.items():
    model.fit(x_train, train["spend"].to_numpy(float), train["treat"].to_numpy())
    if name == "t_learner":
        train_scores_t = model.predict_uplift(x_train)
    score = model.predict_uplift(x_test)
    result["uplift"][name] = {
        "qini_auc": uplift.qini_auc(y_test, t_test, score),
        "lift_top30": uplift.uplift_at_k(y_test, t_test, score, 0.3),
        "deciles": uplift.decile_table(y_test, t_test, score).to_dict("records"),
    }
    models[name] = score

result["uplift"]["random"] = {
    "qini_auc": uplift.qini_auc(y_test, t_test, random_score),
    "lift_top30": uplift.uplift_at_k(y_test, t_test, random_score, 0.3),
}

# 6. Policy value, with a cost sensitivity grid
fracs = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
score = models["t_learner"]
result["policy"] = {}
for c in (0.01, config.COST_PER_EMAIL, 0.10, 0.25):
    table = policy.policy_table(y_test, t_test, score, fracs, cost=c)
    result["policy"][f"cost_{c}"] = table.to_dict("records")

# 7. Governance & PSI / Continuous SRM Monitoring
mon = monitoring.run_monitoring(
    df=df,
    train_df=train,
    holdout_df=test,
    train_scores=train_scores_t,
    holdout_scores=models["t_learner"],
)
result["monitoring"] = mon
monitoring.plot_monitoring_dashboard(mon, out_path="images/psi_and_srm_monitor.png")
with open("results/monitoring_snapshot.json", "w", encoding="utf-8") as f:
    json.dump(mon, f, indent=2, default=float)

# 8. Always-Valid Sequential Testing (mSPRT & O'Brien-Fleming) + Calibration Chart
yt_seq = df.loc[df[config.ARM_COL] == config.ARMS["womens"], "spend"].to_numpy(float)
yc_seq = df.loc[df[config.ARM_COL] == control, "spend"].to_numpy(float)
seq_res = sequential.evaluate_sequential_stream(yt_seq, yc_seq, n_checkpoints=10, alpha=config.ALPHA, tau=0.05)
result["sequential"] = {"womens_spend": seq_res}
cal_df = sequential.decile_calibration_table(y_test, t_test, models["t_learner"])
sequential.plot_msprt_and_calibration(cal_df, seq_res, out_path="images/msprt_and_calibration.png")

# Charts
fig, ax = plt.subplots(figsize=(6, 4))
for name in ("t_learner", "s_learner"):
    x, g = uplift.qini_curve(y_test, t_test, models[name])
    ax.plot(x, g, label=name)
ax.plot(x, g[-1] * x, "--", color="grey", label="random")
ax.set_xlabel("share of customers emailed")
ax.set_ylabel("cumulative incremental spend")
ax.legend()
fig.tight_layout()
fig.savefig("results/qini.png", dpi=150)

with open("results/readout.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, default=float)

show = ["arm", "outcome", "diff", "ci_low", "ci_high", "p_value", "holm_reject", "bh_reject"]
print(pd.DataFrame(rows)[show].to_string())
qini = {k: round(v["qini_auc"], 2) for k, v in result["uplift"].items()}
print("SRM flagged:", flagged, "| Qini AUC:", qini)
print("Monitoring:", mon["summary"])
print("saved results/readout.json, results/monitoring_snapshot.json, images/psi_and_srm_monitor.png, and results/qini.png")
