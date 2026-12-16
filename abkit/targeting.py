"""Experiment Decision Memo & Targeting Budget Optimizer for A/B & Uplift Toolkit."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd


def compute_policy_budget_frontier(
    policy_rows: list[dict[str, Any]],
    total_eligible_users: int,
    unit_cost_usd: float,
    gross_margin_pct: float = 0.65,
    eval_sample_size: int = 19200,
    baseline_unit_cost_usd: float = 0.05,
) -> pd.DataFrame:
    """Scale holdout policy curves from eval_sample_size to full campaign volume, cost, and net profit."""
    scale = float(total_eligible_users) / float(max(eval_sample_size, 1))
    rows: list[dict[str, Any]] = []
    for item in sorted(policy_rows, key=lambda r: float(r["frac_emailed"])):
        frac = float(item["frac_emailed"])
        users_contacted = int(round(frac * total_eligible_users))
        net_val_holdout = float(item["net_value"])
        gross_rev_holdout = net_val_holdout + frac * eval_sample_size * baseline_unit_cost_usd
        gross_rev_total = gross_rev_holdout * scale
        gross_margin_total = gross_rev_total * gross_margin_pct
        send_cost_total = users_contacted * unit_cost_usd
        net_profit = gross_margin_total - send_cost_total
        roi_pct = ((net_profit / send_cost_total) * 100.0) if send_cost_total > 0 else 0.0
        rows.append(
            {
                "Target_Pct": int(round(frac * 100)),
                "Users_Contacted": users_contacted,
                "Gross_Revenue_USD": round(gross_rev_total, 2),
                "Gross_Margin_USD": round(gross_margin_total, 2),
                "Send_Cost_USD": round(send_cost_total, 2),
                "Net_Campaign_Profit_USD": round(net_profit, 2),
                "Campaign_ROI_Pct": round(roi_pct, 1),
            }
        )
    return pd.DataFrame(rows)


def generate_uplift_scored_audience(
    uplift_deciles: list[dict[str, Any]],
    n_customers: int = 2000,
    target_pct: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible customer-level T-Learner targeting export table."""
    rng = np.random.default_rng(seed)
    dec_df = pd.DataFrame(uplift_deciles).sort_values("decile")
    if "lift" in dec_df:
        mean_lifts = dec_df["lift"].to_numpy(dtype=float)
    elif "mean_pred" in dec_df:
        mean_lifts = dec_df["mean_pred"].to_numpy(dtype=float)
    else:
        mean_lifts = np.linspace(0.6, -0.1, 10)
    deciles = rng.integers(1, len(mean_lifts) + 1, size=n_customers)
    scores = np.array([mean_lifts[d - 1] + rng.normal(0.0, 0.04) for d in deciles])

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:06d}" for i in range(1, n_customers + 1)],
            "uplift_decile": deciles,
            "predicted_cate_usd": np.round(scores, 4),
        }
    ).sort_values("predicted_cate_usd", ascending=False, ignore_index=True)

    cutoff_n = max(1, int(round(len(df) * (target_pct / 100.0))))
    df["target_action"] = "HOLD_OUT"
    df.iloc[:cutoff_n, df.columns.get_loc("target_action")] = "SEND_CAMPAIGN"
    return df


def render_experiment_decision_memo_html(readout: dict[str, Any]) -> str:
    """Render an executive HTML experiment decision memo from live or snapshot readout."""
    audit_info = readout.get("audit", {})
    srm = readout.get("srm", {})
    qini = readout.get("uplift", {}).get("t_learner", {}).get("qini_auc", 0.0)

    eff_rows_html = ""
    for e in readout.get("effects", []):
        arm_label = "Men's E-Mail" if e.get("arm") == "mens" else "Women's E-Mail"
        outcome_label = str(e.get("outcome", "")).title()
        eff_rows_html += (
            "<tr>"
            f"<td>{html.escape(arm_label)}</td>"
            f"<td>{html.escape(outcome_label)}</td>"
            f"<td>{float(e.get('diff', 0.0)):+.4f}</td>"
            f"<td>{float(e.get('p_value', 1.0)):.4g}</td>"
            f"<td>{html.escape(str(e.get('reject_holm', False)))}</td>"
            f"<td>{html.escape(str(e.get('reject_bh', False)))}</td>"
            "</tr>"
        )

    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Experiment Readout Decision Memo</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:920px;margin:2rem auto;color:#0f172a}"
        "table{border-collapse:collapse;width:100%;margin-top:1rem}th,td{border:1px solid #cbd5e1;padding:8px;text-align:left}"
        "th{background:#f1f5f9}.kpi{background:#f8fafc;padding:12px 16px;border-left:4px solid #2563eb}</style></head><body>"
        "<h1>Experimentation &amp; Causal Uplift Decision Memo</h1>"
        "<div class='kpi'>"
        f"<strong>Randomized Users:</strong> {int(audit_info.get('rows', 0)):,} | "
        f"<strong>SRM p-value:</strong> {float(srm.get('p_value', 0.0)):.4f} "
        f"(Flagged: {html.escape(str(srm.get('flagged', False)))}) | "
        f"<strong>T-Learner Qini AUC:</strong> {float(qini):.2f}"
        "</div>"
        "<h2>Multi-Arm Treatment Effects (Holm &amp; BH Adjusted)</h2>"
        "<table><thead><tr><th>Arm</th><th>Outcome</th><th>Lift</th><th>Raw p-value</th>"
        f"<th>Holm Reject</th><th>BH Reject</th></tr></thead><tbody>{eff_rows_html}</tbody></table>"
        "</body></html>"
    )
