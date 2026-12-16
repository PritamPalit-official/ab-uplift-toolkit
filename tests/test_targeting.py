"""Tests for Targeting Budget Frontier, Scored Audience Export & HTML Decision Memo."""

from __future__ import annotations

import json
from pathlib import Path

from abkit.targeting import (
    compute_policy_budget_frontier,
    generate_uplift_scored_audience,
    render_experiment_decision_memo_html,
)

ROOT = Path(__file__).resolve().parents[1]


def test_targeting_frontier_and_memo() -> None:
    snap_path = ROOT / "assets" / "readout_snapshot.json"
    readout = json.loads(snap_path.read_text(encoding="utf-8"))

    eval_n = sum(int(d.get("n", 0)) for d in readout["uplift"]["t_learner"]["deciles"])
    frontier = compute_policy_budget_frontier(
        policy_rows=readout["policy"]["cost_0.05"],
        total_eligible_users=64000,
        unit_cost_usd=0.05,
        gross_margin_pct=0.65,
        eval_sample_size=eval_n,
    )
    assert len(frontier) > 0
    assert {"Target_Pct", "Users_Contacted", "Net_Campaign_Profit_USD", "Campaign_ROI_Pct"}.issubset(
        frontier.columns
    )
    assert frontier["Net_Campaign_Profit_USD"].max() < 25000.0

    scored = generate_uplift_scored_audience(
        uplift_deciles=readout["uplift"]["t_learner"]["deciles"],
        n_customers=500,
        target_pct=40,
    )
    assert len(scored) == 500
    assert (scored["target_action"] == "SEND_CAMPAIGN").sum() == 200

    memo_html = render_experiment_decision_memo_html(readout)
    assert "Experimentation &amp; Causal Uplift Decision Memo" in memo_html
    assert "64,000" in memo_html
