"""Level 10 tests for Always-Valid Sequential Testing (mSPRT / OBF) and new FastAPI endpoints."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from abkit import sequential
from api import app

client = TestClient(app)


def test_msprt_evalue_and_confidence_duality():
    se = 0.05
    n_eff = 2000.0
    tau = 0.05
    alpha = 0.05
    hw = sequential.msprt_confidence_radius(se=se, n_eff=n_eff, tau=tau, alpha=alpha)
    e_below = sequential.msprt_evalue(diff=hw * 0.99, se_sq=se * se, n_eff=n_eff, tau=tau)
    e_above = sequential.msprt_evalue(diff=hw * 1.01, se_sq=se * se, n_eff=n_eff, tau=tau)
    assert e_below < 1.0 / alpha < e_above

    with pytest.raises(ValueError, match="tau"):
        sequential.msprt_evalue(0.1, 0.01, 100, tau=0.0)


def test_obrien_fleming_boundaries_properties():
    bounds = sequential.obrien_fleming_boundaries([0.2, 0.4, 0.6, 0.8, 1.0], alpha=0.05)
    assert len(bounds) == 5
    z_vals = [b["z_boundary"] for b in bounds]
    # O'Brien-Fleming critical boundaries strictly decrease toward final look
    assert all(z_vals[i] > z_vals[i + 1] for i in range(len(z_vals) - 1))
    assert np.isclose(bounds[-1]["cum_alpha_spent"], 0.05, atol=1e-5)

    with pytest.raises(ValueError, match="strictly increasing"):
        sequential.obrien_fleming_boundaries([0.5, 0.5], alpha=0.05)


def test_sequential_stream_aa_type1_error_control():
    rng = np.random.default_rng(99)
    n_sims = 120
    msprt_fp = 0
    obf_fp = 0
    for _ in range(n_sims):
        yt = rng.normal(0.0, 1.0, 600)
        yc = rng.normal(0.0, 1.0, 600)
        res = sequential.evaluate_sequential_stream(yt, yc, n_checkpoints=8, alpha=0.05, tau=0.05)
        msprt_fp += int(res["summary"]["msprt_rejected"])
        obf_fp += int(res["summary"]["obf_rejected"])
    assert msprt_fp / n_sims <= 0.05
    assert obf_fp / n_sims <= 0.10


def test_sequential_stream_detects_early_lift():
    rng = np.random.default_rng(7)
    yt = rng.normal(0.35, 1.0, 1200)
    yc = rng.normal(0.0, 1.0, 1200)
    res = sequential.evaluate_sequential_stream(yt, yc, n_checkpoints=10, alpha=0.05, tau=0.10)
    summary = res["summary"]
    assert summary["msprt_rejected"] is True
    assert summary["obf_rejected"] is True
    assert summary["decision"] == "REJECT_EARLY"
    assert summary["msprt_first_stop_checkpoint"] < 10
    assert summary["final_always_valid_p"] <= 0.05


def test_decile_calibration_and_plot_creation(tmp_path):
    rng = np.random.default_rng(12)
    n = 1000
    score = rng.normal(0.1, 0.2, n)
    treat = rng.integers(0, 2, n)
    y = 0.5 + score * treat + rng.normal(0.0, 0.3, n)

    cal = sequential.decile_calibration_table(y, treat, score, n_bins=10, n_boot=100, seed=12)
    assert len(cal) == 10
    assert (cal["ci_low"] <= cal["observed_lift"]).all()
    assert (cal["observed_lift"] <= cal["ci_high"]).all()

    seq = sequential.evaluate_sequential_stream(y[treat == 1], y[treat == 0], n_checkpoints=5, alpha=0.05, tau=0.10)
    out = sequential.plot_msprt_and_calibration(cal, seq, out_path=tmp_path / "msprt_cal.png")
    assert out.exists() and out.stat().st_size > 10000


def test_api_batch_score_endpoint():
    payload = {
        "customers": [
            {
                "recency": 2,
                "history": 350.0,
                "mens": 0,
                "womens": 1,
                "newbie": 1,
                "channel": "Web",
                "zip_code": "Surburban",
                "learner": "t_learner",
            },
            {
                "recency": 8,
                "history": 90.0,
                "mens": 1,
                "womens": 0,
                "newbie": 0,
                "channel": "Phone",
                "zip_code": "Rural",
                "learner": "s_learner",
            },
        ]
    }
    resp = client.post("/policy/batch-score", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert body["latency_ms"] >= 0.0
    assert sum(body["recommended_arm_counts"].values()) == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["learner"] == "t_learner"
    assert body["predictions"][1]["learner"] == "s_learner"

    bad = client.post("/policy/batch-score", json={"customers": []})
    assert bad.status_code == 422


def test_api_sequential_evaluate_endpoint():
    rng = np.random.default_rng(21)
    yt = rng.normal(0.30, 1.0, 800).tolist()
    yc = rng.normal(0.0, 1.0, 800).tolist()
    resp = client.post(
        "/sequential/evaluate",
        json={"y_treat": yt, "y_control": yc, "n_checkpoints": 8, "alpha": 0.05, "tau": 0.10},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["decision"] in {"REJECT_EARLY", "REJECT_FINAL", "CONTINUE"}
    assert body["summary"]["msprt_rejected"] is True
    assert len(body["checkpoints"]) == 8

    bad = client.post("/sequential/evaluate", json={"y_treat": [1.0, 2.0], "y_control": [1.0, 2.0]})
    assert bad.status_code == 422


def test_api_metrics_and_structured_json_logging(caplog):
    api_logger = logging.getLogger("abkit.api")
    records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    handler = _ListHandler()
    handler.setFormatter(api_logger.handlers[0].formatter)
    api_logger.addHandler(handler)
    try:
        r1 = client.get("/health")
        assert r1.status_code == 200
        r2 = client.get("/metrics")
        assert r2.status_code == 200
        m = r2.json()
        assert m["requests_total"] >= 2
        assert "GET /health" in m["requests_by_endpoint"]
        assert set(m["models_loaded"]) == {"t_learner", "s_learner"}
        assert any(json.loads(line).get("path") == "/health" for line in records)
    finally:
        api_logger.removeHandler(handler)
