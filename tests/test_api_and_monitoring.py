"""Tests for FastAPI endpoints and PSI / Continuous SRM monitoring."""

import numpy as np
from fastapi.testclient import TestClient

from abkit import config, monitoring
from abkit.data import make_synthetic_hillstrom
from api import app

client = TestClient(app)


# --- FastAPI Endpoint Tests ---


def test_api_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["readout_rows"] == 64000
    assert set(body["models_loaded"]) == {"t_learner", "s_learner"}


def test_api_readout_summary():
    resp = client.get("/readout")
    assert resp.status_code == 200
    body = resp.json()
    assert body["audit"]["rows"] == 64000
    assert body["srm"]["flagged"] is False
    assert len(body["effects"]) == 6
    assert body["uplift_summary"]["t_learner"]["qini_auc"] > 0


def test_api_policy_recommend_t_and_s_learner():
    payload = {
        "recency": 2,
        "history": 320.0,
        "mens": 0,
        "womens": 1,
        "newbie": 1,
        "channel": "Web",
        "zip_code": "Surburban",
        "learner": "t_learner",
    }
    resp = client.post("/policy/recommend", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["learner"] == "t_learner"
    assert isinstance(data["uplift_womens_email"], float)
    assert isinstance(data["uplift_mens_email"], float)
    assert data["recommended_arm"] in set(config.ARMS.values())
    assert data["expected_incremental_value"] >= 0.0

    payload_s = {**payload, "learner": "s_learner", "zip_code": "Urban"}
    resp_s = client.post("/policy/recommend", json=payload_s)
    assert resp_s.status_code == 200
    assert resp_s.json()["learner"] == "s_learner"


def test_api_policy_recommend_invalid_zip_rejected():
    payload = {
        "recency": 2,
        "history": 100.0,
        "mens": 1,
        "womens": 0,
        "newbie": 0,
        "channel": "Phone",
        "zip_code": "InvalidZone",
    }
    resp = client.post("/policy/recommend", json=payload)
    assert resp.status_code == 422


def test_api_cuped_variance_reduction():
    rng = np.random.default_rng(42)
    n = 400
    treat = ([0] * (n // 2)) + ([1] * (n // 2))
    y_pre = rng.normal(50.0, 10.0, n)
    t_arr = np.asarray(treat, dtype=float)
    y_post = 0.85 * y_pre + 2.5 * t_arr + rng.normal(0.0, 3.0, n)

    resp = client.post(
        "/cuped/variance-reduction",
        json={"y_pre": y_pre.tolist(), "y_post": y_post.tolist(), "treat": treat},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.5 < body["theta"] < 1.2
    assert body["variance_reduction_pct"] > 50.0
    assert body["adjusted_p_value"] < body["raw_p_value"]
    assert body["ci_width_adjusted"] < body["ci_width_raw"]


def test_api_cuped_validation_error():
    resp = client.post(
        "/cuped/variance-reduction",
        json={"y_pre": [1.0, 2.0, 3.0, 4.0], "y_post": [1.0, 2.0], "treat": [0, 0, 1, 1]},
    )
    assert resp.status_code == 422


# --- PSI Drift & Continuous SRM Guardrail Tests ---


def test_psi_numeric_monotonicity_identical_vs_shifted():
    rng = np.random.default_rng(7)
    ref = rng.normal(100.0, 15.0, 2000)

    identical = monitoring.psi_numeric(ref, ref.copy(), n_bins=10)
    assert identical["psi"] == 0.0
    assert identical["status"] == "Stable"

    shifted = ref + 40.0  # > 2.5 SD shift
    drifted = monitoring.psi_numeric(ref, shifted, n_bins=10)
    assert drifted["psi"] > 0.25
    assert drifted["status"] == "Drift"


def test_psi_categorical_identical_vs_shifted():
    ref = ["Web"] * 500 + ["Phone"] * 300 + ["Multichannel"] * 200
    identical = monitoring.psi_categorical(ref, ref.copy())
    assert identical["psi"] == 0.0
    assert identical["status"] == "Stable"

    shifted = ["Web"] * 100 + ["Phone"] * 800 + ["Multichannel"] * 100
    drifted = monitoring.psi_categorical(ref, shifted)
    assert drifted["psi"] > 0.25
    assert drifted["status"] == "Drift"


def test_continuous_srm_monitor_pass_and_alert():
    df_bal = make_synthetic_hillstrom(n=3000, seed=11)
    res_bal = monitoring.continuous_srm_monitor(df_bal, n_windows=5)
    assert res_bal["overall_flagged"] is False
    assert res_bal["alert_status"] == "PASS"
    assert len(res_bal["checkpoints"]) == 5

    # Inject strong allocation skew into second half of traffic
    df_skew = df_bal.copy()
    df_skew.iloc[1500:, df_skew.columns.get_loc(config.ARM_COL)] = config.ARMS["womens"]
    res_skew = monitoring.continuous_srm_monitor(df_skew, n_windows=5)
    assert res_skew["overall_flagged"] is True
    assert res_skew["alert_status"] == "ALERT"
    assert res_skew["min_p_value"] < config.SRM_ALPHA


def test_run_monitoring_and_plot_creation(tmp_path):
    df = make_synthetic_hillstrom(n=1200, seed=5)
    train, holdout = df.iloc[:800], df.iloc[800:]
    rng = np.random.default_rng(5)
    tr_scores = rng.normal(0.1, 0.05, len(train))
    te_scores = rng.normal(0.1, 0.05, len(holdout))

    mon = monitoring.run_monitoring(df, train, holdout, tr_scores, te_scores, n_windows=4)
    features = [row["feature"] for row in mon["psi"]]
    assert features == ["recency", "history", "channel", "predicted_uplift"]

    img_path = tmp_path / "psi_srm.png"
    out = monitoring.plot_monitoring_dashboard(mon, out_path=img_path)
    assert out.exists() and out.stat().st_size > 10000
