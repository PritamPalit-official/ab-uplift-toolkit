"""FastAPI Uplift Scoring, Campaign Readout, Sequential Testing & Telemetry Service."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator, model_validator

from abkit import config, cuped, sequential, uplift
from abkit.data import load_hillstrom, make_synthetic_hillstrom

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "hillstrom.csv"
LIVE_READOUT_PATH = BASE_DIR / "results" / "readout.json"
SNAPSHOT_READOUT_PATH = BASE_DIR / "assets" / "readout_snapshot.json"
MONITORING_SNAPSHOT_PATH = BASE_DIR / "results" / "monitoring_snapshot.json"


class _JsonLogFormatter(logging.Formatter):
    """Format log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("method", "path", "status_code", "latency_ms", "batch_size", "decision"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        return json.dumps(payload)


def _configure_json_logger() -> logging.Logger:
    log = logging.getLogger("abkit.api")
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    return log


logger = _configure_json_logger()


class TelemetryStore:
    """Thread-safe in-memory telemetry collector for API requests and model operations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_monotonic = time.monotonic()
        self.requests_total = 0
        self.errors_total = 0
        self.latency_ms_sum = 0.0
        self.latency_ms_max = 0.0
        self.requests_by_endpoint: dict[str, int] = defaultdict(int)
        self.batch_rows_scored_total = 0
        self.sequential_evaluations_total = 0

    def record_request(self, endpoint: str, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self.requests_total += 1
            if status_code >= 400:
                self.errors_total += 1
            self.latency_ms_sum += latency_ms
            self.latency_ms_max = max(self.latency_ms_max, latency_ms)
            self.requests_by_endpoint[endpoint] += 1

    def record_batch(self, n_rows: int) -> None:
        with self._lock:
            self.batch_rows_scored_total += int(n_rows)

    def record_sequential(self) -> None:
        with self._lock:
            self.sequential_evaluations_total += 1

    def snapshot(self, models_loaded: list[str]) -> dict[str, Any]:
        with self._lock:
            avg_latency = (self.latency_ms_sum / self.requests_total) if self.requests_total > 0 else 0.0
            return {
                "service": "ab-uplift-toolkit",
                "version": "4.0.0",
                "uptime_seconds": round(time.monotonic() - self.started_monotonic, 3),
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
                "avg_latency_ms": round(avg_latency, 3),
                "max_latency_ms": round(self.latency_ms_max, 3),
                "requests_by_endpoint": dict(self.requests_by_endpoint),
                "batch_rows_scored_total": self.batch_rows_scored_total,
                "sequential_evaluations_total": self.sequential_evaluations_total,
                "models_loaded": models_loaded,
            }


telemetry = TelemetryStore()


class PolicyRecommendRequest(BaseModel):
    """Customer feature payload for multi-arm uplift policy recommendation."""

    recency: float = Field(..., ge=0, description="Months since last purchase")
    history: float = Field(..., ge=0, description="Historical annual spend ($)")
    mens: int = Field(..., ge=0, le=1, description="Bought men's merchandise (0/1)")
    womens: int = Field(..., ge=0, le=1, description="Bought women's merchandise (0/1)")
    newbie: int = Field(..., ge=0, le=1, description="New customer in past 12 months (0/1)")
    channel: Literal["Web", "Phone", "Multichannel"]
    zip_code: str = Field(..., description="Urban, Suburban, or Rural")
    learner: Literal["t_learner", "s_learner"] = "t_learner"
    cost_per_email: float = Field(default=config.COST_PER_EMAIL, ge=0.0)
    margin_rate: float = Field(default=config.MARGIN_RATE, gt=0.0, le=1.0)

    @field_validator("zip_code")
    @classmethod
    def normalize_and_validate_zip(cls, value: str) -> str:
        normalized = "Suburban" if value == "Surburban" else value
        if normalized not in {"Urban", "Suburban", "Rural"}:
            raise ValueError("zip_code must be one of: Urban, Suburban, Rural")
        return normalized


class PolicyRecommendResponse(BaseModel):
    """Predicted per-arm uplift and cost-adjusted targeting recommendation."""

    learner: str
    uplift_womens_email: float
    uplift_mens_email: float
    recommended_arm: str
    expected_incremental_value: float


class BatchPolicyScoreRequest(BaseModel):
    """Batch scoring payload for vectorized multi-arm uplift recommendations."""

    customers: list[PolicyRecommendRequest] = Field(..., min_length=1, max_length=10000)


class BatchPolicyScoreResponse(BaseModel):
    """Batch scoring response with per-customer recommendations and aggregate telemetry."""

    count: int
    latency_ms: float
    recommended_arm_counts: dict[str, int]
    total_expected_incremental_value: float
    predictions: list[PolicyRecommendResponse]


class CupedRequest(BaseModel):
    """Pre- and post-experiment arrays for CUPED variance reduction."""

    y_pre: list[float] = Field(..., min_length=4)
    y_post: list[float] = Field(..., min_length=4)
    treat: list[int] = Field(..., min_length=4)

    @model_validator(mode="after")
    def validate_arrays(self) -> CupedRequest:
        if not (len(self.y_pre) == len(self.y_post) == len(self.treat)):
            raise ValueError("y_pre, y_post, and treat must have equal length.")
        if any(t not in (0, 1) for t in self.treat):
            raise ValueError("treat must contain only binary indicators 0 or 1.")
        n_treat = sum(self.treat)
        n_ctrl = len(self.treat) - n_treat
        if n_treat < 2 or n_ctrl < 2:
            raise ValueError("treat must contain at least 2 treated (1) and 2 control (0) rows.")
        if not np.all(np.isfinite(self.y_pre)) or not np.all(np.isfinite(self.y_post)):
            raise ValueError("y_pre and y_post must contain finite numeric values.")
        return self


class CupedResponse(BaseModel):
    """CUPED theta, variance reduction percentage, and adjusted inference metrics."""

    theta: float
    variance_reduction: float
    variance_reduction_pct: float
    raw_diff: float
    adjusted_diff: float
    raw_p_value: float
    adjusted_p_value: float
    ci_width_raw: float
    ci_width_adjusted: float
    ci_width_ratio: float


class SequentialEvaluateRequest(BaseModel):
    """Multi-checkpoint stream payload for Always-Valid mSPRT and O'Brien-Fleming evaluation."""

    y_treat: list[float] = Field(..., min_length=4)
    y_control: list[float] = Field(..., min_length=4)
    n_checkpoints: int = Field(default=10, ge=1, le=50)
    alpha: float = Field(default=config.ALPHA, gt=0.0, lt=1.0)
    tau: float = Field(default=0.05, gt=0.0, le=5.0)

    @model_validator(mode="after")
    def validate_finite(self) -> SequentialEvaluateRequest:
        if not np.all(np.isfinite(self.y_treat)) or not np.all(np.isfinite(self.y_control)):
            raise ValueError("y_treat and y_control must contain finite numeric values.")
        return self


class SequentialEvaluateResponse(BaseModel):
    """Sequential early-stopping summary and per-checkpoint trajectory."""

    summary: dict[str, Any]
    checkpoints: list[dict[str, Any]]


class UpliftModelRegistry:
    """Fits and caches per-arm T-Learner and S-Learner models on Hillstrom 64k training split."""

    def __init__(self) -> None:
        df = load_hillstrom(RAW_DATA_PATH) if RAW_DATA_PATH.exists() else make_synthetic_hillstrom(n=64000, seed=config.SEED)
        rng = np.random.default_rng(config.SEED)
        is_train = rng.random(len(df)) < 0.7
        train_df = df[is_train].copy()

        x_all = uplift.design_matrix(train_df, config.COVARIATES_NUM, config.COVARIATES_CAT)
        self.feature_columns = x_all.columns
        self.models: dict[str, dict[str, Any]] = {"t_learner": {}, "s_learner": {}}

        control_label = config.ARMS["control"]
        for arm_key in ("womens", "mens"):
            arm_label = config.ARMS[arm_key]
            mask = train_df[config.ARM_COL].isin([control_label, arm_label])
            sub = train_df.loc[mask]
            x_sub = uplift.design_matrix(sub, config.COVARIATES_NUM, config.COVARIATES_CAT, columns=self.feature_columns)
            y_sub = sub["spend"].to_numpy(dtype=float)
            t_sub = (sub[config.ARM_COL] == arm_label).astype(int).to_numpy()

            self.models["t_learner"][arm_key] = uplift.TLearner(binary=False, seed=config.SEED).fit(x_sub, y_sub, t_sub)
            self.models["s_learner"][arm_key] = uplift.SLearner(binary=False, seed=config.SEED).fit(x_sub, y_sub, t_sub)

    @staticmethod
    def _choose_arm(
        uplift_womens: float,
        uplift_mens: float,
        margin_rate: float,
        cost_per_email: float,
    ) -> tuple[str, float]:
        net_womens = margin_rate * uplift_womens - cost_per_email
        net_mens = margin_rate * uplift_mens - cost_per_email
        if max(net_womens, net_mens) <= 0.0:
            return config.ARMS["control"], 0.0
        if net_womens >= net_mens:
            return config.ARMS["womens"], float(net_womens)
        return config.ARMS["mens"], float(net_mens)

    def score(self, payload: PolicyRecommendRequest) -> PolicyRecommendResponse:
        return self.score_batch([payload])[0]

    def score_batch(self, payloads: list[PolicyRecommendRequest]) -> list[PolicyRecommendResponse]:
        rows = [
            {
                "recency": p.recency,
                "history": p.history,
                "mens": p.mens,
                "womens": p.womens,
                "newbie": p.newbie,
                "channel": p.channel,
                "zip_code": p.zip_code,
            }
            for p in payloads
        ]
        df_rows = pd.DataFrame(rows)
        x_all = uplift.design_matrix(df_rows, config.COVARIATES_NUM, config.COVARIATES_CAT, columns=self.feature_columns)

        results: list[PolicyRecommendResponse | None] = [None] * len(payloads)
        for learner_name in ("t_learner", "s_learner"):
            idx = [i for i, p in enumerate(payloads) if p.learner == learner_name]
            if not idx:
                continue
            x_sub = x_all.iloc[idx]
            learner_models = self.models[learner_name]
            uw_arr = learner_models["womens"].predict_uplift(x_sub)
            um_arr = learner_models["mens"].predict_uplift(x_sub)
            for pos, orig_i in enumerate(idx):
                p = payloads[orig_i]
                uw = float(uw_arr[pos])
                um = float(um_arr[pos])
                arm, ev = self._choose_arm(uw, um, p.margin_rate, p.cost_per_email)
                results[orig_i] = PolicyRecommendResponse(
                    learner=learner_name,
                    uplift_womens_email=round(uw, 6),
                    uplift_mens_email=round(um, 6),
                    recommended_arm=arm,
                    expected_incremental_value=round(ev, 6),
                )
        return [r for r in results if r is not None]


@lru_cache(maxsize=1)
def get_model_registry() -> UpliftModelRegistry:
    return UpliftModelRegistry()


def load_readout_payload() -> dict[str, Any]:
    path = LIVE_READOUT_PATH if LIVE_READOUT_PATH.exists() else SNAPSHOT_READOUT_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    if "monitoring" not in data and MONITORING_SNAPSHOT_PATH.exists():
        data["monitoring"] = json.loads(MONITORING_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    return data


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_model_registry()
    yield


app = FastAPI(
    title="A/B Test & Causal Uplift Platform API",
    version="4.0.0",
    description="Production experimentation readout, multi-arm uplift scoring, sequential mSPRT testing, and CUPED variance reduction service.",
    lifespan=lifespan,
)


@app.middleware("http")
async def structured_logging_and_metrics(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    endpoint = f"{request.method} {request.url.path}"
    telemetry.record_request(endpoint, response.status_code, latency_ms)
    logger.info(
        "http_request",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
        },
    )
    return response


@app.get("/health")
def health() -> dict[str, Any]:
    readout = load_readout_payload()
    registry = get_model_registry()
    return {
        "status": "ok",
        "service": "ab-uplift-toolkit",
        "models_loaded": list(registry.models.keys()),
        "readout_rows": readout["audit"]["rows"],
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    registry = get_model_registry()
    return telemetry.snapshot(models_loaded=list(registry.models.keys()))


@app.get("/readout")
def get_readout() -> dict[str, Any]:
    data = load_readout_payload()
    return {
        "dataset": "Hillstrom 64,000-customer experiment",
        "audit": data["audit"],
        "srm": data["srm"],
        "effects": data["effects"],
        "power": data["power"],
        "uplift_summary": {
            name: {
                "qini_auc": metrics["qini_auc"],
                "lift_top30": metrics["lift_top30"],
            }
            for name, metrics in data["uplift"].items()
        },
        "policy": data["policy"],
        "monitoring": data.get("monitoring"),
        "sequential": data.get("sequential"),
    }


@app.post("/policy/recommend", response_model=PolicyRecommendResponse)
def recommend_policy(payload: PolicyRecommendRequest) -> PolicyRecommendResponse:
    registry = get_model_registry()
    return registry.score(payload)


@app.post("/policy/batch-score", response_model=BatchPolicyScoreResponse)
def batch_score_policy(payload: BatchPolicyScoreRequest) -> BatchPolicyScoreResponse:
    t0 = time.perf_counter()
    registry = get_model_registry()
    preds = registry.score_batch(payload.customers)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    arm_counts: dict[str, int] = defaultdict(int)
    total_ev = 0.0
    for pred in preds:
        arm_counts[pred.recommended_arm] += 1
        total_ev += pred.expected_incremental_value

    telemetry.record_batch(len(preds))
    logger.info(
        "batch_score_completed",
        extra={"batch_size": len(preds), "latency_ms": latency_ms},
    )
    return BatchPolicyScoreResponse(
        count=len(preds),
        latency_ms=latency_ms,
        recommended_arm_counts=dict(arm_counts),
        total_expected_incremental_value=round(total_ev, 6),
        predictions=preds,
    )


@app.post("/cuped/variance-reduction", response_model=CupedResponse)
def cuped_variance_reduction(payload: CupedRequest) -> CupedResponse:
    y_pre = np.asarray(payload.y_pre, dtype=float)
    y_post = np.asarray(payload.y_post, dtype=float)
    treat = np.asarray(payload.treat, dtype=int)

    res = cuped.cuped_effect(
        y_t=y_post[treat == 1],
        x_t=y_pre[treat == 1],
        y_c=y_post[treat == 0],
        x_c=y_pre[treat == 0],
    )
    ci_raw = float(res["ci_width_raw"])
    ci_adj = float(res["ci_width_adjusted"])
    return CupedResponse(
        theta=round(float(res["theta"]), 6),
        variance_reduction=round(float(res["variance_reduction"]), 6),
        variance_reduction_pct=round(float(res["variance_reduction"]) * 100.0, 4),
        raw_diff=round(float(res["raw"]["diff"]), 6),
        adjusted_diff=round(float(res["adjusted"]["diff"]), 6),
        raw_p_value=float(res["raw"]["p_value"]),
        adjusted_p_value=float(res["adjusted"]["p_value"]),
        ci_width_raw=round(ci_raw, 6),
        ci_width_adjusted=round(ci_adj, 6),
        ci_width_ratio=round(ci_adj / ci_raw if ci_raw > 0 else 1.0, 6),
    )


@app.post("/sequential/evaluate", response_model=SequentialEvaluateResponse)
def evaluate_sequential(payload: SequentialEvaluateRequest) -> SequentialEvaluateResponse:
    res = sequential.evaluate_sequential_stream(
        y_treat=payload.y_treat,
        y_control=payload.y_control,
        n_checkpoints=payload.n_checkpoints,
        alpha=payload.alpha,
        tau=payload.tau,
    )
    telemetry.record_sequential()
    logger.info(
        "sequential_evaluation_completed",
        extra={"decision": res["summary"]["decision"]},
    )
    return SequentialEvaluateResponse(**res)
