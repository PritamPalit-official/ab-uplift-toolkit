"""FastAPI Uplift Scoring, Campaign Readout & CUPED Variance Reduction Service."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator, model_validator

from abkit import config, cuped, uplift
from abkit.data import load_hillstrom, make_synthetic_hillstrom

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "hillstrom.csv"
LIVE_READOUT_PATH = BASE_DIR / "results" / "readout.json"
SNAPSHOT_READOUT_PATH = BASE_DIR / "assets" / "readout_snapshot.json"
MONITORING_SNAPSHOT_PATH = BASE_DIR / "results" / "monitoring_snapshot.json"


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

    def score(self, payload: PolicyRecommendRequest) -> PolicyRecommendResponse:
        row = pd.DataFrame(
            [
                {
                    "recency": payload.recency,
                    "history": payload.history,
                    "mens": payload.mens,
                    "womens": payload.womens,
                    "newbie": payload.newbie,
                    "channel": payload.channel,
                    "zip_code": payload.zip_code,
                }
            ]
        )
        x = uplift.design_matrix(row, config.COVARIATES_NUM, config.COVARIATES_CAT, columns=self.feature_columns)
        learner_models = self.models[payload.learner]
        uplift_womens = float(learner_models["womens"].predict_uplift(x)[0])
        uplift_mens = float(learner_models["mens"].predict_uplift(x)[0])

        net_womens = payload.margin_rate * uplift_womens - payload.cost_per_email
        net_mens = payload.margin_rate * uplift_mens - payload.cost_per_email

        if max(net_womens, net_mens) <= 0.0:
            recommended_arm = config.ARMS["control"]
            expected_val = 0.0
        elif net_womens >= net_mens:
            recommended_arm = config.ARMS["womens"]
            expected_val = float(net_womens)
        else:
            recommended_arm = config.ARMS["mens"]
            expected_val = float(net_mens)

        return PolicyRecommendResponse(
            learner=payload.learner,
            uplift_womens_email=round(uplift_womens, 6),
            uplift_mens_email=round(uplift_mens, 6),
            recommended_arm=recommended_arm,
            expected_incremental_value=round(expected_val, 6),
        )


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
    version="3.0.0",
    description="Production experimentation readout, multi-arm uplift scoring, and CUPED variance reduction service.",
    lifespan=lifespan,
)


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
    }


@app.post("/policy/recommend", response_model=PolicyRecommendResponse)
def recommend_policy(payload: PolicyRecommendRequest) -> PolicyRecommendResponse:
    registry = get_model_registry()
    return registry.score(payload)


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
