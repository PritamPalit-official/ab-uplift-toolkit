"""Production monitoring: Covariate/Uplift PSI drift detection and continuous SRM guardrails."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from abkit import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PSI_STABLE_MAX = 0.10
PSI_MODERATE_MAX = 0.25
PSI_EPS = 1e-6


def psi_status(psi_value: float) -> str:
    """Classify PSI magnitude into Stable (<0.10), Moderate (0.10-0.25), or Drift (>0.25)."""
    if psi_value < PSI_STABLE_MAX:
        return "Stable"
    if psi_value <= PSI_MODERATE_MAX:
        return "Moderate"
    return "Drift"


def _compute_psi_from_counts(ref_counts: np.ndarray, cur_counts: np.ndarray, eps: float = PSI_EPS) -> float:
    ref = np.asarray(ref_counts, dtype=float)
    cur = np.asarray(cur_counts, dtype=float)
    if ref.sum() == 0 or cur.sum() == 0:
        raise ValueError("Reference and current samples must both be non-empty.")
    p = ref / ref.sum()
    q = cur / cur.sum()
    p_safe = np.maximum(p, eps)
    q_safe = np.maximum(q, eps)
    p_safe = p_safe / p_safe.sum()
    q_safe = q_safe / q_safe.sum()
    return float(np.sum((q_safe - p_safe) * np.log(q_safe / p_safe)))


def psi_numeric(reference, current, n_bins: int = 10) -> dict:
    """Compute Population Stability Index (PSI) for a numeric feature using reference quantile bins."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("Reference and current numeric arrays must contain non-NaN values.")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        val = edges[0]
        ref_counts = np.array([len(ref), 0], dtype=float)
        cur_same = float(np.sum(cur == val))
        cur_counts = np.array([cur_same, len(cur) - cur_same], dtype=float)
        psi_val = 0.0 if cur_same == len(cur) else _compute_psi_from_counts(ref_counts, cur_counts)
        n_used_bins = 1
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)
        psi_val = _compute_psi_from_counts(ref_counts, cur_counts)
        n_used_bins = len(edges) - 1

    return {
        "psi": round(psi_val, 6),
        "status": psi_status(psi_val),
        "n_bins": int(n_used_bins),
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
    }


def psi_categorical(reference, current) -> dict:
    """Compute Population Stability Index (PSI) for a categorical feature across all observed levels."""
    ref_s = pd.Series(reference).fillna("<MISSING>").astype(str)
    cur_s = pd.Series(current).fillna("<MISSING>").astype(str)
    if len(ref_s) == 0 or len(cur_s) == 0:
        raise ValueError("Reference and current categorical arrays must be non-empty.")

    categories = sorted(set(ref_s.unique()) | set(cur_s.unique()))
    ref_vc = ref_s.value_counts()
    cur_vc = cur_s.value_counts()
    ref_counts = np.array([ref_vc.get(cat, 0) for cat in categories], dtype=float)
    cur_counts = np.array([cur_vc.get(cat, 0) for cat in categories], dtype=float)
    psi_val = _compute_psi_from_counts(ref_counts, cur_counts)
    return {
        "psi": round(psi_val, 6),
        "status": psi_status(psi_val),
        "n_bins": len(categories),
        "n_reference": int(len(ref_s)),
        "n_current": int(len(cur_s)),
    }


def compute_psi_report(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    train_scores=None,
    holdout_scores=None,
    numeric_cols: tuple[str, ...] = ("recency", "history"),
    cat_cols: tuple[str, ...] = ("channel",),
) -> list[dict]:
    """Compute PSI across pre-treatment covariates and predicted uplift deciles (holdout vs training)."""
    rows: list[dict] = []
    for col in numeric_cols:
        res = psi_numeric(train_df[col].to_numpy(dtype=float), holdout_df[col].to_numpy(dtype=float), n_bins=10)
        rows.append({"feature": col, "kind": "covariate_numeric", **res})
    for col in cat_cols:
        res = psi_categorical(train_df[col], holdout_df[col])
        rows.append({"feature": col, "kind": "covariate_categorical", **res})
    if train_scores is not None and holdout_scores is not None:
        res = psi_numeric(np.asarray(train_scores, dtype=float), np.asarray(holdout_scores, dtype=float), n_bins=10)
        rows.append({"feature": "predicted_uplift", "kind": "uplift_deciles", **res})
    return rows


def continuous_srm_monitor(
    df: pd.DataFrame,
    arm_col: str = config.ARM_COL,
    expected_props: list[float] | tuple[float, ...] | None = None,
    n_windows: int = 10,
    alpha: float | None = None,
) -> dict:
    """Track cumulative chi-square SRM balance across sequential traffic checkpoints."""
    if len(df) == 0:
        raise ValueError("Input dataframe must be non-empty.")
    alpha = config.SRM_ALPHA if alpha is None else alpha
    arms = sorted(df[arm_col].dropna().unique().tolist())
    if expected_props is None:
        props = np.full(len(arms), 1.0 / len(arms))
    else:
        props = np.asarray(expected_props, dtype=float)
        props = props / props.sum()

    checkpoints = []
    n_total = len(df)
    for w in range(1, n_windows + 1):
        end_idx = max(len(arms), int(round(w * n_total / n_windows)))
        sub = df.iloc[:end_idx]
        counts = np.array([int((sub[arm_col] == arm).sum()) for arm in arms], dtype=float)
        expected = props * counts.sum()
        chi2_stat, p_val = stats.chisquare(counts, expected)
        flagged = bool(p_val < alpha)
        checkpoints.append(
            {
                "window": w,
                "pct_traffic": round(100.0 * w / n_windows, 1),
                "n_users": int(len(sub)),
                "chi2_stat": round(float(chi2_stat), 4),
                "p_value": float(p_val),
                "flagged": flagged,
                "arm_shares": {arm: round(float(c / len(sub)), 5) for arm, c in zip(arms, counts)},
            }
        )

    overall_flagged = any(c["flagged"] for c in checkpoints)
    final_cp = checkpoints[-1]
    return {
        "alpha": float(alpha),
        "n_windows": int(n_windows),
        "arms": arms,
        "overall_flagged": overall_flagged,
        "alert_status": "ALERT" if overall_flagged else "PASS",
        "min_p_value": float(min(c["p_value"] for c in checkpoints)),
        "final_p_value": float(final_cp["p_value"]),
        "final_chi2_stat": float(final_cp["chi2_stat"]),
        "checkpoints": checkpoints,
    }


def run_monitoring(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    train_scores=None,
    holdout_scores=None,
    n_windows: int = 10,
) -> dict:
    """Execute full PSI drift and continuous SRM guardrail monitoring."""
    psi_report = compute_psi_report(
        train_df=train_df,
        holdout_df=holdout_df,
        train_scores=train_scores,
        holdout_scores=holdout_scores,
    )
    srm_guardrail = continuous_srm_monitor(df=df, n_windows=n_windows)
    max_psi = max((row["psi"] for row in psi_report), default=0.0)
    drift_features = [row["feature"] for row in psi_report if row["status"] == "Drift"]
    moderate_features = [row["feature"] for row in psi_report if row["status"] == "Moderate"]
    return {
        "psi": psi_report,
        "srm_guardrail": srm_guardrail,
        "summary": {
            "max_psi": round(float(max_psi), 6),
            "overall_psi_status": psi_status(max_psi),
            "drift_features": drift_features,
            "moderate_features": moderate_features,
            "srm_status": srm_guardrail["alert_status"],
        },
    }


def plot_monitoring_dashboard(monitoring_result: dict, out_path: str | Path = "images/psi_and_srm_monitor.png") -> Path:
    """Render and save a two-panel PSI drift + continuous SRM guardrail chart."""
    plt.rcParams["text.parse_math"] = False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    psi_rows = monitoring_result["psi"]
    srm_data = monitoring_result["srm_guardrail"]
    checkpoints = srm_data["checkpoints"]

    fig, (ax_psi, ax_srm) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: PSI horizontal bars
    labels = [r["feature"].replace("_", " ").title() for r in psi_rows][::-1]
    values = [r["psi"] for r in psi_rows][::-1]
    statuses = [r["status"] for r in psi_rows][::-1]
    colors = [
        "#0F766E" if s == "Stable" else ("#D97706" if s == "Moderate" else "#DC2626")
        for s in statuses
    ]

    y_pos = np.arange(len(labels))
    x_max = max(0.30, max(values, default=0.0) * 1.35)
    ax_psi.axvspan(0.0, PSI_STABLE_MAX, color="#0F766E", alpha=0.04)
    ax_psi.barh(y_pos, values, color=colors, height=0.52, edgecolor="none")
    ax_psi.axvline(PSI_STABLE_MAX, color="#D97706", linestyle="--", linewidth=1.3, label="Moderate (0.10)")
    ax_psi.axvline(PSI_MODERATE_MAX, color="#DC2626", linestyle=":", linewidth=1.5, label="Drift (0.25)")

    ax_psi.set_xlim(0.0, x_max)
    ax_psi.set_yticks(y_pos)
    ax_psi.set_yticklabels(labels, fontsize=10)
    ax_psi.set_xlabel("Population Stability Index (PSI)", fontsize=10)
    ax_psi.set_title("Covariate & Uplift PSI (Holdout vs. Training)", fontsize=11.5, fontweight="bold", pad=12)
    ax_psi.grid(axis="x", linestyle="-", alpha=0.2)
    ax_psi.spines["top"].set_visible(False)
    ax_psi.spines["right"].set_visible(False)

    for yi, val, st_label in zip(y_pos, values, statuses):
        ax_psi.text(
            val + x_max * 0.02,
            yi,
            f"{val:.4f} ({st_label})",
            va="center",
            ha="left",
            fontsize=9,
            color="#1F2937",
        )
    ax_psi.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

    # Panel 2: Continuous SRM p-value trajectory
    pcts = [c["pct_traffic"] for c in checkpoints]
    pvals = [c["p_value"] for c in checkpoints]
    ax_srm.plot(pcts, pvals, marker="o", color="#1D4ED8", linewidth=2.0, markersize=5.5, label="Cumulative SRM p-value")
    ax_srm.axhline(
        srm_data["alpha"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Alert threshold (alpha = {srm_data['alpha']})",
    )
    ax_srm.set_xlim(5, 105)
    ax_srm.set_ylim(-0.04, 1.08)
    ax_srm.set_xticks(pcts)
    ax_srm.set_xticklabels([f"{int(p)}%" for p in pcts], fontsize=8.5)
    ax_srm.set_xlabel("Cumulative Experiment Traffic", fontsize=10)
    ax_srm.set_ylabel("Chi-Square Goodness-of-Fit p-value", fontsize=10)
    ax_srm.set_title("Continuous SRM Allocation Guardrail", fontsize=11.5, fontweight="bold", pad=12)
    ax_srm.grid(True, linestyle="-", alpha=0.2)
    ax_srm.spines["top"].set_visible(False)
    ax_srm.spines["right"].set_visible(False)

    badge_color = "#065F46" if srm_data["alert_status"] == "PASS" else "#991B1B"
    badge_bg = "#ECFDF5" if srm_data["alert_status"] == "PASS" else "#FEF2F2"
    ax_srm.text(
        0.04,
        0.92,
        (
            f"Status: {srm_data['alert_status']} | "
            f"Final p = {srm_data['final_p_value']:.4f} | "
            f"Min p = {srm_data['min_p_value']:.4f}"
        ),
        transform=ax_srm.transAxes,
        fontsize=9,
        fontweight="bold",
        color=badge_color,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": badge_bg, "edgecolor": badge_color, "linewidth": 0.9},
    )
    ax_srm.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
