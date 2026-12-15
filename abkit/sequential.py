"""Always-Valid Sequential Testing: Mixture SPRT (mSPRT) and O'Brien-Fleming Alpha Spending."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy import special

from abkit import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_LOG_E_CAP = 500.0


def msprt_evalue(diff: float, se_sq: float, n_eff: float, tau: float = 0.05) -> float:
    """Compute the scale-invariant Mixture SPRT e-value (Bayes factor) for a two-sample mean difference.

    Uses a Normal mixing prior on the standardized effect size: delta / sigma ~ N(0, tau^2).
    Under H0, E[Lambda_n] <= 1 and P(exists n: Lambda_n >= 1/alpha) <= alpha by Ville's inequality.
    """
    if tau <= 0:
        raise ValueError("Mixing parameter tau must be strictly positive.")
    if n_eff <= 0 or se_sq <= 0:
        return 1.0
    z_sq = (diff * diff) / se_sq
    v_mix = n_eff * (tau * tau)
    log_e = 0.5 * np.log(1.0 / (1.0 + v_mix)) + 0.5 * (v_mix / (1.0 + v_mix)) * z_sq
    log_e = float(np.clip(log_e, -_LOG_E_CAP, _LOG_E_CAP))
    return float(np.exp(log_e))


def msprt_confidence_radius(se: float, n_eff: float, tau: float = 0.05, alpha: float = 0.05) -> float:
    """Return the exact inverted always-valid (1 - alpha) confidence sequence half-width."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    if tau <= 0:
        raise ValueError("tau must be strictly positive.")
    if n_eff <= 0 or se <= 0:
        return float("inf")
    v_mix = n_eff * (tau * tau)
    factor = ((1.0 + v_mix) / v_mix) * (2.0 * np.log(1.0 / alpha) + np.log(1.0 + v_mix))
    return float(se * np.sqrt(max(factor, 0.0)))


def obrien_fleming_alpha_spent(info_frac: float, alpha: float = 0.05) -> float:
    """Lan-DeMets O'Brien-Fleming cumulative alpha-spending function at information fraction t in (0, 1]."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    if info_frac <= 0.0:
        return 0.0
    t = min(float(info_frac), 1.0)
    z_crit = float(special.ndtri(1.0 - alpha / 2.0))
    return float(2.0 * (1.0 - special.ndtr(z_crit / np.sqrt(t))))


def obrien_fleming_boundaries(info_fracs: Sequence[float], alpha: float = 0.05) -> list[dict]:
    """Compute exact two-sided Lan-DeMets O'Brien-Fleming Z-boundaries across sequential looks.

    Uses recursive 1D numerical integration over Brownian motion increments B(t_k) = sqrt(t_k) * Z_k
    so that cumulative Type-I error P_H0(exists j <= k: |Z_j| >= c_j) matches alpha*(t_k).
    """
    fracs = [float(t) for t in info_fracs]
    if not fracs:
        raise ValueError("info_fracs must be non-empty.")
    if any(t <= 0.0 or t > 1.0 + 1e-9 for t in fracs):
        raise ValueError("All information fractions must lie in (0, 1].")
    if any(fracs[i] <= fracs[i - 1] for i in range(1, len(fracs))):
        raise ValueError("info_fracs must be strictly increasing.")

    fracs[-1] = min(fracs[-1], 1.0)
    results: list[dict] = []
    prev_alpha = 0.0
    prev_t = 0.0
    grid: np.ndarray | None = None
    dens: np.ndarray | None = None
    n_grid = 201
    trap_fn = getattr(np, "trapezoid", None) or np.trapz
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)

    for k, t in enumerate(fracs, start=1):
        cum_alpha = obrien_fleming_alpha_spent(t, alpha=alpha)
        inc_alpha = max(0.0, cum_alpha - prev_alpha)

        if k == 1:
            z_bound = float(special.ndtri(1.0 - cum_alpha / 2.0)) if cum_alpha > 0 else 8.0
            b_lim = z_bound * np.sqrt(t)
            grid = np.linspace(-b_lim, b_lim, n_grid)
            sd_1 = np.sqrt(t)
            dens = (inv_sqrt_2pi / sd_1) * np.exp(-0.5 * (grid / sd_1) ** 2)
        else:
            dt = t - prev_t
            sd_inc = np.sqrt(dt)
            sqrt_t = np.sqrt(t)
            target_cont = max(1.0 - cum_alpha, 1e-12)

            assert grid is not None and dens is not None
            lo, hi = 0.5, 12.0
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                b_cap = mid * sqrt_t
                p_stay = special.ndtr((b_cap - grid) / sd_inc) - special.ndtr((-b_cap - grid) / sd_inc)
                if float(trap_fn(dens * p_stay, grid)) > target_cont:
                    hi = mid
                else:
                    lo = mid
            z_bound = 0.5 * (lo + hi)

            b_lim = z_bound * sqrt_t
            new_grid = np.linspace(-b_lim, b_lim, n_grid)
            diff_mat = (new_grid[:, None] - grid[None, :]) / sd_inc
            kernel = (inv_sqrt_2pi / sd_inc) * np.exp(-0.5 * diff_mat * diff_mat)
            new_dens = trap_fn(kernel * dens[None, :], grid, axis=1)
            grid = new_grid
            dens = new_dens

        prev_alpha = cum_alpha
        prev_t = t
        results.append(
            {
                "checkpoint": k,
                "info_frac": round(t, 6),
                "z_boundary": round(float(z_bound), 4),
                "cum_alpha_spent": round(float(cum_alpha), 6),
                "incremental_alpha": round(float(inc_alpha), 6),
            }
        )

    return results


def evaluate_sequential_stream(
    y_treat,
    y_control,
    n_checkpoints: int = 10,
    alpha: float | None = None,
    tau: float = 0.05,
) -> dict:
    """Evaluate a multi-checkpoint A/B stream using Always-Valid mSPRT and O'Brien-Fleming boundaries.

    Args:
        y_treat: Sequential observations from the treatment arm in arrival order.
        y_control: Sequential observations from the control arm in arrival order.
        n_checkpoints: Number of sequential peeking checkpoints (default 10).
        alpha: Family-wise / always-valid significance level (default config.ALPHA = 0.05).
        tau: Standardized mixing prior SD for mSPRT (default 0.05).
    """
    alpha = config.ALPHA if alpha is None else float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    if n_checkpoints < 1:
        raise ValueError("n_checkpoints must be >= 1.")

    yt = np.asarray(y_treat, dtype=float)
    yc = np.asarray(y_control, dtype=float)
    yt = yt[np.isfinite(yt)]
    yc = yc[np.isfinite(yc)]
    if len(yt) < 4 or len(yc) < 4:
        raise ValueError("Both treatment and control arrays must have at least 4 finite observations.")

    n_t_total = len(yt)
    n_c_total = len(yc)
    info_fracs = [k / n_checkpoints for k in range(1, n_checkpoints + 1)]
    obf_bounds = obrien_fleming_boundaries(info_fracs, alpha=alpha)

    checkpoints = []
    running_max_e = 1.0
    threshold_e = 1.0 / alpha
    msprt_first_stop = None
    obf_first_stop = None

    for k, frac in enumerate(info_fracs, start=1):
        nt = max(2, int(round(frac * n_t_total)))
        nc = max(2, int(round(frac * n_c_total)))
        sub_t = yt[:nt]
        sub_c = yc[:nc]

        mean_t = float(sub_t.mean())
        mean_c = float(sub_c.mean())
        diff = mean_t - mean_c
        var_t = float(sub_t.var(ddof=1))
        var_c = float(sub_c.var(ddof=1))
        se_sq = var_t / nt + var_c / nc
        se = float(np.sqrt(se_sq)) if se_sq > 0 else 0.0

        z_stat = float(diff / se) if se > 0 else 0.0
        naive_p = float(2.0 * special.ndtr(-abs(z_stat))) if se > 0 else 1.0
        n_eff = float((nt * nc) / (nt + nc))

        e_val = msprt_evalue(diff=diff, se_sq=se_sq, n_eff=n_eff, tau=tau)
        running_max_e = max(running_max_e, e_val)
        av_p = float(min(1.0, 1.0 / running_max_e))
        hw = msprt_confidence_radius(se=se, n_eff=n_eff, tau=tau, alpha=alpha)

        msprt_rej = bool(running_max_e >= threshold_e)
        if msprt_rej and msprt_first_stop is None:
            msprt_first_stop = k

        obf_row = obf_bounds[k - 1]
        obf_rej = bool(abs(z_stat) >= obf_row["z_boundary"])
        if obf_rej and obf_first_stop is None:
            obf_first_stop = k

        checkpoints.append(
            {
                "checkpoint": k,
                "pct_traffic": round(100.0 * frac, 1),
                "info_frac": round(frac, 4),
                "n_treat": int(nt),
                "n_control": int(nc),
                "mean_treat": round(mean_t, 6),
                "mean_control": round(mean_c, 6),
                "diff": round(diff, 6),
                "se": round(se, 6),
                "z_stat": round(z_stat, 4),
                "naive_p_value": naive_p,
                "e_value": float(e_val),
                "running_max_e_value": float(running_max_e),
                "always_valid_p": float(av_p),
                "ci_low_av": round(diff - hw, 6) if np.isfinite(hw) else None,
                "ci_high_av": round(diff + hw, 6) if np.isfinite(hw) else None,
                "msprt_reject": msprt_rej,
                "obf_z_boundary": obf_row["z_boundary"],
                "obf_cum_alpha": obf_row["cum_alpha_spent"],
                "obf_incremental_alpha": obf_row["incremental_alpha"],
                "obf_reject": obf_rej,
            }
        )

    final_cp = checkpoints[-1]
    msprt_rejected = msprt_first_stop is not None
    obf_rejected = obf_first_stop is not None

    if (msprt_first_stop is not None and msprt_first_stop < n_checkpoints) or (
        obf_first_stop is not None and obf_first_stop < n_checkpoints
    ):
        decision = "REJECT_EARLY"
    elif msprt_rejected or obf_rejected:
        decision = "REJECT_FINAL"
    else:
        decision = "CONTINUE"

    return {
        "summary": {
            "alpha": float(alpha),
            "tau": float(tau),
            "n_checkpoints": int(n_checkpoints),
            "rejection_threshold_e": round(float(threshold_e), 4),
            "msprt_rejected": msprt_rejected,
            "msprt_first_stop_checkpoint": msprt_first_stop,
            "msprt_first_stop_pct": checkpoints[msprt_first_stop - 1]["pct_traffic"] if msprt_first_stop else None,
            "final_e_value": float(final_cp["e_value"]),
            "max_e_value": float(running_max_e),
            "final_always_valid_p": float(final_cp["always_valid_p"]),
            "obf_rejected": obf_rejected,
            "obf_first_stop_checkpoint": obf_first_stop,
            "obf_first_stop_pct": checkpoints[obf_first_stop - 1]["pct_traffic"] if obf_first_stop else None,
            "final_z_stat": float(final_cp["z_stat"]),
            "decision": decision,
        },
        "checkpoints": checkpoints,
    }


def decile_calibration_table(
    y,
    treat,
    score,
    n_bins: int = 10,
    n_boot: int = 500,
    seed: int | None = None,
) -> pd.DataFrame:
    """Compute predicted mean uplift vs. observed treatment-control lift and bootstrap 95% CI per decile."""
    score_arr = np.asarray(score, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treat, dtype=int)
    order = np.argsort(-score_arr, kind="stable")
    y_s, t_s, sc_s = y_arr[order], t_arr[order], score_arr[order]
    rng = np.random.default_rng(config.SEED if seed is None else seed)

    rows = []
    for i, idx in enumerate(np.array_split(np.arange(len(y_s)), n_bins), start=1):
        yt = y_s[idx][t_s[idx] == 1]
        yc = y_s[idx][t_s[idx] == 0]
        obs_lift = float(yt.mean() - yc.mean()) if len(yt) > 0 and len(yc) > 0 else 0.0
        se = float(np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))) if len(yt) > 1 and len(yc) > 1 else 0.0
        if len(yt) > 1 and len(yc) > 1 and n_boot > 0:
            idx_t = rng.integers(0, len(yt), size=(n_boot, len(yt)))
            idx_c = rng.integers(0, len(yc), size=(n_boot, len(yc)))
            boot_diffs = yt[idx_t].mean(axis=1) - yc[idx_c].mean(axis=1)
            ci_low, ci_high = (float(v) for v in np.quantile(boot_diffs, [0.025, 0.975]))
        else:
            ci_low = obs_lift - 1.96 * se
            ci_high = obs_lift + 1.96 * se
        rows.append(
            {
                "decile": i,
                "n": int(len(idx)),
                "pred_uplift": float(sc_s[idx].mean()),
                "observed_lift": obs_lift,
                "se": se,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return pd.DataFrame(rows)


def plot_msprt_and_calibration(
    calibration_df: pd.DataFrame,
    sequential_result: dict,
    out_path: str | Path = "images/msprt_and_calibration.png",
    outcome_label: str = "Spend ($)",
) -> Path:
    """Render two-panel chart: Bootstrap Uplift Decile Calibration + mSPRT E-Value & O'Brien-Fleming Trajectory."""
    plt.rcParams["text.parse_math"] = False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_cal, ax_seq) = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Bootstrap Decile Calibration (Predicted vs Observed Lift with 95% Bootstrap CI)
    deciles = calibration_df["decile"].to_numpy()
    obs = calibration_df["observed_lift"].to_numpy()
    pred = calibration_df["pred_uplift"].to_numpy()
    err_low = np.maximum(0.0, obs - calibration_df["ci_low"].to_numpy())
    err_high = np.maximum(0.0, calibration_df["ci_high"].to_numpy() - obs)

    ax_cal.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.1, label="Zero-Lift Baseline")
    ax_cal.bar(
        deciles - 0.17,
        obs,
        width=0.34,
        yerr=[err_low, err_high],
        capsize=3.5,
        color="#0F766E",
        alpha=0.88,
        error_kw={"ecolor": "#115E59", "elinewidth": 1.2},
        label="Observed Lift (95% Bootstrap CI)",
    )
    ax_cal.bar(
        deciles + 0.17,
        pred,
        width=0.34,
        color="#1D4ED8",
        alpha=0.80,
        label="T-Learner Predicted Uplift",
    )
    ax_cal.set_xticks(deciles)
    ax_cal.set_xticklabels([f"D{int(d)}" for d in deciles], fontsize=9)
    ax_cal.set_xlabel("Predicted Uplift Decile (D1 = Highest 10%)", fontsize=10)
    ax_cal.set_ylabel(f"Incremental {outcome_label}", fontsize=10)
    ax_cal.set_title("Bootstrap Uplift Decile Calibration (Holdout)", fontsize=11.5, fontweight="bold", pad=12)
    ax_cal.margins(y=0.15)
    ax_cal.grid(axis="y", linestyle="-", alpha=0.2)
    ax_cal.spines["top"].set_visible(False)
    ax_cal.spines["right"].set_visible(False)
    ax_cal.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    # Panel 2: mSPRT E-Value Trajectory & O'Brien-Fleming Alpha Spending
    cps = sequential_result["checkpoints"]
    summary = sequential_result["summary"]
    pcts = [c["pct_traffic"] for c in cps]
    e_vals = [max(c["e_value"], 1e-3) for c in cps]
    z_stats = [abs(c["z_stat"]) for c in cps]
    z_bounds = [c["obf_z_boundary"] for c in cps]
    thresh = summary["rejection_threshold_e"]

    ax_seq.plot(
        pcts,
        e_vals,
        marker="o",
        color="#0F766E",
        linewidth=2.2,
        markersize=5.5,
        label="mSPRT E-Value (Lambda_n)",
    )
    ax_seq.axhline(
        thresh,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"mSPRT Reject Threshold (1/alpha = {thresh:.0f})",
    )
    ax_seq.set_yscale("log")
    ax_seq.set_ylim(max(0.2, min(e_vals) * 0.6), max(max(e_vals) * 3.5, thresh * 4.0))
    ax_seq.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_seq.set_xlim(5, 105)
    ax_seq.set_xticks(pcts)
    ax_seq.set_xticklabels([f"{int(p)}%" for p in pcts], fontsize=8.5)
    ax_seq.set_xlabel("Cumulative Experiment Traffic", fontsize=10)
    ax_seq.set_ylabel("mSPRT E-Value (log scale)", fontsize=10, color="#0F766E")
    ax_seq.tick_params(axis="y", labelcolor="#0F766E")
    ax_seq.grid(True, which="major", linestyle="-", alpha=0.2)
    ax_seq.spines["top"].set_visible(False)

    ax_z = ax_seq.twinx()
    ax_z.plot(
        pcts,
        z_stats,
        marker="s",
        color="#1D4ED8",
        linewidth=1.8,
        markersize=4.5,
        linestyle="-",
        label="Observed |Z|",
    )
    ax_z.plot(
        pcts,
        z_bounds,
        color="#D97706",
        linewidth=1.6,
        linestyle=":",
        label="O'Brien-Fleming |Z| Boundary",
    )
    ax_z.set_ylim(0.0, max(max(z_bounds), max(z_stats)) * 1.28)
    ax_z.set_ylabel("|Z| Statistic & O'Brien-Fleming Boundary", fontsize=10, color="#1D4ED8")
    ax_z.tick_params(axis="y", labelcolor="#1D4ED8")
    ax_z.spines["top"].set_visible(False)

    if summary["msprt_first_stop_pct"] is not None:
        stop_pct = summary["msprt_first_stop_pct"]
        stop_e = cps[summary["msprt_first_stop_checkpoint"] - 1]["e_value"]
        ax_seq.scatter([stop_pct], [stop_e], s=110, color="#DC2626", zorder=6)
        ax_seq.annotate(
            f"mSPRT Early Stop @ {int(stop_pct)}% (E={stop_e:.1f})",
            xy=(stop_pct, stop_e),
            xytext=(max(stop_pct - 42, 12), stop_e * 2.3),
            fontsize=8.5,
            fontweight="bold",
            color="#991B1B",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#DC2626", "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": "#991B1B", "lw": 1.1},
        )

    ax_seq.set_title("Always-Valid mSPRT & O'Brien-Fleming Trajectory", fontsize=11.5, fontweight="bold", pad=12)

    lines_1, labels_1 = ax_seq.get_legend_handles_labels()
    lines_2, labels_2 = ax_z.get_legend_handles_labels()
    ax_seq.legend(
        lines_1 + lines_2,
        labels_1 + labels_2,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=7.8,
    )

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
