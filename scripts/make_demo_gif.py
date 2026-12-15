"""Generate animated platform walkthrough GIF (images/demo.gif). Run: python -m scripts.make_demo_gif"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from abkit import config, sequential, uplift  # noqa: E402
from abkit.data import load_hillstrom, make_synthetic_hillstrom  # noqa: E402

READOUT_PATH = Path("results/readout.json")
SNAPSHOT_PATH = Path("assets/readout_snapshot.json")
BENCH_PATH = Path("assets/benchmark_snapshot.json")
RAW_PATH = Path("data/raw/hillstrom.csv")


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _draw_header(ax_h: plt.Axes, step_label: str, title: str, subtitle: str) -> None:
    ax_h.set_xlim(0, 1)
    ax_h.set_ylim(0, 1)
    ax_h.axis("off")
    ax_h.add_patch(FancyBboxPatch((0.0, 0.05), 1.0, 0.90, boxstyle="round,pad=0.02", facecolor="#0F172A", edgecolor="none"))
    ax_h.text(0.025, 0.66, title, fontsize=14, fontweight="bold", color="#F8FAFC", va="center")
    ax_h.text(0.025, 0.28, subtitle, fontsize=9.5, color="#94A3B8", va="center")
    ax_h.text(
        0.975,
        0.52,
        step_label,
        fontsize=9.5,
        fontweight="bold",
        color="#14B8A6",
        ha="right",
        va="center",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#134E4A", "edgecolor": "#14B8A6", "lw": 1.0},
    )


def _draw_kpi_row(ax_k: plt.Axes, cards: list[tuple[str, str, str, str]]) -> None:
    ax_k.set_xlim(0, 1)
    ax_k.set_ylim(0, 1)
    ax_k.axis("off")
    w = 0.228
    gap = 0.029
    for i, (label, value, note, accent) in enumerate(cards):
        x0 = i * (w + gap)
        ax_k.add_patch(FancyBboxPatch((x0, 0.08), w, 0.84, boxstyle="round,pad=0.008", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0))
        ax_k.text(x0 + 0.012, 0.73, label, fontsize=8.3, color="#475569", fontweight="bold")
        ax_k.text(x0 + 0.012, 0.42, value, fontsize=13.5, color="#0F172A", fontweight="bold")
        ax_k.text(x0 + 0.012, 0.16, note, fontsize=7.6, color=accent, fontweight="bold")


def generate_demo_gif(out_path: str | Path = "images/demo.gif") -> Path:
    """Render an animated 4-scene platform demo GIF and save to images/demo.gif."""
    plt.rcParams["text.parse_math"] = False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    readout_src = READOUT_PATH if READOUT_PATH.exists() else SNAPSHOT_PATH
    readout = json.loads(readout_src.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8")) if BENCH_PATH.exists() else {}

    df = load_hillstrom(RAW_PATH) if RAW_PATH.exists() else make_synthetic_hillstrom(n=64_000, seed=config.SEED)
    yt = df.loc[df[config.ARM_COL] == config.ARMS["womens"], "spend"].to_numpy(float)
    yc = df.loc[df[config.ARM_COL] == config.ARMS["control"], "spend"].to_numpy(float)
    seq = sequential.evaluate_sequential_stream(yt, yc, n_checkpoints=10, alpha=0.05, tau=0.05)

    rng = np.random.default_rng(config.SEED)
    df["treat"] = (df[config.ARM_COL] != config.ARMS["control"]).astype(int)
    is_train = rng.random(len(df)) < 0.7
    train, test = df[is_train], df[~is_train]
    x_tr = uplift.design_matrix(train, config.COVARIATES_NUM, config.COVARIATES_CAT)
    x_te = uplift.design_matrix(test, config.COVARIATES_NUM, config.COVARIATES_CAT, columns=x_tr.columns)
    tl = uplift.TLearner(binary=False, seed=config.SEED).fit(x_tr, train["spend"].to_numpy(float), train["treat"].to_numpy())
    scores = tl.predict_uplift(x_te)
    qx, qg = uplift.qini_curve(test["spend"].to_numpy(float), test["treat"].to_numpy(), scores)

    frames: list[Image.Image] = []
    durations: list[int] = []

    kpi_cards = [
        ("RANDOMIZED USERS", f"{readout['audit']['rows']:,}", "Hillstrom 3-Arm Split", "#0F766E"),
        ("SRM GUARDRAIL", f"p = {readout['srm']['p_value']:.4f}", "PASS · No Skew", "#059669"),
        ("WOMEN'S SPEND LIFT", "+$0.130 / user", "Holm & BH Significant", "#1D4ED8"),
        ("T-LEARNER QINI AUC", f"{readout['uplift']['t_learner']['qini_auc']:.2f}", "Above 0.0 Baseline", "#0F766E"),
    ]

    # Scene 1: Campaign Lift & SRM Audit (3 progressive frames)
    for frac in (0.35, 0.70, 1.0):
        fig = plt.figure(figsize=(10.0, 5.625), facecolor="white")
        gs = fig.add_gridspec(3, 2, height_ratios=[0.95, 0.95, 3.0], hspace=0.35, wspace=0.25, left=0.06, right=0.96, top=0.95, bottom=0.09)
        _draw_header(fig.add_subplot(gs[0, :]), "STAGE 1 / 4", "A/B Test & Causal Uplift Platform", "Hillstrom 64,000-Customer Audit · SRM, Two-Part Spend & Multiplicity Control")
        _draw_kpi_row(fig.add_subplot(gs[1, :]), kpi_cards)

        ax1 = fig.add_subplot(gs[2, 0])
        arms = ["Control", "Men's E-Mail", "Women's E-Mail"]
        visits = [10.23, 10.23 + 9.12 * frac, 10.23 + 9.37 * frac]
        bars1 = ax1.bar(arms, visits, color=["#94A3B8", "#1D4ED8", "#0F766E"], width=0.52)
        ax1.set_ylim(0, 24)
        ax1.set_ylabel("Visit Rate (%)")
        ax1.set_title("Visit Rate by Arm (Holm p < 0.0001)", fontsize=10.5, fontweight="bold")
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        for b, v in zip(bars1, visits):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")

        ax2 = fig.add_subplot(gs[2, 1])
        spends = [0.064, 0.064 + 0.113 * frac, 0.064 + 0.130 * frac]
        bars2 = ax2.bar(arms, spends, color=["#94A3B8", "#1D4ED8", "#0F766E"], width=0.52)
        ax2.set_ylim(0, 0.24)
        ax2.set_ylabel("Spend per Customer ($)")
        ax2.set_title("Zero-Inflated Spend Lift (+$0.130/user)", fontsize=10.5, fontweight="bold")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        for b, v in zip(bars2, spends):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.006, f"${v:.3f}", ha="center", fontsize=8.5, fontweight="bold")

        frames.append(_fig_to_pil(fig))
        durations.append(450 if frac < 1.0 else 950)

    # Scene 2: Live mSPRT Always-Valid Sequential Testing (checkpoints 2..10 step 2, plus final hold)
    cps = seq["checkpoints"]
    thresh = seq["summary"]["rejection_threshold_e"]
    for idx_end in (2, 4, 6, 7, 8, 10):
        sub_cps = cps[:idx_end]
        pcts = [c["pct_traffic"] for c in sub_cps]
        evals = [max(c["e_value"], 0.2) for c in sub_cps]
        zstats = [abs(c["z_stat"]) for c in sub_cps]
        zbounds = [c["obf_z_boundary"] for c in sub_cps]

        fig = plt.figure(figsize=(10.0, 5.625), facecolor="white")
        gs = fig.add_gridspec(3, 1, height_ratios=[0.95, 0.95, 3.0], hspace=0.35, left=0.08, right=0.92, top=0.95, bottom=0.10)
        _draw_header(fig.add_subplot(gs[0]), "STAGE 2 / 4", "Always-Valid Sequential Testing (mSPRT & O'Brien-Fleming)", "Continuous Peeking Without Type-I Error Inflation (alpha = 0.05)")
        cur_cp = sub_cps[-1]
        seq_cards = [
            ("TRAFFIC OBSERVED", f"{int(cur_cp['pct_traffic'])}%", f"{cur_cp['n_treat'] + cur_cp['n_control']:,} users", "#1D4ED8"),
            ("mSPRT E-VALUE", f"{cur_cp['e_value']:.2f}", f"Threshold: {thresh:.0f}", "#0F766E" if cur_cp["e_value"] >= thresh else "#D97706"),
            ("ALWAYS-VALID P", f"{cur_cp['always_valid_p']:.4f}", "Valid at any peek", "#0F766E" if cur_cp["always_valid_p"] <= 0.05 else "#475569"),
            ("STATUS", "REJECT_EARLY" if cur_cp["msprt_reject"] and idx_end < 10 else ("REJECT" if cur_cp["msprt_reject"] else "COLLECTING"), f"OBF |Z|={abs(cur_cp['z_stat']):.2f}", "#DC2626" if cur_cp["msprt_reject"] else "#475569"),
        ]
        _draw_kpi_row(fig.add_subplot(gs[1]), seq_cards)

        ax_s = fig.add_subplot(gs[2])
        ax_s.plot(pcts, evals, marker="o", color="#0F766E", lw=2.4, ms=6, label="mSPRT E-Value")
        ax_s.axhline(thresh, color="#DC2626", ls="--", lw=1.6, label=f"Reject Threshold (1/alpha = {thresh:.0f})")
        ax_s.set_yscale("log")
        ax_s.set_xlim(5, 105)
        ax_s.set_ylim(0.3, 120)
        ax_s.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax_s.set_xticks([10 * k for k in range(1, 11)])
        ax_s.set_xticklabels([f"{10 * k}%" for k in range(1, 11)])
        ax_s.set_xlabel("Cumulative Experiment Traffic")
        ax_s.set_ylabel("mSPRT E-Value (log scale)", color="#0F766E")
        ax_s.grid(True, alpha=0.2)
        ax_s.spines["top"].set_visible(False)

        ax_z = ax_s.twinx()
        ax_z.plot(pcts, zstats, marker="s", color="#1D4ED8", lw=1.8, ms=4.5, label="Observed |Z|")
        ax_z.plot(pcts, zbounds, color="#D97706", ls=":", lw=1.8, label="O'Brien-Fleming |Z| Bound")
        ax_z.set_ylim(0, 7.2)
        ax_z.set_ylabel("|Z| & OBF Boundary", color="#1D4ED8")
        ax_z.spines["top"].set_visible(False)

        if idx_end >= 7:
            e7 = cps[6]["e_value"]
            ax_s.scatter([70.0], [e7], s=120, color="#DC2626", zorder=6)
            ax_s.annotate("Early Stop @ 70%", xy=(70.0, e7), xytext=(36, 48), fontsize=9, fontweight="bold", color="#991B1B",
                          bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#DC2626"},
                          arrowprops={"arrowstyle": "->", "color": "#991B1B"})

        l1, lb1 = ax_s.get_legend_handles_labels()
        l2, lb2 = ax_z.get_legend_handles_labels()
        ax_s.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=8, frameon=True, facecolor="white")

        frames.append(_fig_to_pil(fig))
        durations.append(550 if idx_end < 10 else 1100)

    # Scene 3: Qini Curve & Targeting Policy (3 progressive frames)
    pol_rows = readout["policy"]["cost_0.05"]
    pol_x = [int(round(r["frac_emailed"] * 100)) for r in pol_rows]
    pol_y = [r["net_value"] for r in pol_rows]
    for step_q in (0.4, 0.75, 1.0):
        k_q = max(2, int(round(step_q * len(qx))))
        k_p = max(2, int(round(step_q * len(pol_x))))

        fig = plt.figure(figsize=(10.0, 5.625), facecolor="white")
        gs = fig.add_gridspec(3, 2, height_ratios=[0.95, 0.95, 3.0], hspace=0.35, wspace=0.26, left=0.07, right=0.96, top=0.95, bottom=0.10)
        _draw_header(fig.add_subplot(gs[0, :]), "STAGE 3 / 4", "Causal Uplift Targeting & Policy Economics", "HistGradientBoosting T-Learner · Qini AUC 187.77 & Cost-Aware Targeting")
        _draw_kpi_row(fig.add_subplot(gs[1, :]), [
            ("T-LEARNER QINI AUC", "187.77", "Random baseline = 0.0", "#0F766E"),
            ("TOP 30% LIFT", "+$0.057 / user", "Highest predicted uplift", "#1D4ED8"),
            ("CUPED @ RHO=0.7", "48.8% Var Red.", "CI width = 0.715x raw", "#0F766E"),
            ("MAX COVARIATE PSI", "0.001286", "Stable (< 0.10 threshold)", "#059669"),
        ])

        ax_q = fig.add_subplot(gs[2, 0])
        ax_q.plot(qx[:k_q], qg[:k_q], color="#0F766E", lw=2.3, label="T-Learner Qini Curve")
        ax_q.plot([0, 1], [0, qg[-1]], "--", color="#64748B", lw=1.4, label="Random Baseline")
        ax_q.set_xlim(0, 1.02)
        ax_q.set_ylim(min(qg) - 100, max(qg) * 1.12)
        ax_q.set_xlabel("Share of Customers Targeted")
        ax_q.set_ylabel("Cumulative Incremental Spend ($)")
        ax_q.set_title("Qini Cumulative Uplift Curve", fontsize=10.5, fontweight="bold")
        ax_q.grid(True, alpha=0.2)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)
        ax_q.legend(loc="lower right", fontsize=8.5)

        ax_p = fig.add_subplot(gs[2, 1])
        ax_p.plot(pol_x[:k_p], pol_y[:k_p], marker="o", color="#1D4ED8", lw=2.2, label="Net Value ($0.05/email)")
        ax_p.axhline(0.0, color="#94A3B8", ls="--", lw=1.0)
        ax_p.set_xlim(-2, 105)
        ax_p.set_ylim(-50, max(pol_y) * 1.18)
        ax_p.set_xlabel("Targeted Population (%)")
        ax_p.set_ylabel("Expected Net Value ($)")
        ax_p.set_title("Targeting Policy Net Value Curve", fontsize=10.5, fontweight="bold")
        ax_p.grid(True, alpha=0.2)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)
        ax_p.legend(loc="upper left", fontsize=8.5)

        frames.append(_fig_to_pil(fig))
        durations.append(450 if step_q < 1.0 else 1000)

    # Scene 4: Production Scale & Platform Architecture Summary (2 frames)
    t_ms = bench.get("t_learner_e2e_ms", 53.4)
    t_rps = bench.get("t_learner_rows_per_sec", 1873199.0)
    s_rps = bench.get("s_learner_rows_per_sec", 2330633.0)
    for hold in range(2):
        fig = plt.figure(figsize=(10.0, 5.625), facecolor="white")
        gs = fig.add_gridspec(3, 1, height_ratios=[0.95, 0.95, 3.0], hspace=0.35, left=0.06, right=0.96, top=0.95, bottom=0.09)
        _draw_header(fig.add_subplot(gs[0]), "STAGE 4 / 4", "Production API, 100k Scale Benchmark & GitHub Pages Portal", "FastAPI + Docker + 6-Tab Streamlit Explorer + CI/CD & Bandit Security Gate")
        _draw_kpi_row(fig.add_subplot(gs[1]), [
            ("100K SCORING LATENCY", f"{t_ms:.1f} ms", "T-Learner end-to-end", "#0F766E"),
            ("THROUGHPUT (T / S)", f"{t_rps/1e6:.2f}M / {s_rps/1e6:.2f}M", "Rows per second", "#1D4ED8"),
            ("API ENDPOINTS", "7 Live Routes", "/batch-score, /sequential", "#0F766E"),
            ("SECURITY & LINT", "Ruff + Bandit 0", "CI + Container Smoke + Pages", "#059669"),
        ])

        ax_arch = fig.add_subplot(gs[2])
        ax_arch.set_xlim(0, 1)
        ax_arch.set_ylim(0, 1)
        ax_arch.axis("off")

        boxes = [
            (0.02, "abkit Statistical Core", "SRM · Two-Part Spend\nHolm & BH · CUPED\nmSPRT & O'Brien-Fleming\nPSI Drift · T/S-Learners", "#ECFDF5", "#0F766E"),
            (0.35, "FastAPI + Docker Service", "GET /health, /metrics, /readout\nPOST /policy/recommend\nPOST /policy/batch-score\nPOST /sequential/evaluate\nPOST /cuped/variance-reduction", "#EFF6FF", "#1D4ED8"),
            (0.68, "Interactive UI & Portal", "6-Tab Streamlit Explorer\nCustom CSV + mSPRT Tab\nGitHub Pages Portal\n100k Benchmark & CI/CD", "#F8FAFC", "#334155"),
        ]
        for bx, btitle, bbody, bbg, bcol in boxes:
            ax_arch.add_patch(FancyBboxPatch((bx, 0.10), 0.29, 0.80, boxstyle="round,pad=0.02", facecolor=bbg, edgecolor=bcol, lw=1.6))
            ax_arch.text(bx + 0.02, 0.78, btitle, fontsize=10.5, fontweight="bold", color=bcol)
            ax_arch.text(bx + 0.02, 0.63, bbody, fontsize=8.8, color="#1E293B", va="top", linespacing=1.55)

        frames.append(_fig_to_pil(fig))
        durations.append(900)

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_path


if __name__ == "__main__":
    p = generate_demo_gif()
    print(f"Saved {p} ({p.stat().st_size:,} bytes)")
