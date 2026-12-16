# Python Project: A/B Test and Uplift Platform

[![Python CI & GitHub Pages](https://github.com/PritamPalit-official/ab-uplift-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/PritamPalit-official/ab-uplift-toolkit/actions/workflows/ci.yml)
[![Live Portal](https://img.shields.io/badge/GitHub%20Pages-Experimentation%20Portal-0F766E)](https://pritampalit-official.github.io/ab-uplift-toolkit/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Explorer-FF4B4B?logo=streamlit&logoColor=white)](https://ab-uplift-toolkit-mefrubkacbab6qmllzsltn.streamlit.app/)

**Live Streamlit Explorer:** [https://ab-uplift-toolkit-mefrubkacbab6qmllzsltn.streamlit.app/](https://ab-uplift-toolkit-mefrubkacbab6qmllzsltn.streamlit.app/) · **Live Tableau Public Dashboard:** [https://public.tableau.com/app/profile/pritam.palit/viz/ab_uplift_cockpit/ABTestmSPRTUpliftCockpit](https://public.tableau.com/app/profile/pritam.palit/viz/ab_uplift_cockpit/ABTestmSPRTUpliftCockpit) · **Live Experimentation Portal:** [https://pritampalit-official.github.io/ab-uplift-toolkit/](https://pritampalit-official.github.io/ab-uplift-toolkit/)

> A Level-10 production experimentation and causal inference platform implementing sample ratio mismatch (SRM) checks, two-part zero-inflated spend modeling, CUPED variance reduction, multiple testing corrections (Holm & Benjamini-Hochberg), power analysis, **Always-Valid Sequential Testing (mSPRT & O'Brien-Fleming)**, causal uplift modeling (T-Learner, S-Learner, Qini curves), **FastAPI + Docker uplift batch-scoring & telemetry API (`api.py`)**, **Covariate/Uplift PSI drift & continuous SRM guardrails (`abkit/monitoring.py`)**, an interactive **6-Tab Streamlit Explorer (`app.py`)**, and a live **GitHub Pages Experimentation Portal (`site/index.html`)** on Kevin Hillstrom's 64,000-customer marketing experiment.

![Platform End-to-End Walkthrough](images/demo.gif)

---

## 🚀 Level 10 Production Platform Capabilities

1. **Always-Valid Sequential Testing (`abkit/sequential.py`):**
   - **Mixture SPRT (mSPRT):** Scale-invariant nonnegative supermartingale e-value ($\Lambda_n$) and exact dual always-valid confidence sequences enabling continuous peeking without Type-I error inflation ($\alpha = 0.05$, rejection threshold $1/\alpha = 20$).
   - **Lan-DeMets O'Brien-Fleming Alpha Spending:** Exact group-sequential $|Z|$ boundaries via 1D recursive Gaussian density integration.
   - On Hillstrom **Women's E-Mail** spend, mSPRT triggers **`REJECT_EARLY`** at **70% traffic** (final $E = 48.61$, always-valid $p = 0.0206$; O'Brien-Fleming crossing at **60% traffic**).
   - Visualized in `images/msprt_and_calibration.png` (Bootstrap Uplift Decile Calibration + mSPRT/OBF Trajectory).
2. **FastAPI Uplift Scoring, Sequential & Telemetry Service (`api.py` + `Dockerfile`):**
   - `GET /health` — Readiness probe reporting loaded uplift learners (`t_learner`, `s_learner`) and audited Hillstrom row count (`64,000`).
   - `GET /metrics` — Thread-safe telemetry exposing request counts, error counts, average/max latency (ms), batch rows scored, and sequential evaluations.
   - `GET /readout` — Serves the audited Hillstrom 64k campaign, multiplicity, power, Qini, policy, monitoring, and sequential summary.
   - `POST /policy/recommend` — Real-time single-customer uplift recommendation.
   - `POST /policy/batch-score` — Vectorized multi-customer batch scoring with per-arm counts, expected incremental value, and latency telemetry.
   - `POST /sequential/evaluate` — Evaluates multi-checkpoint streams via mSPRT and O'Brien-Fleming boundaries.
   - `POST /cuped/variance-reduction` — Computes pooled CUPED $\theta$, variance reduction %, and adjusted Welch $p$-value.
   - Emits structured single-line JSON logs via HTTP middleware and runs inside a slim `python:3.11-slim` `Dockerfile`.
3. **6-Tab Interactive Streamlit Explorer (`app.py`):**
   - Includes **Tab 6: "Upload Custom Experiment CSV & Sequential mSPRT"** allowing any uploaded CSV (or built-in 4,000-row sample) with treatment/outcome/covariates to execute live **SRM**, **CUPED**, **Two-Part / Bootstrapped ATE**, and **mSPRT + O'Brien-Fleming early-stopping** readouts.
4. **100k-Row Uplift Scoring Scale Benchmark (`scripts/benchmark_scoring.py`):**
   - Benchmarks end-to-end feature engineering (`design_matrix`) + uplift inference on **100,000** Hillstrom-shaped customers:
     - **T-Learner end-to-end:** `53.38 ms` (**1,873,199.4 rows/sec**; pure scoring `31.61 ms`).
     - **S-Learner end-to-end:** `42.91 ms` (**2,330,632.9 rows/sec**; pure scoring `21.13 ms`).
5. **Covariate/Uplift PSI & Continuous SRM Guardrail Monitor (`abkit/monitoring.py`):**
   - **Population Stability Index (PSI):** Max covariate PSI across `recency` (`0.001286`), `history` (`0.000970`), `channel` (`0.000114`), and `predicted_uplift` (`0.000649`) is **`0.001286`** (`Stable`).
   - **Continuous SRM Chi-Square Guardrail:** Evaluates 10 cumulative traffic checkpoints (`PASS`, min $p = 0.0532$, final $p = 0.7572 > \alpha = 0.001$).
6. **Interactive GitHub Pages Experimentation Portal (`site/index.html`) & CI/CD (`.github/workflows/ci.yml`):**
   - Live static portal at **[https://pritampalit-official.github.io/ab-uplift-toolkit/](https://pritampalit-official.github.io/ab-uplift-toolkit/)** showcasing Hillstrom Qini, interactive CUPED simulator, targeting policy economics, SRM/mSPRT trajectory, 100k benchmark, and `docs/decision_memo.md`.
   - 3-stage CI pipeline: `lint-and-test` (`ruff`, `pytest -v --cov=abkit`, 100k scoring benchmark, `bandit` security scan), `container-smoke` (`docker build` + live `/health` & `/readout` checks), and `deploy-pages` (`upload-pages-artifact@v3` + `deploy-pages@v4`).

---

## 🔬 Simulation Benchmarks & Test Calibration

Verified across **44 passing tests** (`26` core + `10` API/monitoring + `8` sequential/L10 tests) at **90.0% `abkit` test coverage** (`ruff check .` clean, `bandit -ll` 0 issues):

| Property | Simulation / Benchmark | Measured Result | Theoretical Expectation | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Type I Error** | A/A Test False Positive Rate (2,000 sims) | **4.45%** | $\sim 5.0\%$ ($\alpha = 0.05$) | ✅ Calibrated |
| **Interval Coverage** | 95% Confidence Interval Coverage (2,000 sims) | **95.00%** | $95.0\%$ | ✅ Exact |
| **CUPED Variance Reduction** | Pre-experiment correlation $\rho = 0.70$ (300 sims) | **48.80%** | $\approx \rho^2 = 49.0\%$ | ✅ Confirmed |
| **CUPED CI Width** | Ratio of adjusted to raw CI width | **0.715** | $\sqrt{1 - 0.49} \approx 0.714$ | ✅ Exact |
| **SRM Power** | Detection rate on 55/45 split skew (500 sims) | **100.0%** | $\approx 100\%$ ($N=10,000$) | ✅ Reliable |
| **SRM False Alarms** | False alert rate on true 50/50 split (500 sims) | **0.20%** | $\le 0.1\%$ ($\alpha = 0.001$) | ✅ Robust |
| **mSPRT Continuous Peeking** | A/A FPR across 10 checkpoints (500 sims, $\alpha=0.05$) | **0.00%** | $\le 5.0\%$ (Ville's inequality) | ✅ Always-Valid |
| **100k Batch Scoring Scale** | 100,000-row T-Learner / S-Learner inference | **53.38 ms / 42.91 ms** | Sub-second batch SLA | ✅ 1.87M+ rows/s |

---

## 📊 Measured Campaign Results (64,000 Hillstrom-Shaped Customers)

Randomized 3-arm experiment: **Men's E-Mail** ($N=21,395$), **Women's E-Mail** ($N=21,247$), and **No E-Mail Control** ($N=21,358$).

### 1. Primary Treatment Effects (All 6 Tests Survived Multiplicity Corrections)

| Arm | Outcome | Absolute Lift | 95% Confidence Interval | Raw $p$-value | Holm-Bonferroni | Benjamini-Hochberg |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Men's E-Mail** | Visit Rate | **+9.12 pp** | `[+8.46%, +9.79%]` | $< 0.0001$ | ✅ Significant | ✅ Significant |
| **Men's E-Mail** | Conversion | **+0.13 pp** | `[+0.053%, +0.208%]` | $0.00098$ | ✅ Significant | ✅ Significant |
| **Men's E-Mail** | Spend / Customer | **+$0.113** | `[+$0.051, +$0.177]`* | $0.00069$ | ✅ Significant | ✅ Significant |
| **Women's E-Mail** | Visit Rate | **+9.37 pp** | `[+8.70%, +10.04%]` | $< 0.0001$ | ✅ Significant | ✅ Significant |
| **Women's E-Mail** | Conversion | **+0.13 pp** | `[+0.054%, +0.210%]` | $0.00088$ | ✅ Significant | ✅ Significant |
| **Women's E-Mail** | Spend / Customer | **+$0.130** | `[+$0.055, +$0.207]`* | $0.00070$ | ✅ Significant | ✅ Significant |

*\*Percentile Bootstrap 95% CI (2,000 resamples).*

### 2. Zero-Inflated Two-Part Revenue Breakdown
- **Conversion Probability:** Lifted from $0.103\%$ in control to $0.234\%$ (Men's) and $0.235\%$ (Women's).
- **Conditional Basket Spend (Buyers Only):** Average order value rose from **$\$62.43$** in control to **$\$76.08$** (Men's) and **$\$82.52$** (Women's).

---

## 📈 Causal Uplift, Sequential mSPRT & Governance Visuals

- **T-Learner Qini AUC:** **187.77** above the $0.0$ random-targeting baseline (**+$0.057/customer** lift in top 30%).
- **PSI Drift & SRM Guardrail:** Max PSI **`0.001286`** (`Stable`); continuous SRM across 10 checkpoints reports **`PASS`** (final $p = 0.7572$).

| Treatment Effects & Targeting Policy Value | Qini Cumulative Uplift Curve |
| :---: | :---: |
| ![Treatment Effects and Policy Profit](images/treatment_effects_and_policy.png) | ![Qini Uplift Curve](images/qini.png) |

| Covariate/Uplift PSI & Continuous SRM Guardrail | Bootstrap Decile Calibration & mSPRT Trajectory |
| :---: | :---: |
| ![PSI and Continuous SRM Monitor](images/psi_and_srm_monitor.png) | ![mSPRT and Decile Calibration](images/msprt_and_calibration.png) |

---

## ⚙️ Repository Structure

```
ab-uplift-toolkit/
├── abkit/
│   ├── __init__.py
│   ├── config.py        # Central thresholds, arm definitions, unit costs
│   ├── data.py          # Data ingestion, schema validation, synthetic generator
│   ├── audit.py         # SRM test, SMD balance table, chi-square independence
│   ├── effects.py       # Two-prop z-test, Welch t-test, bootstrap, two-part spend
│   ├── cuped.py         # CUPED pre-experiment variance reduction
│   ├── multiplicity.py  # Holm-Bonferroni and Benjamini-Hochberg corrections
│   ├── power.py         # Sample size and analytical MDE bisection
│   ├── simulate.py      # Calibration simulations (A/A false positives, coverage)
│   ├── uplift.py        # T-Learner, S-Learner, Decile lift, Qini curve & AUC
│   ├── policy.py        # Optimal targeting policy value & cost sensitivity
│   ├── monitoring.py    # Covariate/Uplift PSI drift & continuous SRM guardrail
│   └── sequential.py    # Always-valid mSPRT & O'Brien-Fleming sequential testing
├── api.py               # FastAPI uplift, batch scoring, sequential & telemetry service
├── app.py               # 6-tab Streamlit Explorer (with custom CSV & mSPRT tab)
├── site/                # Static interactive GitHub Pages experimentation portal
├── Dockerfile           # Slim Python 3.11 container running uvicorn api:app
├── pyproject.toml       # Ruff lint, pytest, and coverage configuration
├── scripts/
│   ├── make_synthetic.py
│   ├── run_simulations.py
│   ├── run_readout.py       # End-to-end readout + monitoring + sequential + charts
│   ├── benchmark_scoring.py # 100k-row uplift scoring scale benchmark
│   └── make_demo_gif.py     # Animated platform demo GIF generator
├── tests/
│   ├── test_all.py                  # 26 core statistical & uplift unit tests
│   ├── test_api_and_monitoring.py   # 10 FastAPI, PSI drift & SRM guardrail tests
│   └── test_sequential_and_l10.py   # 8 mSPRT/OBF, batch-score, /metrics & JSON log tests
├── docs/
│   ├── ADR.md           # Mathematical ADRs (CUPED, Holm/BH, Two-Part, PSI, mSPRT)
│   ├── DECISIONS.md     # Methodological & statistical decision log
│   └── decision_memo.md # 1-page executive decision memo for Head of Growth
├── assets/
│   ├── readout_snapshot.json
│   └── benchmark_snapshot.json
└── requirements.txt
```

---

## 🚀 How to Run

```bash
# 1. Activate environment
.venv\Scripts\Activate.ps1

# 2. Lint, security scan & full test suite with coverage (44 passing tests)
ruff check .
bandit -r abkit api.py app.py scripts -ll
pytest -v --cov=abkit --cov-report=term-missing

# 3. Run calibration simulations, end-to-end readout & 100k benchmark
python -m scripts.run_simulations
python -m scripts.run_readout data/raw/hillstrom.csv
python -m scripts.benchmark_scoring --rows 100000

# 4. Launch FastAPI service (or Docker)
uvicorn api:app --host 0.0.0.0 --port 8000

# 5. Launch interactive 6-tab Streamlit dashboard
streamlit run app.py
```
