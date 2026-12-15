# Architecture Decision Records (`docs/ADR.md`)

This document records the core statistical, causal inference, and production governance design decisions for **Project #4 (`ab-uplift-toolkit`)**.

---

## ADR-001: CUPED Variance Reduction & Optimal $\theta$ Derivation

### Context
In online marketing experiments with high-variance outcomes (e.g., 2-week customer spend), standard difference-in-means estimators ($\bar{Y}_T - \bar{Y}_C$) require large sample sizes to achieve acceptable Minimum Detectable Effects (MDE).

### Mathematical Formulation
Given a post-experiment outcome $Y$ and a **strictly pre-experiment** covariate $X$ (e.g., prior 12-month spend `history`), CUPED defines the adjusted outcome:

$$Y_{\text{cuped}} = Y - \theta \left(X - \mathbb{E}[X]\right)$$

Because randomization ensures $\mathbb{E}[X_T] = \mathbb{E}[X_C]$, the difference-in-means remains **unbiased**:

$$\mathbb{E}[\bar{Y}_{\text{cuped}, T} - \bar{Y}_{\text{cuped}, C}] = \mathbb{E}[\bar{Y}_T - \bar{Y}_C]$$

Minimizing $\text{Var}(Y_{\text{cuped}}) = \text{Var}(Y) + \theta^2 \text{Var}(X) - 2\theta\,\text{Cov}(X, Y)$ with respect to $\theta$ yields the closed-form optimum:

$$\theta^* = \frac{\text{Cov}(X, Y)}{\text{Var}(X)}$$

Under $\theta^*$, the theoretical variance reduction factor is:

$$1 - \frac{\text{Var}(Y_{\text{cuped}})}{\text{Var}(Y)} = \rho_{X, Y}^2$$

and the confidence interval width scales by $\sqrt{1 - \rho_{X,Y}^2}$.

### Implementation Decision (`abkit/cuped.py` & `POST /cuped/variance-reduction`)
- Estimate $\theta$ on the **pooled** treatment + control sample (`np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)`) and center $X$ around the pooled sample mean to prevent arm-specific leakage.
- Enforce strict pre-treatment orthogonality: never pass post-treatment variables as $X$, as doing so attenuates true treatment effects.
- Empirical calibration (`abkit/simulate.py`) confirms $48.8\%$ variance reduction and $0.715\times$ CI width at $\rho = 0.70$, matching theoretical $\rho^2 = 49.0\%$ and $\sqrt{1 - 0.49} \approx 0.714$.

---

## ADR-002: Multiplicity Control — Holm-Bonferroni vs. Benjamini-Hochberg

### Context
The Hillstrom readout evaluates **2 treatment arms** (`Mens E-Mail`, `Womens E-Mail`) across **3 primary KPIs** (`visit`, `conversion`, `spend`), yielding $m = 6$ simultaneous hypothesis tests. Unadjusted $\alpha = 0.05$ inflates the family-wise false positive risk to $1 - (1 - 0.05)^6 \approx 26.5\%$.

### Trade-Off Comparison
| Criterion | Holm-Bonferroni (`multiplicity.holm`) | Benjamini-Hochberg (`multiplicity.benjamini_hochberg`) |
| :--- | :--- | :--- |
| **Error Metric Controlled** | **FWER** (Family-Wise Error Rate: $P(\text{any false positive}) \le \alpha$) | **FDR** (False Discovery Rate: $\mathbb{E}[V / \max(R, 1)] \le \alpha$) |
| **Algorithm** | Step-down: sort $p_{(1)} \le \dots \le p_{(m)}$, multiply by $(m - k + 1)$, enforce monotonicity | Step-up: sort descending, scale by $m / k$, enforce monotonicity |
| **Statistical Power** | Lower power (more conservative), uniform FWER guarantee under arbitrary dependence | Higher power when multiple true effects exist |
| **Production Role** | **Primary shipping / launch gate** where a single false positive incurs rollout cost | **Exploratory segment / metric discovery** across many hypotheses |

### Decision
Report both adjusted p-values side by side in `abkit/multiplicity.py`, `scripts/run_readout.py`, and `GET /readout`, requiring **Holm-Bonferroni** survival for launch sign-off while retaining **Benjamini-Hochberg** for secondary diagnostics.

---

## ADR-003: Zero-Inflated Revenue — Two-Part Spend Modeling vs. Naive t-Test

### Context
Approximately $99.8\%$ of Hillstrom observations record `spend = $0.00`, producing extreme right skewness and mass at zero.

### Failure Modes of a Naive Student's / Welch t-Test Alone
1. **Heavy Right Tail:** A few high-value orders inflate sample variance and distort normal approximations at small/moderate $N$.
2. **Opaque Mechanism:** A single mean difference hides *why* spend changed — did more customers convert, or did converters spend more per order?

### Decision (`abkit/effects.py`)
Combine three complementary estimators for `spend`:
1. **Welch's t-test** (Satterthwaite degrees of freedom) as a fast, unequal-variance reference benchmark.
2. **Percentile Bootstrap (2,000 resamples)** for non-parametric $95\%$ confidence intervals immune to distributional skewness.
3. **Two-Part Spend Decomposition**:
   $$\mathbb{E}[\text{Spend}] = P(\text{Spend} > 0) \times \mathbb{E}[\text{Spend} \mid \text{Spend} > 0]$$
   separating extensive-margin lift (conversion rate) from intensive-margin lift (conditional average order value).

---

## ADR-004: Production Drift & Randomization Guardrails (`abkit/monitoring.py`)

### Context
Moving from offline notebook readouts to an API-backed experimentation platform requires automated detection of (a) population shift between training and holdout/serving traffic and (b) mid-flight randomization failures.

### Decision
1. **Population Stability Index (PSI):** Monitor pre-treatment covariates (`recency`, `history`, `channel`) and predicted uplift deciles (`holdout` vs. `training`) with industry thresholds:
   - $\text{PSI} < 0.10$: **Stable**
   - $0.10 \le \text{PSI} \le 0.25$: **Moderate** (investigate feature pipeline)
   - $\text{PSI} > 0.25$: **Drift** (trigger model recalibration / rollout freeze)
2. **Continuous SRM Chi-Square Guardrail:** Evaluate cumulative arm allocation chi-square goodness-of-fit across sequential traffic checkpoints (`10%` to `100%`) at strict $\alpha = 0.001$ to catch routing or logging regressions early without noisy false alarms.

---

## ADR-005: Always-Valid Sequential Testing — mSPRT & O'Brien-Fleming Alpha Spending (`abkit/sequential.py`)

### Context
Fixed-horizon $t$-tests inflate Type-I error rapidly when analysts peek continuously at incoming traffic (e.g., 10 looks at $\alpha = 0.05$ raises empirical false positives toward $\sim 19\%$).

### Decision
Implement two complementary sequential inference engines in `abkit/sequential.py` and expose them via `POST /sequential/evaluate` and Tab 6 of `app.py`:
1. **Scale-Invariant Mixture SPRT (mSPRT):** Places a Normal mixing prior $\theta/\sigma \sim \mathcal{N}(0, \tau^2)$ on the standardized effect size to yield a nonnegative supermartingale e-value:
   $$\Lambda_n = \sqrt{\frac{1}{1 + n_{\text{eff}}\tau^2}} \exp\left(\frac{n_{\text{eff}}\tau^2}{2(1 + n_{\text{eff}}\tau^2)} Z_n^2\right)$$
   By Ville's inequality, rejecting when $\max_{k \le n} \Lambda_k \ge 1/\alpha$ guarantees $\mathbb{P}_{H_0}(\exists n: \Lambda_n \ge 1/\alpha) \le \alpha$ for arbitrary continuous peeking, with exact dual always-valid confidence sequences and $p_{\text{av}}(n) = \min(1, 1 / \max_{k \le n} \Lambda_k)$.
2. **Lan-DeMets O'Brien-Fleming Alpha Spending:** Computes exact group-sequential critical $|Z|$ boundaries via 1D recursive Gaussian density integration so cumulative Type-I error matches $\alpha^*(t) = 2(1 - \Phi(z_{\alpha/2}/\sqrt{t}))$. On Hillstrom Women's E-Mail spend ($\alpha=0.05, \tau=0.05$), mSPRT triggers `REJECT_EARLY` at **70% traffic** ($E = 48.61$ final, $p_{\text{av}} = 0.0206$), while Monte Carlo A/A simulations confirm strict Type-I error control.
