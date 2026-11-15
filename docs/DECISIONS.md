# Technical & Experimental Decisions Log (DECISIONS.md)

### 1. Challenge & Dataset Architecture
- **Origin & Purpose:** Kevin Hillstrom's MineThatData E-Mail Analytics and Data Mining Challenge. 64,000 customers who bought in the previous 12 months, randomly split into 3 equal arms (21,395 Men's E-Mail, 21,247 Women's E-Mail, 21,358 No E-Mail control).
- **Outcome Window:** 2-week observation window tracking `visit` (binary: visited website), `conversion` (binary: made a purchase), and `spend` (continuous dollar amount, zero-inflated with ~99% zeros).
- **Pre-Experiment Covariates:** `recency` (months since last purchase), `history` (dollars spent over past year), `history_segment`, `mens` (flag: bought men's items), `womens` (flag: bought women's items), `zip_code` (Urban, Suburban, Rural), `newbie` (flag: new customer in past 12 months), and `channel` (Web, Phone, Multichannel). These are strictly pre-experiment.
- **Data Quality Fixes:** The raw dataset commonly contains the spelling typo `"Surburban"` in `zip_code`, which `abkit.data.load_hillstrom` systematically harmonizes to `"Suburban"`.
- **License Situation:** The Hillstrom dataset is publicly shared for educational and benchmarking challenges (MineThatData), but lacks an explicit commercial open license. Raw datasets are git-ignored and not redistributed.

---

### 2. Sample Ratio Mismatch (SRM) & Alpha Selection
- **Problem:** When sample sizes differ from the planned ratio, is it random chance or an execution/tracking bug?
- **Decision:** Use a strict threshold of $\alpha = 0.001$ for the chi-square goodness-of-fit test. With $N=64,000$, standard $\alpha=0.05$ creates unnecessary false alarm investigations.
- **Measured Evidence:** On Hillstrom data, $p = 0.757 > 0.001$ (`flagged = False`), confirming an uncorrupted $1:1:1$ randomization split.

---

### 3. Spend Modeling & Zero-Inflation (Two-Part vs. Simple Welch)
- **Problem:** Over 99% of customers spend $\$0$. A standard t-test assumes approximate normality, which is heavily violated by extreme zero-inflation and skewness.
- **Decision:** Report both Welch's t-test and a **Two-Part Model** ($\text{Conversion Rate} \times \text{Conditional Spend | Purchase}$) supported by **Percentile Bootstrap (2,000 resamples)**.
- **Measured Evidence:** While overall average spend lift is modest ($+\$0.113$ for Men's and $+\$0.130$ for Women's per customer), buyers who converted spent an average of $\$76.08$ (Men's) and $\$82.52$ (Women's) vs. $\$62.43$ (Control).

---

### 4. Multiple Comparison Corrections: Holm vs. Benjamini-Hochberg
- **Problem:** Testing 2 treatment arms across 3 outcomes yields 6 simultaneous hypothesis tests. Without multiplicity control, family-wise false discovery risk reaches $1 - (1 - 0.05)^6 \approx 26.5\%$.
- **Decision:** Apply both **Holm-Bonferroni** (FWER control for conservative stop/go rollout decisions) and **Benjamini-Hochberg** (FDR control for exploratory opportunity identification).
- **Measured Evidence:** All 6 hypothesis tests yielded raw $p < 0.001$, easily surviving both Holm-Bonferroni ($p_{adjusted} < 0.003$) and Benjamini-Hochberg ($p_{adjusted} < 0.001$).

---

### 5. Variance Reduction with CUPED
- **Problem:** Detecting small incremental lifts in zero-inflated spend requires massive sample sizes.
- **Decision:** Implement CUPED using pre-experiment annual spend (`history`) as the control covariate. Because `history` was logged before email delivery, it cannot be contaminated by the treatment effect.
- **Simulation Proof:** Monte Carlo simulations confirmed 48.8% variance reduction for $\rho=0.7$ with zero estimation bias.
