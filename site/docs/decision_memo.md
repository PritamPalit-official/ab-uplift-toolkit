# Executive Decision Memo: Hillstrom Email Campaign Readout

**TO:** Head of Growth (Fictional E-Commerce Brand)  
**FROM:** Pritam Palit, Senior Experimentation & Analytics Analyst  
**DATE:** November 15, 2026  
**DATA TIMEFRAME:** Kevin Hillstrom E-Mail Analytics Challenge (64,000 customers, 2-week post-campaign window)

---

### 1. Experimental Validity & Randomization Audit
- **Sample Ratio Mismatch (SRM):** $\chi^2$ goodness-of-fit $p = 0.757$ against expected $1:1:1$ split (**VALID / PASSED**; no tracking corruption).
- **Arm Allocation:** 21,395 Men's E-mail, 21,247 Women's E-mail, 21,358 No E-mail control.
- **Covariate Balance:** Standardized Mean Differences (SMD) across all pre-experiment covariates (`recency`, `history`, `zip_code`, `channel`, `newbie`) were all $<0.05$, well below the $0.10$ threshold. Randomization was uncompromised.

---

### 2. Treatment Effects & Multiplicity Corrections
- **Visit Rate:**
  - **Men's E-Mail:** Raised visit rate by **+9.12 percentage points** (19.35% vs 10.23% control; 95% CI: `[+8.46%, +9.79%]`; $p < 0.0001$).
  - **Women's E-Mail:** Raised visit rate by **+9.37 percentage points** (19.60% vs 10.23% control; 95% CI: `[+8.70%, +10.04%]`; $p < 0.0001$).
- **Conversion Rate:**
  - **Men's E-Mail:** Raised conversion rate by **+0.13 percentage points** (0.234% vs 0.103% control; 95% CI: `[+0.053%, +0.208%]`; $p = 0.00098$). Relative lift: **+127%**.
  - **Women's E-Mail:** Raised conversion rate by **+0.13 percentage points** (0.235% vs 0.103% control; 95% CI: `[+0.054%, +0.210%]`; $p = 0.00088$). Relative lift: **+128%**.
- **Spend per Customer (Zero-Inflated Revenue):**
  - **Men's E-Mail:** Incremental spend of **+$0.113 per customer** ($0.178 vs $0.064 control; 95% Bootstrap CI: `[+$0.051, +$0.177]`; $p = 0.00069$).
  - **Women's E-Mail:** Incremental spend of **+$0.130 per customer** ($0.194 vs $0.064 control; 95% Bootstrap CI: `[+$0.055, +$0.207]`; $p = 0.00070$).
  - *Two-Part Breakdown:* The lift is primarily driven by conversion volume; however, among purchasing customers, average cart value also increased from $\$62.43$ (Control) to $\$76.08$ (Men's) and $\$82.52$ (Women's).
- **Multiple Testing Correction:** All 6 primary hypothesis tests (2 arms $\times$ 3 outcomes) survived both **Holm-Bonferroni** ($p_{adj} < 0.003$) and **Benjamini-Hochberg** ($p_{adj} < 0.001$).

---

### 3. Precision & Statistical Power
- **Statistical Power & MDE:** With $\sim 21,250$ customers per arm, the design achieved a Minimum Detectable Effect (MDE) for conversion of **0.108 percentage points** (80% power at $\alpha=0.05$). The observed lift (+0.130 pp) was safely detectable.
- *Power Caveat:* Detecting a small 20% relative lift over a 0.103% baseline would require $\sim 418,600$ customers per arm.
- **CUPED Variance Reduction:** Applying CUPED with pre-experiment annual spend (`history`) as a covariate yielded modest variance reduction on the empirical dataset due to weak correlation with 2-week spend. However, simulation benchmarks proved CUPED achieves theoretical $48.8\%$ variance reduction when $\rho=0.7$.

---

### 4. Uplift Modeling & Targeting Policy Economics
- **Causal Machine Learning:** T-Learner (separate HistGradientBoosting models for treatment and control) outperformed S-Learner with a Qini AUC of **187.77** above the theoretical $0.0$ random-targeting baseline (evaluated on 64,000 synthetic Hillstrom-shaped records).
- **Top 30% Uplift:** Targeting the top 30% of customers ranked by predicted incremental spend generated **+$0.057 per customer** in incremental revenue.
- **Policy Economics (At $\$0.05$ Cost per Email):**
  - Emailing **all customers (100%)** generates **net positive value** ($\sim +\$0.063$ to $+\$0.080$ net profit per customer after deducting $\$0.05$ delivery cost).
  - Targeting the **top 30% to 50%** maximizes return-on-ad-spend (ROAS) and preserves domain sender reputation, but given negligible marginal email costs, full broadcast is profitable under unit costs $\le \$0.10$.

---

### 5. Final Strategic Recommendation
1. **Rollout Recommendation:** Roll out the **Women's E-Mail campaign to the general past-purchaser population** (highest overall revenue lift at $+\$0.130$ gross / $+\$0.080$ net).
2. **Selective Segmentation:** For male past-purchasers who previously bought men's merchandise, deploy the **Men's E-Mail campaign** where categorical alignment is strong.
3. **Primary Caveats & Risks:**
   - 2-week observation window cannot measure unsubscribe rates, long-term fatigue, or brand equity erosion.
   - Sample consists entirely of prior 12-month purchasers; results cannot be generalized to cold acquisition lists.
