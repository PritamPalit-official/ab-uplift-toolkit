"""Everything you might change lives here. Values marked ASSUMPTION are yours to justify."""

# Arm labels as they appear in the `segment` column. Check them with value_counts().
ARMS = {"control": "No E-Mail", "mens": "Mens E-Mail", "womens": "Womens E-Mail"}
ARM_COL = "segment"
OUTCOMES = ["visit", "conversion", "spend"]
BINARY_OUTCOMES = ["visit", "conversion"]
COVARIATES_NUM = ["recency", "history", "mens", "womens", "newbie"]
COVARIATES_CAT = ["zip_code", "channel"]
PRE_COVARIATE = "history"  # measured BEFORE the experiment, so it is safe for CUPED

ALPHA = 0.05
SEED = 42
SMD_FLAG = 0.1  # standardised mean difference above this is flagged
SRM_ALPHA = 0.001  # sample-ratio-mismatch tests use a strict threshold

COST_PER_EMAIL = 0.05  # ASSUMPTION: cost of sending one email, in the data's currency
MARGIN_RATE = 1.0  # ASSUMPTION: share of spend that is margin (1.0 = spend is value)
