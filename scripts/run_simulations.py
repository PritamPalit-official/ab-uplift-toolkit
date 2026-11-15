"""Prove the toolkit on data with a known truth. Run: python -m scripts.run_simulations"""
from abkit import simulate

print("A/A false-positive rate (target ~0.05): ", simulate.aa_false_positive_rate())
print("95% interval coverage (target ~0.95): ", simulate.ci_coverage())
print("CUPED (rho=0.7):", simulate.cuped_simulation())
print("SRM detection when split is 55/45: ", simulate.srm_detection_rate())
print("SRM false alarms when split is 50/50: ", simulate.srm_detection_rate(true_props=(0.5, 0.5)))
