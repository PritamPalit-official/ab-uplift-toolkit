"""Generate synthetic Hillstrom dataset. Run: python -m scripts.make_synthetic"""
import os

from abkit.data import make_synthetic_hillstrom

os.makedirs("data/raw", exist_ok=True)
df = make_synthetic_hillstrom(n=64000, seed=42)
synth_path = "data/raw/hillstrom_synthetic.csv"
raw_path = "data/raw/hillstrom.csv"

df.to_csv(synth_path, index=False)
df.to_csv(raw_path, index=False)

print(f"Generated {len(df):,} synthetic rows -> {synth_path} & {raw_path}")
