"""100k-Row Uplift Scoring Scale Benchmark. Run: python -m scripts.benchmark_scoring"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from abkit import config, uplift
from abkit.data import load_hillstrom, make_synthetic_hillstrom

RAW_DATA_PATH = Path("data/raw/hillstrom.csv")


def run_benchmark(n_rows: int = 100_000, save_snapshot: bool = False) -> dict:
    """Fit T/S-Learners on 64k Hillstrom training split and benchmark vectorized scoring on 100k rows."""
    train_source = (
        load_hillstrom(RAW_DATA_PATH)
        if RAW_DATA_PATH.exists()
        else make_synthetic_hillstrom(n=64_000, seed=config.SEED)
    )
    rng = np.random.default_rng(config.SEED)
    is_train = rng.random(len(train_source)) < 0.7
    train_df = train_source[is_train].copy()
    train_df["treat"] = (train_df[config.ARM_COL] != config.ARMS["control"]).astype(int)

    x_train = uplift.design_matrix(train_df, config.COVARIATES_NUM, config.COVARIATES_CAT)
    y_train = train_df["spend"].to_numpy(dtype=float)
    t_train = train_df["treat"].to_numpy(dtype=int)

    t_fit0 = time.perf_counter()
    t_learner = uplift.TLearner(binary=False, seed=config.SEED).fit(x_train, y_train, t_train)
    t_fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    s_fit0 = time.perf_counter()
    s_learner = uplift.SLearner(binary=False, seed=config.SEED).fit(x_train, y_train, t_train)
    s_fit_ms = (time.perf_counter() - s_fit0) * 1000.0

    bench_df = make_synthetic_hillstrom(n=n_rows, seed=config.SEED + 100)

    dm0 = time.perf_counter()
    x_bench = uplift.design_matrix(bench_df, config.COVARIATES_NUM, config.COVARIATES_CAT, columns=x_train.columns)
    design_matrix_ms = (time.perf_counter() - dm0) * 1000.0

    t0 = time.perf_counter()
    t_scores = t_learner.predict_uplift(x_bench)
    t_score_ms = (time.perf_counter() - t0) * 1000.0

    s0 = time.perf_counter()
    s_scores = s_learner.predict_uplift(x_bench)
    s_score_ms = (time.perf_counter() - s0) * 1000.0

    if len(t_scores) != n_rows or len(s_scores) != n_rows:
        raise RuntimeError(f"Expected {n_rows} predictions, got {len(t_scores)} / {len(s_scores)}.")
    if not (np.all(np.isfinite(t_scores)) and np.all(np.isfinite(s_scores))):
        raise RuntimeError("Non-finite predictions encountered during 100k scoring benchmark.")

    t_total_ms = design_matrix_ms + t_score_ms
    s_total_ms = design_matrix_ms + s_score_ms

    payload = {
        "n_rows": n_rows,
        "train_rows": int(len(train_df)),
        "n_features": int(x_bench.shape[1]),
        "design_matrix_ms": round(design_matrix_ms, 2),
        "t_learner_fit_ms": round(t_fit_ms, 2),
        "s_learner_fit_ms": round(s_fit_ms, 2),
        "t_learner_score_ms": round(t_score_ms, 2),
        "s_learner_score_ms": round(s_score_ms, 2),
        "t_learner_e2e_ms": round(t_total_ms, 2),
        "s_learner_e2e_ms": round(s_total_ms, 2),
        "t_learner_rows_per_sec": round(n_rows / (t_total_ms / 1000.0), 1),
        "s_learner_rows_per_sec": round(n_rows / (s_total_ms / 1000.0), 1),
        "mean_pred_uplift_t": round(float(np.mean(t_scores)), 6),
        "mean_pred_uplift_s": round(float(np.mean(s_scores)), 6),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }

    os.makedirs("results", exist_ok=True)
    Path("results/benchmark_100k.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if save_snapshot:
        os.makedirs("assets", exist_ok=True)
        Path("assets/benchmark_snapshot.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 100k-row uplift scoring scale benchmark.")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--save-snapshot", action="store_true")
    args = parser.parse_args()
    res = run_benchmark(n_rows=args.rows, save_snapshot=args.save_snapshot)
    print(json.dumps(res, indent=2))
