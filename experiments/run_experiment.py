"""
run_experiment.py
=================

Reproducible end-to-end experiment comparing the static baseline against the
drift-aware adaptive ensemble on a synthetic fraud stream with injected
concept drift.

Run from the repository root:

    python experiments/run_experiment.py

Outputs:
    results/metrics.json        headline metrics for both methods
    results/windowed_pr_auc.png performance vs. stream position
    results/pr_auc_bars.png     summary bar chart
    results/drift_report.json   drift-detection latency diagnostics

The experiment is deterministic given the seed and runs in a couple of
minutes on a laptop.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

# Make ``src`` importable whether run from root or elsewhere.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_generator import generate_stream, drift_points  # noqa: E402
from preprocessing import prepare  # noqa: E402
from baseline import StaticBaseline  # noqa: E402
from model import AdaptiveEnsemble  # noqa: E402
import evaluation as ev  # noqa: E402
import visualization as viz  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Drift-aware fraud detection experiment")
    p.add_argument("--n-samples", type=int, default=60_000)
    p.add_argument("--n-drifts", type=int, default=2)
    p.add_argument("--fraud-rate", type=float, default=0.008)
    p.add_argument("--drift-strength", type=float, default=1.8)
    p.add_argument("--warmup", type=int, default=5_000)
    p.add_argument("--train-window", type=int, default=10_000)
    p.add_argument("--block-size", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", type=str, default=os.path.join(ROOT, "results"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("[1/5] Generating synthetic fraud stream ...")
    df = generate_stream(
        n_samples=args.n_samples,
        fraud_rate=args.fraud_rate,
        n_drifts=args.n_drifts,
        drift_strength=args.drift_strength,
        seed=args.seed,
    )
    true_pts = drift_points(len(df), args.n_drifts)
    print(f"      stream rows={len(df)}, fraud_rate={df['label'].mean():.4f}, "
          f"injected drift at {true_pts}")

    print("[2/5] Preprocessing (leakage-safe scaling) ...")
    X, y, _ = prepare(df, warmup=args.warmup)

    # Both methods are evaluated on the SAME post-training region for a fair
    # comparison. The baseline trains on [0:train_window]; the adaptive model
    # warm-starts from train_window too (its first blocks build the pool).
    eval_start = args.train_window
    y_eval = y[eval_start:]
    # Ground-truth drift points expressed in the evaluated region's frame.
    eval_true_pts = [tp - eval_start for tp in true_pts if tp >= eval_start]

    print("[3/5] Running static baseline ...")
    base = StaticBaseline(train_window=args.train_window, seed=args.seed)
    base_scores = base.stream_scores(X, y)

    print("[4/5] Running drift-aware adaptive ensemble ...")
    model = AdaptiveEnsemble(block_size=args.block_size, seed=args.seed)
    adapt_scores, info = model.run_stream(X, y, start=eval_start)
    # Express detected drift in the evaluated region's frame.
    eval_detected = [f - eval_start for f in info["drift_flags"]]

    print("[5/5] Evaluating and plotting ...")
    summary = {
        "static_baseline": ev.summarize(y_eval, base_scores),
        "adaptive_ensemble": ev.summarize(y_eval, adapt_scores),
    }

    win = {
        "static_baseline": ev.windowed_pr_auc(y_eval, base_scores),
        "adaptive_ensemble": ev.windowed_pr_auc(y_eval, adapt_scores),
    }

    drift_report = ev.detection_latency(eval_detected, eval_true_pts)

    # --- persist artifacts ---
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.outdir, "drift_report.json"), "w") as f:
        json.dump(
            {"detected_eval_frame": eval_detected,
             "true_eval_frame": eval_true_pts,
             **drift_report},
            f, indent=2,
        )

    viz.plot_windowed_performance(
        win, eval_true_pts, {"adaptive_ensemble": eval_detected},
        os.path.join(args.outdir, "windowed_pr_auc.png"),
    )
    viz.plot_metric_bars(summary, "pr_auc", os.path.join(args.outdir, "pr_auc_bars.png"))

    # --- console report ---
    print("\n================ RESULTS ================")
    for name, m in summary.items():
        print(f"\n{name}")
        for k, v in m.items():
            print(f"  {k:14s}: {v:.4f}")
    print("\nDrift detection (eval frame):")
    for k, v in drift_report.items():
        print(f"  {k:16s}: {v}")
    pr_gain = summary["adaptive_ensemble"]["pr_auc"] - summary["static_baseline"]["pr_auc"]
    print(f"\nPR-AUC improvement (adaptive - static): {pr_gain:+.4f}")
    print(f"\nArtifacts written to: {args.outdir}")
    print("=========================================")


if __name__ == "__main__":
    main()
