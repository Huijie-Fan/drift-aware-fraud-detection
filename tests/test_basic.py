"""
test_basic.py
=============

Lightweight smoke and correctness tests. Run with:

    python -m pytest tests/ -q

These are intentionally fast (small streams) so they double as a quick
sanity check that the pipeline is wired correctly.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_generator import generate_stream, drift_points  # noqa: E402
from preprocessing import prepare, feature_columns, add_engineered_features  # noqa: E402
from baseline import StaticBaseline  # noqa: E402
from model import AdaptiveEnsemble, PageHinkley  # noqa: E402
import evaluation as ev  # noqa: E402


def test_stream_shape_and_imbalance():
    df = generate_stream(n_samples=10_000, fraud_rate=0.01, seed=1)
    assert len(df) == 10_000
    assert {"t", "amount", "label"}.issubset(df.columns)
    rate = df["label"].mean()
    # Imbalance should be small but non-zero.
    assert 0 < rate < 0.05


def test_stream_is_time_ordered():
    df = generate_stream(n_samples=5_000, seed=2)
    assert (df["t"].values == np.sort(df["t"].values)).all()


def test_drift_points_count():
    pts = drift_points(9_000, n_drifts=2)
    assert len(pts) == 2
    assert all(0 < p < 9_000 for p in pts)


def test_preprocessing_no_nan_and_shape():
    df = generate_stream(n_samples=6_000, seed=3)
    X, y, _ = prepare(df, warmup=1_500)
    assert X.shape[0] == len(df)
    assert not np.isnan(X).any()
    assert set(np.unique(y)).issubset({0, 1})


def test_engineered_feature_present():
    df = add_engineered_features(generate_stream(n_samples=1_000, seed=4))
    assert "log_amount" in df.columns
    assert "log_amount" in feature_columns(df)


def test_baseline_runs_and_scores_in_range():
    df = generate_stream(n_samples=8_000, seed=5)
    X, y, _ = prepare(df, warmup=2_000)
    base = StaticBaseline(train_window=4_000, seed=5)
    scores = base.stream_scores(X, y)
    assert len(scores) == len(X) - 4_000
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_adaptive_runs_and_scores_in_range():
    df = generate_stream(n_samples=8_000, seed=6)
    X, y, _ = prepare(df, warmup=2_000)
    model = AdaptiveEnsemble(block_size=1_000, seed=6)
    scores, info = model.run_stream(X, y, start=4_000)
    assert len(scores) == len(X) - 4_000
    assert scores.min() >= 0.0 and scores.max() <= 1.0
    assert "drift_flags" in info


def test_page_hinkley_detects_shift():
    ph = PageHinkley(delta=0.001, threshold=0.5)
    detected_any = False
    # Stable low signal, then a sustained jump.
    for _ in range(200):
        ph.update(0.05)
    for _ in range(200):
        if ph.update(0.8):
            detected_any = True
            break
    assert detected_any


def test_metrics_sane():
    rng = np.random.default_rng(0)
    y = (rng.random(3_000) < 0.02).astype(int)
    # Perfectly informative score => high PR-AUC.
    good = y + rng.normal(0, 0.01, size=len(y))
    s = ev.summarize(y, good)
    assert s["pr_auc"] > 0.8
    assert 0.0 <= s["recall@0.010"] <= 1.0


def test_recall_at_budget_bounds():
    rng = np.random.default_rng(1)
    y = (rng.random(2_000) < 0.05).astype(int)
    s = rng.random(2_000)
    r = ev.recall_at_budget(y, s, budget=0.1)
    assert 0.0 <= r <= 1.0
