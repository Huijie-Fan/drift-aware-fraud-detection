"""
baseline.py
===========

Baseline method: a **static** classifier trained once on an initial window
and then frozen for the remainder of the stream.

This represents the common (and often unstated) assumption in deployed fraud
systems that the data distribution is stationary. It is a fair, strong
baseline -- gradient boosting handles non-linear boundaries and class weights
address imbalance -- but it never adapts after training. Its degradation
across drift events is exactly the gap the adaptive method aims to close.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


class StaticBaseline:
    """Train-once, predict-forever fraud classifier.

    Parameters
    ----------
    train_window : int
        Number of initial stream rows used for the single training pass.
    seed : int
        Random seed for the underlying estimator.
    """

    def __init__(self, train_window: int = 10_000, seed: int = 42):
        self.train_window = train_window
        self.seed = seed
        self.clf = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_depth=6,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        )
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StaticBaseline":
        Xtr = X[: self.train_window]
        ytr = y[: self.train_window]
        self.clf.fit(Xtr, ytr)
        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probability for each row."""
        return self.clf.predict_proba(X)[:, 1]

    def stream_scores(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit on the initial window, then score the *post-training* stream.

        Returns the fraud-probability scores for rows after ``train_window``,
        which is the region used for prequential evaluation so that training
        rows do not inflate the metrics.
        """
        self.fit(X, y)
        return self.predict_proba(X[self.train_window :])


if __name__ == "__main__":
    from data_generator import generate_stream
    from preprocessing import prepare

    df = generate_stream(n_samples=20_000)
    X, y, _ = prepare(df, warmup=4_000)
    base = StaticBaseline(train_window=8_000)
    scores = base.stream_scores(X, y)
    print(f"Scored {len(scores)} post-training rows.")
