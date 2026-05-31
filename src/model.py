"""
model.py
========

Improved method: a **drift-aware adaptive ensemble** for streaming fraud
detection under extreme class imbalance.

Core idea
---------
Process the stream in fixed-size blocks. For each block:

1. Score the block with the current ensemble (prequential: test-then-train).
2. Update a Page-Hinkley drift detector with the block's running error
   signal. Page-Hinkley is a classic, lightweight sequential change detector
   that flags when the cumulative deviation of an error signal from its
   historical mean exceeds a threshold.
3. Maintain a bounded pool of block-trained base learners. New blocks always
   add a fresh learner; the ensemble combines learners with weights that
   decay for older learners and are *reset toward the newest learner* when
   drift is detected, so the model recovers quickly after fraudsters shift.

This is deliberately simpler than a full online-learning framework: the goal
is a transparent, reproducible mechanism whose behavior around known drift
points can be inspected, not a black box.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from sklearn.tree import DecisionTreeClassifier


class PageHinkley:
    """Page-Hinkley sequential change detector.

    Detects an increase in the mean of an input signal (here, block error).

    Parameters
    ----------
    delta : float
        Magnitude of allowed drift before accumulation (tolerance).
    threshold : float
        Detection threshold (lambda). Larger => fewer, later detections.
    alpha : float
        Forgetting factor for the running mean.
    """

    def __init__(self, delta: float = 0.0008, threshold: float = 0.008, alpha: float = 0.9):
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self.mean = 0.0
        self.n = 0
        self.cum = 0.0
        self.min_cum = 0.0

    def update(self, x: float) -> bool:
        """Feed one error observation; return True if drift is detected."""
        self.n += 1
        self.mean = self.alpha * self.mean + (1 - self.alpha) * x if self.n > 1 else x
        self.cum += x - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        detected = (self.cum - self.min_cum) > self.threshold
        if detected:
            self.reset()
        return detected


class AdaptiveEnsemble:
    """Block-wise adaptive ensemble of shallow trees with drift response.

    Parameters
    ----------
    block_size : int
        Number of transactions per processing block.
    max_learners : int
        Maximum number of base learners retained in the pool.
    decay : float
        Per-block multiplicative decay applied to existing learner weights.
    seed : int
        Random seed.
    ph_kwargs : dict | None
        Optional keyword overrides for the Page-Hinkley detector.
    """

    def __init__(
        self,
        block_size: int = 2_000,
        max_learners: int = 8,
        decay: float = 0.85,
        seed: int = 42,
        ph_kwargs: dict | None = None,
    ):
        self.block_size = block_size
        self.max_learners = max_learners
        self.decay = decay
        self.seed = seed
        self.learners: deque = deque(maxlen=max_learners)
        self.weights: deque = deque(maxlen=max_learners)
        self.detector = PageHinkley(**(ph_kwargs or {}))
        self.drift_flags: list[int] = []  # stream indices where drift fired
        self._rng = np.random.default_rng(seed)

    def _new_learner(self) -> DecisionTreeClassifier:
        return DecisionTreeClassifier(
            max_depth=6,
            class_weight="balanced",
            random_state=int(self._rng.integers(0, 1_000_000)),
        )

    def _ensemble_proba(self, X: np.ndarray) -> np.ndarray:
        """Weighted average of base-learner fraud probabilities."""
        if not self.learners:
            return np.full(len(X), 0.5)
        w = np.array(self.weights, dtype=float)
        w = w / w.sum()
        agg = np.zeros(len(X))
        for weight, clf in zip(w, self.learners):
            # A learner may not have seen both classes; guard the index.
            classes = clf.classes_
            proba = clf.predict_proba(X)
            if 1 in classes:
                idx = list(classes).index(1)
                agg += weight * proba[:, idx]
        return agg

    def run_stream(self, X: np.ndarray, y: np.ndarray, start: int = 0):
        """Run prequential evaluation over the stream.

        For each block we first *predict* (test) using the current ensemble,
        record scores, then *train* a new learner on that block (train),
        update the drift detector, and adjust weights.

        Parameters
        ----------
        X, y : np.ndarray
            Full scaled stream and labels.
        start : int
            Index at which to begin streaming (e.g. after a warm-up window).

        Returns
        -------
        scores : np.ndarray
            Fraud probabilities for rows ``[start:]`` in stream order.
        info : dict
            Diagnostics including detected drift indices.
        """
        n = len(X)
        scores = np.empty(n - start)
        pos = 0

        i = start
        while i < n:
            j = min(i + self.block_size, n)
            Xb, yb = X[i:j], y[i:j]

            # --- TEST: score the block with the current ensemble ---
            block_scores = self._ensemble_proba(Xb)
            scores[pos : pos + (j - i)] = block_scores
            pos += j - i

            # Block error signal: mean absolute error vs. labels. Robust to
            # imbalance because it is bounded in [0, 1] and reacts when the
            # boundary moves. The very first block is scored by an empty
            # ensemble (constant 0.5) and would corrupt the detector's
            # baseline, so we only feed the detector once a learner exists.
            block_err = float(np.mean(np.abs(block_scores - yb)))
            drifted = self.detector.update(block_err) if self.learners else False

            # --- TRAIN: fit a fresh learner on the just-seen block ---
            if len(np.unique(yb)) >= 2:
                clf = self._new_learner().fit(Xb, yb)
            else:
                # Degenerate block (no fraud): clone behavior of last learner
                # by skipping; keep ensemble unchanged.
                clf = None

            # --- ADAPT: decay old weights, append new learner ---
            self.weights = deque(
                [w * self.decay for w in self.weights], maxlen=self.max_learners
            )
            if clf is not None:
                self.learners.append(clf)
                self.weights.append(1.0)

            if drifted:
                # On drift, sharply down-weight historical learners so the
                # newest block dominates and recovery is fast.
                self.drift_flags.append(i)
                self.weights = deque(
                    [w * 0.1 for w in self.weights], maxlen=self.max_learners
                )
                if self.weights:
                    self.weights[-1] = 1.0

            i = j

        return scores, {"drift_flags": self.drift_flags}


if __name__ == "__main__":
    from data_generator import generate_stream
    from preprocessing import prepare

    df = generate_stream(n_samples=20_000)
    X, y, _ = prepare(df, warmup=4_000)
    model = AdaptiveEnsemble()
    scores, info = model.run_stream(X, y, start=8_000)
    print(f"Scored {len(scores)} rows; drift flags at {info['drift_flags']}")
