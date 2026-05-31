"""
data_generator.py
=================

Generate a synthetic, time-ordered credit-card transaction stream with
configurable concept drift and extreme class imbalance.

Why synthetic?
--------------
Real fraud datasets cannot be redistributed and rarely expose a clean,
controllable drift signal. A synthetic generator lets us *inject* drift at
known time points so we can measure how well a detector reacts. The feature
design loosely mirrors the structure of the public ULB credit-card dataset:
a handful of correlated numeric features plus an amount feature, with fraud
forming a small, shifting cluster in feature space.

The generator is fully deterministic given a seed, which is what makes the
experiments reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sample_class(
    rng: np.random.Generator,
    n: int,
    centers: np.ndarray,
    spread: float,
) -> np.ndarray:
    """Sample ``n`` points from a mixture of Gaussian blobs.

    Parameters
    ----------
    rng : np.random.Generator
        Seeded random generator.
    n : int
        Number of samples to draw.
    centers : np.ndarray, shape (k, d)
        Cluster centers for this class.
    spread : float
        Standard deviation of each blob.

    Returns
    -------
    np.ndarray, shape (n, d)
        Sampled feature rows.
    """
    k, d = centers.shape
    assign = rng.integers(0, k, size=n)
    noise = rng.normal(0.0, spread, size=(n, d))
    return centers[assign] + noise


def generate_stream(
    n_samples: int = 60_000,
    n_features: int = 8,
    fraud_rate: float = 0.008,
    n_drifts: int = 2,
    drift_strength: float = 1.8,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a time-ordered transaction stream with concept drift.

    The stream is split into ``n_drifts + 1`` regimes of equal length. At each
    regime boundary the fraud cluster centers are shifted, simulating
    fraudsters changing tactics. Legitimate behavior also drifts slightly so
    that the decision boundary, not just the prior, changes.

    Parameters
    ----------
    n_samples : int
        Total number of transactions in the stream.
    n_features : int
        Number of numeric features (excluding the engineered amount).
    fraud_rate : float
        Base fraction of fraudulent transactions (extreme imbalance).
    n_drifts : int
        Number of abrupt drift events injected into the stream.
    drift_strength : float
        Magnitude of the center shift applied at each drift point.
    seed : int
        Random seed for full reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: ``t`` (integer time index), ``f0..f{n-1}`` features,
        ``amount``, and ``label`` (0 = legit, 1 = fraud). Rows are sorted by
        ``t`` so downstream code can treat the frame as a stream.
    """
    rng = np.random.default_rng(seed)
    regime_len = n_samples // (n_drifts + 1)

    # Base cluster centers for each class.
    legit_centers = rng.normal(0.0, 1.0, size=(3, n_features))
    fraud_centers = rng.normal(0.0, 1.0, size=(2, n_features)) + 2.5

    frames = []
    t0 = 0
    for regime in range(n_drifts + 1):
        # Apply a deterministic shift each regime after the first.
        shift = drift_strength * regime
        # Fraud drifts more aggressively than legit traffic.
        f_centers = fraud_centers + shift
        l_centers = legit_centers + 0.4 * shift

        n_reg = regime_len if regime < n_drifts else n_samples - t0
        n_fraud = max(1, int(round(n_reg * fraud_rate)))
        n_legit = n_reg - n_fraud

        legit = _sample_class(rng, n_legit, l_centers, spread=0.9)
        fraud = _sample_class(rng, n_fraud, f_centers, spread=0.7)

        X = np.vstack([legit, fraud])
        y = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])

        # Engineered "amount": fraud skews toward larger amounts, and the
        # relationship itself drifts over regimes.
        base_amt = rng.lognormal(mean=3.0, sigma=1.0, size=n_reg)
        fraud_boost = (1.0 + 0.5 * regime) * y
        amount = base_amt * (1.0 + fraud_boost)

        # Shuffle within the regime so fraud is not block-ordered, but keep
        # regimes themselves in temporal order.
        order = rng.permutation(n_reg)
        X, y, amount = X[order], y[order], amount[order]

        t = np.arange(t0, t0 + n_reg)
        t0 += n_reg

        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)])
        df.insert(0, "t", t)
        df["amount"] = amount
        df["label"] = y.astype(int)
        frames.append(df)

    stream = pd.concat(frames, ignore_index=True)
    stream = stream.sort_values("t").reset_index(drop=True)
    return stream


def drift_points(n_samples: int, n_drifts: int) -> list[int]:
    """Return the ground-truth time indices where drift was injected.

    Useful for evaluating drift-detection latency.
    """
    regime_len = n_samples // (n_drifts + 1)
    return [regime_len * (i + 1) for i in range(n_drifts)]


if __name__ == "__main__":
    df = generate_stream()
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Fraud rate: {df['label'].mean():.4f}")
    print(f"Injected drift points: {drift_points(len(df), 2)}")
