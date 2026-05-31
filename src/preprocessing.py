"""
preprocessing.py
================

Lightweight preprocessing utilities for the fraud stream.

The key design constraint is **no temporal leakage**: in a streaming setting
we must never use future statistics to transform past data. We therefore fit
the scaler only on an initial warm-up window and apply it forward, mirroring
how a deployed model would standardize incoming transactions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_PREFIX = "f"


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of model input columns (features + log amount)."""
    feats = [c for c in df.columns if c.startswith(FEATURE_PREFIX)]
    return feats + ["log_amount"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a log-transformed amount column.

    Transaction amounts are heavy-tailed, so a log transform stabilizes the
    feature for linear and tree models alike. Returns a copy; the input is
    not mutated.
    """
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount"].clip(lower=0))
    return out


class StreamScaler:
    """Standard scaler fit once on a warm-up window, then applied forward.

    This avoids leakage from future data while still normalizing features to
    comparable scales for the base learners.
    """

    def __init__(self, warmup: int = 5_000):
        self.warmup = warmup
        self._scaler = StandardScaler()
        self._cols: list[str] | None = None
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "StreamScaler":
        self._cols = feature_columns(df)
        warm = df.iloc[: self.warmup]
        self._scaler.fit(warm[self._cols].values)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("StreamScaler must be fit before transform().")
        return self._scaler.transform(df[self._cols].values)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def prepare(df: pd.DataFrame, warmup: int = 5_000) -> tuple[np.ndarray, np.ndarray, StreamScaler]:
    """End-to-end prep: engineer features, scale, and return arrays.

    Returns
    -------
    X : np.ndarray
        Scaled feature matrix in stream order.
    y : np.ndarray
        Integer labels in stream order.
    scaler : StreamScaler
        The fitted scaler (kept so the same transform can be reused).
    """
    eng = add_engineered_features(df)
    scaler = StreamScaler(warmup=warmup).fit(eng)
    X = scaler.transform(eng)
    y = eng["label"].values.astype(int)
    return X, y, scaler


if __name__ == "__main__":
    from data_generator import generate_stream

    df = generate_stream(n_samples=10_000)
    X, y, _ = prepare(df, warmup=2_000)
    print(f"X shape: {X.shape}, positives: {int(y.sum())}")
