"""
evaluation.py
=============

Evaluation utilities for imbalanced streaming fraud detection.

Accuracy is meaningless here: predicting "never fraud" scores >99%. We use:

* **PR-AUC** (average precision) -- the primary metric, sensitive to the
  minority class.
* **ROC-AUC** -- reported for comparison but known to be optimistic under
  extreme imbalance.
* **Recall @ fixed alert budget** -- the operational view: if analysts can
  review only the top k% of flagged transactions, what fraction of fraud do
  we catch? This mirrors real fraud-ops constraints.
* **Windowed PR-AUC** -- prequential metric computed over sliding windows so
  we can see performance drop and recovery *around drift points*.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Precision-Recall AUC (average precision). Primary metric."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC. Reported for comparison only."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def recall_at_budget(y_true: np.ndarray, scores: np.ndarray, budget: float = 0.01) -> float:
    """Fraction of fraud caught within the top ``budget`` of flagged rows.

    Parameters
    ----------
    budget : float
        Alert budget as a fraction of all transactions (e.g. 0.01 = analysts
        review the top 1% highest-scoring transactions).
    """
    if y_true.sum() == 0:
        return float("nan")
    k = max(1, int(len(scores) * budget))
    top_idx = np.argsort(scores)[::-1][:k]
    caught = y_true[top_idx].sum()
    return float(caught / y_true.sum())


def windowed_pr_auc(
    y_true: np.ndarray, scores: np.ndarray, window: int = 4_000, step: int = 1_000
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PR-AUC over sliding windows along the stream.

    Returns
    -------
    centers : np.ndarray
        Center index of each window (for plotting against time).
    values : np.ndarray
        PR-AUC within each window (NaN where a window has one class only).
    """
    centers, values = [], []
    for s in range(0, len(scores) - window + 1, step):
        e = s + window
        centers.append(s + window // 2)
        values.append(pr_auc(y_true[s:e], scores[s:e]))
    return np.array(centers), np.array(values)


def summarize(y_true: np.ndarray, scores: np.ndarray, budgets=(0.005, 0.01, 0.02)) -> dict:
    """Return a dict of headline metrics for a method."""
    out = {
        "pr_auc": pr_auc(y_true, scores),
        "roc_auc": roc_auc(y_true, scores),
    }
    for b in budgets:
        out[f"recall@{b:.3f}"] = recall_at_budget(y_true, scores, b)
    return out


def detection_latency(
    drift_flags: list[int], true_points: list[int], max_gap: int = 6_000
) -> dict:
    """Match detected drifts to ground-truth drift points.

    For each true drift point, find the first detection at or after it within
    ``max_gap`` rows and report the latency. Unmatched true points count as
    missed detections.

    Returns
    -------
    dict with mean latency (over matched points), n_detected, n_missed,
    and n_false_alarms.
    """
    flags = sorted(drift_flags)
    used = [False] * len(flags)
    latencies = []
    missed = 0
    for tp in true_points:
        match = None
        for idx, f in enumerate(flags):
            if not used[idx] and tp <= f <= tp + max_gap:
                match = idx
                break
        if match is None:
            missed += 1
        else:
            used[match] = True
            latencies.append(flags[match] - tp)
    false_alarms = used.count(False)
    return {
        "mean_latency": float(np.mean(latencies)) if latencies else float("nan"),
        "n_detected": len(latencies),
        "n_missed": missed,
        "n_false_alarms": false_alarms,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.01).astype(int)
    s = rng.random(5_000)
    print(summarize(y, s))
