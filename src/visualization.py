"""
visualization.py
================

Matplotlib helpers to visualize prequential performance and drift response.
All functions save to a path and avoid any interactive backend so they run
headless in CI or on a laptop.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np


def plot_windowed_performance(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    true_points: list[int],
    detected: dict[str, list[int]] | None,
    out_path: str,
    title: str = "Windowed PR-AUC across the stream",
) -> str:
    """Plot windowed PR-AUC for each method with drift markers.

    Parameters
    ----------
    series : dict
        Mapping method-name -> (window_centers, pr_auc_values).
    true_points : list[int]
        Ground-truth injected drift indices (offset to the evaluated region
        should already be applied by the caller).
    detected : dict | None
        Optional mapping method-name -> list of detected drift indices.
    out_path : str
        File path for the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (centers, values) in series.items():
        ax.plot(centers, values, marker="o", ms=3, lw=1.5, label=name)

    for tp in true_points:
        ax.axvline(tp, color="k", ls="--", alpha=0.5)
    # Label only the first dashed line to avoid legend clutter.
    if true_points:
        ax.axvline(true_points[0], color="k", ls="--", alpha=0.5, label="injected drift")

    if detected:
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for k, (name, flags) in enumerate(detected.items()):
            for f in flags:
                ax.axvline(f, color=colors[k % len(colors)], ls=":", alpha=0.6)

    ax.set_xlabel("Stream position (transaction index)")
    ax.set_ylabel("PR-AUC (windowed)")
    ax.set_title(title)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_metric_bars(summary: dict[str, dict], metric: str, out_path: str) -> str:
    """Bar chart comparing a single metric across methods."""
    names = list(summary.keys())
    vals = [summary[n][metric] for n in names]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, vals, color=["#888888", "#2c7fb8"][: len(names)])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel(metric)
    ax.set_ylim(0, max(vals) * 1.2 + 0.05)
    ax.set_title(f"{metric} by method")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
