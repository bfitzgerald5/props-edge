"""Probability calibration diagnostics.

For a betting model the thing that must be right is the PROBABILITY, not the point
estimate. If the model says "62% to go over", those bets must hit ~62% of the time.
These tools measure that directly on (predicted P(over), realized over 0/1) pairs.

  - brier_score : mean squared error of the probabilities (lower better)
  - log_loss    : penalises confident wrong calls harder (lower better)
  - ece         : expected calibration error = avg |predicted - observed| across bins
  - reliability_curve / print_reliability : the bin-by-bin picture
"""
from __future__ import annotations
import numpy as np


def brier_score(prob, y) -> float:
    prob = np.asarray(prob, float); y = np.asarray(y, float)
    return float(np.mean((prob - y) ** 2))


def log_loss(prob, y) -> float:
    p = np.clip(np.asarray(prob, float), 1e-9, 1 - 1e-9); y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_curve(prob, y, n_bins: int = 10):
    """Return per-bin (bin_center, mean_predicted, observed_freq, count)."""
    prob = np.asarray(prob, float); y = np.asarray(y, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append((0.5 * (edges[b] + edges[b + 1]),
                     float(prob[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


def ece(prob, y, n_bins: int = 10) -> float:
    prob = np.asarray(prob, float)
    rows = reliability_curve(prob, y, n_bins)
    n = len(prob)
    return float(sum(cnt / n * abs(pred - obs) for _, pred, obs, cnt in rows))


def print_reliability(prob, y, n_bins: int = 10, label: str = "") -> None:
    print(f"  reliability {label}".rstrip())
    print(f"    {'pred':>6} {'obs':>6} {'n':>6}   (well-calibrated => pred ~= obs)")
    for _, pred, obs, cnt in reliability_curve(prob, y, n_bins):
        bar = "#" * int(round(obs * 20))
        print(f"    {pred:6.2f} {obs:6.2f} {cnt:6d}   {bar}")
    print(f"    Brier={brier_score(prob, y):.4f}  LogLoss={log_loss(prob, y):.4f}  "
          f"ECE={ece(prob, y, n_bins):.4f}")
