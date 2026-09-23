"""Probability recalibration (dependency-free).

A model can rank outcomes well yet be MIScalibrated -- e.g. it says 0.80 when the true
rate is 0.55. Recalibration learns a monotone map from the model's raw probability to a
calibrated one, fit on recent out-of-sample (prob, outcome) pairs. This is the standard
way to make a model clear a calibration gate: correct the probabilities rather than
retrain the model.

Two methods, both implemented without scikit-learn:
  - Isotonic (PAV): a non-decreasing step map. Flexible, the usual default. Needs a
    decent sample count (a few hundred) or it overfits.
  - Platt: a 1-parameter logistic squeeze/stretch in logit space. More stable on small
    samples, but can only apply a smooth sigmoid correction.

Both expose .fit(p_raw, y).transform(p) and preserve ranking (monotone), so relative
edges are unchanged -- only the probability levels move.
"""
from __future__ import annotations
import numpy as np


def _pav(y: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators -> non-decreasing fit of y (already ordered by x)."""
    vals, wts, lens = [], [], []
    for yi in y:
        v, w, ln = float(yi), 1.0, 1
        while vals and vals[-1] >= v:          # violation -> merge with previous block
            pv, pw, pl = vals.pop(), wts.pop(), lens.pop()
            v = (v * w + pv * pw) / (w + pw)
            w += pw; ln += pl
        vals.append(v); wts.append(w); lens.append(ln)
    out = np.empty(len(y)); i = 0
    for v, ln in zip(vals, lens):
        out[i:i + ln] = v; i += ln
    return out


class IsotonicCalibrator:
    def fit(self, p_raw, y):
        p = np.asarray(p_raw, float); y = np.asarray(y, float)
        order = np.argsort(p, kind="mergesort")
        xs = p[order]; fitted = _pav(y[order])
        # collapse duplicate x's (keep last fitted value) so np.interp is well-defined
        uniq, idx = np.unique(xs, return_index=True)
        last = np.r_[idx[1:] - 1, len(xs) - 1]
        self.x_ = uniq
        self.y_ = fitted[last]
        return self

    def transform(self, p):
        p = np.asarray(p, float)
        if len(self.x_) == 1:                  # degenerate: constant map
            return np.full_like(p, self.y_[0])
        return np.clip(np.interp(p, self.x_, self.y_), 0.0, 1.0)


class PlattCalibrator:
    """p_cal = sigmoid(A * logit(p_raw) + B), (A,B) by Newton's method."""
    def __init__(self):
        self.A, self.B = 1.0, 0.0

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def fit(self, p_raw, y, iters: int = 50):
        z = self._logit(np.asarray(p_raw, float))
        y = np.asarray(y, float)
        A, B = 1.0, 0.0
        for _ in range(iters):
            f = 1.0 / (1.0 + np.exp(-(A * z + B)))
            g = f * (1 - f)
            # gradient of NLL
            gA = np.sum((f - y) * z); gB = np.sum(f - y)
            # Hessian
            hAA = np.sum(g * z * z) + 1e-9
            hBB = np.sum(g) + 1e-9
            hAB = np.sum(g * z)
            det = hAA * hBB - hAB * hAB
            if abs(det) < 1e-12:
                break
            dA = (hBB * gA - hAB * gB) / det
            dB = (hAA * gB - hAB * gA) / det
            A -= dA; B -= dB
            if abs(dA) + abs(dB) < 1e-8:
                break
        self.A, self.B = float(A), float(B)
        return self

    def transform(self, p):
        z = self._logit(np.asarray(p, float))
        return np.clip(1.0 / (1.0 + np.exp(-(self.A * z + self.B))), 0.0, 1.0)


def make_calibrator(kind: str = "isotonic"):
    kind = (kind or "").lower()
    if kind == "isotonic":
        return IsotonicCalibrator()
    if kind == "platt":
        return PlattCalibrator()
    raise ValueError(f"unknown calibrator '{kind}' (use 'isotonic' or 'platt')")
