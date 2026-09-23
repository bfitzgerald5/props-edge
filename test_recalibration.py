import numpy as np
from src.models.recalibration import make_calibrator, IsotonicCalibrator, PlattCalibrator
from src.backtest.calibration import ece


def _miscalibrated(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.uniform(0.05, 0.95, n)
    raw = np.clip(true ** 0.5, 0.01, 0.99)          # overconfident
    y = (rng.uniform(size=n) < true).astype(int)
    return raw, y


def test_isotonic_reduces_ece_and_is_monotone():
    raw, y = _miscalibrated()
    c = IsotonicCalibrator().fit(raw, y)
    cal = c.transform(raw)
    assert ece(cal, y) < ece(raw, y)
    order = np.argsort(raw)
    assert np.all(np.diff(cal[order]) >= -1e-9)     # ranking preserved


def test_platt_reduces_ece():
    raw, y = _miscalibrated()
    c = PlattCalibrator().fit(raw, y)
    assert ece(c.transform(raw), y) < ece(raw, y)


def test_transform_in_unit_interval():
    raw, y = _miscalibrated()
    for kind in ("isotonic", "platt"):
        cal = make_calibrator(kind).fit(raw, y).transform(np.array([0.0, 0.5, 1.0]))
        assert cal.min() >= 0.0 and cal.max() <= 1.0
