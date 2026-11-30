"""The per-start whiff feature is leakage-safe and actually varies per start."""
import numpy as np, pandas as pd
from src.data.mlb_stats import build_features
from src.data.mlb_savant import WHIFF_CODES, SWING_CODES


def _raw(whiff_series):
    n = len(whiff_series)
    return pd.DataFrame({
        "pitcher": ["SP"]*n, "team": [""]*n, "opponent": ["BOS"]*n,
        "game_date": pd.date_range("2024-04-01", periods=n, freq="5D"),
        "batters_faced": [24]*n, "strikeouts": [6]*n, "pitches": [95]*n,
        "whiff_pct": whiff_series, "opp_k_rate":[0.22]*n, "opp_contact_rate":[0.78]*n,
        "park_k_factor":[1.0]*n, "is_home":[1]*n, "days_rest":[5]*n,
    })


def test_per_start_whiff_is_trailing_and_leakage_safe():
    # rising per-start whiff -> the feature should be a trailing (lagged) mean,
    # i.e. NEVER equal to the current start's own whiff (no leakage).
    whiff = [0.20,0.22,0.24,0.26,0.28,0.30,0.32,0.34]
    feat = build_features(_raw(whiff))
    assert feat["whiff_pct"].nunique() > 1                     # it varies per start
    assert feat["whiff_pct"].iloc[-1] < whiff[-1]              # trailing < current (lagged)


def test_season_constant_whiff_stays_constant():
    feat = build_features(_raw([0.31]*8))
    # first start has no PRIOR starts -> league average (point-in-time, no leakage);
    # every later start sees only earlier starts -> the constant 0.31
    assert np.isclose(feat["whiff_pct"].iloc[0], 0.25)
    assert np.allclose(feat["whiff_pct"].iloc[1:], 0.31)       # constant in -> constant out


def test_pitch_code_sets_sane():
    assert WHIFF_CODES <= SWING_CODES and "S" in WHIFF_CODES and "F" in SWING_CODES
