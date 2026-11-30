"""Leakage + grading tests for the real-lines backtests (offline, a few seconds).

    python tests/test_backtest_leakage.py      (or: pytest tests/test_backtest_leakage.py)

Each test changes something that happens AT or AFTER a game and asserts that nothing
the model knew BEFORE that game moved.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import numpy as np
import pandas as pd

from src.backtest.walkforward import run_walkforward
from src.backtest.clv import clv_report

RNG = np.random.default_rng(7)


# ------------------------------------------------------------------ helpers
class MeanModel:
    """Tiny deterministic model: predicts the training mean of the target, normal tail."""
    def fit(self, X, y):
        self.mu = float(np.mean(y)); self.sd = float(np.std(y)) or 1.0
        return self

    def predict_mean(self, X):
        return np.full(len(X), self.mu)

    def predict_prob_over(self, X, lines):
        z = (np.asarray(lines, float) - self.mu) / self.sd
        return np.array([0.5 * math.erfc(v / math.sqrt(2)) for v in z])


def _props(n_periods=8, per=40):
    rows = []
    for p in range(n_periods):
        for i in range(per):
            rows.append({"period": p, "player": f"P{i}", "y": float(RNG.normal(50, 15)),
                         "line": 49.5, "over_odds": -110, "under_odds": -110,
                         "close_over_odds": -115, "close_under_odds": -105})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tests
def test_walkforward_uses_only_past():
    """Rewriting every outcome from period 5 on must not change any prediction made
    for periods <= 5 (period 5's model is trained on periods 0-4 only)."""
    df = _props()
    a = run_walkforward(df, MeanModel, [], "y", min_train_periods=1, keep_cols=("player",))
    df2 = df.copy()
    df2.loc[df2["period"] >= 5, "y"] = 500.0
    b = run_walkforward(df2, MeanModel, [], "y", min_train_periods=1, keep_cols=("player",))
    pa, pb = a.attrs["predictions"], b.attrs["predictions"]
    cols = ["p_over", "projection", "model_line", "side", "edge", "decision", "stake"]
    early_a = pa[pa["period"] <= 5][cols].reset_index(drop=True)
    early_b = pb[pb["period"] <= 5][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(early_a, early_b)
    # ...while later periods DID change (the test would be vacuous otherwise)
    assert not pa[pa["period"] > 5]["p_over"].equals(pb[pb["period"] > 5]["p_over"])


def test_every_prop_logged_and_graded():
    df = _props()
    bets = run_walkforward(df, MeanModel, [], "y", min_train_periods=1, min_edge=0.0)
    preds = bets.attrs["predictions"]
    assert len(preds) == len(df[df["period"] >= 2])   # period 1 has <50 training rows
    for col in ("projection", "model_line", "p_over", "side", "model_prob", "fair_prob",
                "edge", "decision", "actual", "result", "unit_profit", "clv"):
        assert col in preds.columns, col
    assert set(preds["result"]) <= {"win", "loss", "push"}
    assert (preds["decision"] == "bet").sum() == len(bets)


def test_push_refunded():
    df = _props(n_periods=3, per=60)
    df.loc[df["period"] == 2, "y"] = 49.5          # every prop lands exactly on the line
    bets = run_walkforward(df, MeanModel, [], "y", min_train_periods=1, min_edge=-1.0)
    preds = bets.attrs["predictions"]
    last = preds[preds["period"] == 2]
    assert (last["result"] == "push").all() and (last["unit_profit"] == 0).all()
    r = clv_report(bets[bets["period"] == 2])
    assert r["profit"] == 0 and r["n_push"] == len(bets[bets["period"] == 2])


def test_edge_cap_and_gate():
    df = _props()
    bets = run_walkforward(df, MeanModel, [], "y", min_train_periods=1, min_edge=0.0,
                           max_edge=0.0)
    preds = bets.attrs["predictions"]
    assert len(bets) == 0 or (bets["edge"] <= 0.0).all()
    assert set(preds["decision"]) <= {"no_edge", "over_cap", "bet", "zero_stake"}
    gated = run_walkforward(df, MeanModel, [], "y", min_train_periods=1,
                            calibration_gate=True, calib_min_samples=10_000)
    assert len(gated) == 0 and (gated.attrs["predictions"]["decision"] == "gated").all()


def test_mlb_features_point_in_time():
    from src.data.mlb_stats import build_features
    from src.models.mlb_strikeouts import FEATURES
    rows = []
    for s in range(12):
        rows.append(dict(pitcher="SP", team="A", opponent="B",
                         game_date=pd.Timestamp("2025-04-01") + pd.Timedelta(days=5 * s),
                         batters_faced=24, strikeouts=int(RNG.integers(2, 10)), pitches=95,
                         whiff_pct=0.25, opp_k_rate=0.22, opp_contact_rate=0.78,
                         park_k_factor=1.0, is_home=0, days_rest=5))
    raw = pd.DataFrame(rows)
    raw2 = raw.copy()
    raw2.loc[6, ["strikeouts", "batters_faced", "whiff_pct"]] = [20, 40, 0.9]
    f1, f2 = build_features(raw), build_features(raw2)
    assert np.allclose(f1.loc[:6, FEATURES].values, f2.loc[:6, FEATURES].values)
    assert not np.allclose(f1.loc[7, FEATURES].values, f2.loc[7, FEATURES].values)


def test_mlb_opponent_k_rate_strictly_before_doubleheader():
    from src.data.mlb_live import attach_opponent_asof
    d1, d2 = pd.Timestamp("2025-05-01"), pd.Timestamp("2025-05-02")
    tg = pd.DataFrame({"team": ["NYY"] * 3, "game_date": [d1, d2, d2],
                       "strikeouts": [10.0, 30.0, 30.0], "plate_appearances": [40.0] * 3})
    raw = pd.DataFrame({"opponent": ["NYY"], "game_date": [d2]})
    out = attach_opponent_asof(raw, tg)
    # only the May-1 game counts for a May-2 start (either half of the doubleheader)
    assert abs(out["opp_k_rate"].iloc[0] - 10 / 40) < 1e-12


def test_nfl_features_point_in_time():
    from src.data.nfl_stats import build_features
    from src.models.nfl_yards import FEATURES
    rows = []
    for w in range(1, 11):
        rows.append(dict(player="WR", player_id="id", player_key="wr", position="WR",
                         team="A", opponent="B", season=2025, week=w, game_id=f"g{w}",
                         game_date=pd.Timestamp("2025-09-04") + pd.Timedelta(days=7 * (w - 1)),
                         is_home=1, days_rest=7, spread=-3.0, team_implied_total=24.0,
                         opp_def_rec_yds=0.0, offense_pct=0.8, targets=7, target_share=0.2,
                         air_yards=80.0, air_yards_share=0.25,
                         receiving_yards=float(RNG.integers(20, 110))))
    raw = pd.DataFrame(rows)
    raw2 = raw.copy()
    raw2.loc[5, ["receiving_yards", "targets", "offense_pct", "target_share",
                 "air_yards_share"]] = [300, 20, 1.0, 0.6, 0.7]
    f1, f2 = build_features(raw), build_features(raw2)
    assert np.allclose(f1.loc[:5, FEATURES].values, f2.loc[:5, FEATURES].values)
    assert not np.allclose(f1.loc[6, FEATURES].values, f2.loc[6, FEATURES].values)


def _mi_frame(n=3000, signal=0.0, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    mkt = np.clip(rng.uniform(0.4, 0.6, n), 0.01, 0.99)
    p_true = 1 / (1 + np.exp(-(np.log(mkt / (1 - mkt)) + signal * x)))
    over = rng.random(n) < p_true
    return pd.DataFrame({"game_date": pd.date_range("2024-01-01", periods=n, freq="h"),
                         "line": 50.5, "mkt_fair_over": mkt, "x": x,
                         "y": np.where(over, 60.0, 40.0)})


def test_market_informed_stays_at_market_on_noise():
    from src.models.market_informed import MarketInformedModel
    df = _mi_frame(signal=0.0)
    m = MarketInformedModel(["x"]).fit(df, df["y"].values)
    p = m.predict_prob_over(df)
    assert np.max(np.abs(p - df["mkt_fair_over"].values)) < 0.03


def test_market_informed_finds_real_signal():
    from src.models.market_informed import MarketInformedModel
    df = _mi_frame(signal=0.8)
    m = MarketInformedModel(["x"]).fit(df, df["y"].values)
    assert m.choice_ != "market" and m.coefficients()["x"] > 0.3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("\nALL LEAKAGE / GRADING TESTS PASSED")
