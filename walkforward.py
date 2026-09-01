"""Sport-agnostic walk-forward backtest.

The only honest way to backtest a betting model: at each time step, train ONLY on
games that already happened, predict the current step, and never let future data leak
backward. Run this per week (NFL), per game-day (NBA/MLB), etc.

The caller supplies a DataFrame where each row is one prop with:
    period            sortable time bucket (week number, game date, ...)
    <features...>     the model's feature columns
    <target_col>      realized stat (used to train, and to grade the current step)
    line              the prop line offered
    over_odds/under_odds     the American odds we could bet at (the OPEN we act on)
    close_over_odds/close_under_odds   the CLOSING two-way market (for CLV)

and a `model_factory` that returns a fresh, unfitted model exposing
`.fit(X, y)` and `.predict_prob_over(X, lines)`. Returns graded bets ready for
`clv_report`.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..devig import devig_shin, edge
from ..kelly import stake
from .calibration import ece
from ..models.recalibration import make_calibrator


def run_walkforward(df: pd.DataFrame, model_factory, features, target_col, *,
                    min_train_periods: int = 4, bankroll: float = 1000.0,
                    min_edge: float = 0.03, kelly_frac: float = 0.25,
                    max_stake_frac: float = 0.02,
                    calibration_gate: bool = False, max_ece: float = 0.05,
                    calib_min_samples: int = 150, calib_window: int = 1000,
                    recalibrate: "str | None" = None) -> pd.DataFrame:
    """Walk forward period by period, placing +EV bets.

    Calibration gate (optional): a model only earns the right to bet a period once it
    has PROVEN calibrated on recent out-of-sample predictions. We accumulate every
    period's (prob, outcome) as it is predicted -- genuinely out-of-sample when made --
    and, before betting period p, require the trailing-window ECE to be <= max_ece with
    at least calib_min_samples behind it. If not, we skip betting that period (but still
    record its predictions, so calibration can recover). This stops a miscalibrated
    model from firing off phantom edges.

    Recalibration (optional, recalibrate="isotonic"|"platt"): fit a monotone probability
    map on the trailing window of RAW out-of-sample predictions and apply it to the
    current period's probabilities before computing edge and evaluating the gate. This
    lets a well-ranking but miscalibrated model be corrected into one that clears the
    gate, instead of retraining. Ranking (and therefore relative edges) is preserved.

    The returned DataFrame carries `.attrs`: periods_bet, periods_skipped_calibration.
    """
    periods = sorted(df["period"].unique())
    graded = []
    hist_raw: list[float] = []        # RAW model probs (used to FIT the recalibrator)
    hist_final: list[float] = []      # probs actually used (for the gate ECE)
    hist_over: list[int] = []
    n_bet = n_skip = 0

    for i, p in enumerate(periods):
        if i < min_train_periods:
            continue  # need history before we can bet
        train = df[df["period"] < p]
        test = df[df["period"] == p]
        if len(train) < 50 or test.empty:
            continue
        model = model_factory().fit(train[features], train[target_col].values)
        raw_probs = np.asarray(model.predict_prob_over(test, test["line"].values), float)
        outcomes = (test[target_col].values > test["line"].values).astype(int)

        # --- optional recalibration on the trailing RAW window ---
        probs = raw_probs
        if recalibrate and len(hist_raw) >= calib_min_samples:
            cal = make_calibrator(recalibrate).fit(hist_raw[-calib_window:],
                                                   hist_over[-calib_window:])
            probs = cal.transform(raw_probs)

        # --- calibration gate decision (uses only PAST oos final predictions) ---
        may_bet = True
        if calibration_gate:
            if len(hist_final) < calib_min_samples:
                may_bet = False
            else:
                w_p = hist_final[-calib_window:]
                w_o = hist_over[-calib_window:]
                if ece(w_p, w_o) > max_ece:
                    may_bet = False

        if may_bet:
            n_bet += 1
            for (_, row), p_over, _ in zip(test.iterrows(), probs, outcomes):
                fair_over, fair_under = devig_shin(row["over_odds"], row["under_odds"])
                candidates = (
                    ("over", float(p_over), fair_over, row["over_odds"]),
                    ("under", 1.0 - float(p_over), fair_under, row["under_odds"]),
                )
                side, mp, fair, odds = max(candidates, key=lambda c: c[1] - c[2])
                e = edge(mp, fair)
                if e < min_edge:
                    continue
                s = stake(mp, odds, bankroll, kelly_frac, max_stake_frac)
                if s <= 0:
                    continue
                won = (row[target_col] > row["line"]) if side == "over" else (row[target_col] < row["line"])
                graded.append({
                    "period": p, "side": side, "bet_odds": odds,
                    "close_over_odds": row["close_over_odds"],
                    "close_under_odds": row["close_under_odds"],
                    "edge": round(e, 4), "won": int(won), "stake": s,
                })
        elif calibration_gate:
            n_skip += 1

        # record this period's predictions for future gating/recalibration (always)
        hist_raw.extend(raw_probs.tolist())     # raw -> fits next recalibrator
        hist_final.extend(probs.tolist())       # final -> gate ECE
        hist_over.extend(outcomes.tolist())

    out = pd.DataFrame(graded)
    out.attrs["periods_bet"] = n_bet
    out.attrs["periods_skipped_calibration"] = n_skip
    return out


def walkforward_predictions(df: pd.DataFrame, model_factory, features, target_col, *,
                            min_train_periods: int = 5) -> pd.DataFrame:
    """Like run_walkforward but returns EVERY test-row prediction (not just bets), so
    you can measure calibration on the full slate. Columns: period, prob_over, over."""
    periods = sorted(df["period"].unique())
    out = []
    for i, p in enumerate(periods):
        if i < min_train_periods:
            continue
        train = df[df["period"] < p]
        test = df[df["period"] == p]
        if len(train) < 50 or test.empty:
            continue
        model = model_factory().fit(train[features], train[target_col].values)
        probs = model.predict_prob_over(test, test["line"].values)
        over = (test[target_col].values > test["line"].values).astype(int)
        out.append(pd.DataFrame({"period": p, "prob_over": probs, "over": over}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
