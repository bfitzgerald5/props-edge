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
from ..devig import devig_shin, edge, american_to_decimal, american_to_implied
from ..kelly import stake
from .calibration import ece
from ..models.recalibration import make_calibrator


def run_walkforward(df: pd.DataFrame, model_factory, features, target_col, *,
                    min_train_periods: int = 4, bankroll: float = 1000.0,
                    min_edge: float = 0.03, kelly_frac: float = 0.25,
                    max_stake_frac: float = 0.02,
                    calibration_gate: bool = False, max_ece: float = 0.05,
                    calib_min_samples: int = 150, calib_window: int = 1000,
                    recalibrate: "str | None" = None,
                    train_df: "pd.DataFrame | None" = None,
                    keep_cols=(), max_edge: "float | None" = None,
                    line_grid=None, sides=("over", "under")) -> pd.DataFrame:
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

    train_df (optional): train on THIS frame (rows with period < p) instead of `df`.
    Use it when `df` holds only the rows that have a real line (e.g. purchased history)
    but the model should learn from every past player-game. Must share `period`.

    keep_cols: extra columns of `df` to carry into each graded bet (player, line, ...).

    max_edge (optional): sanity cap -- an "edge" above this is treated as model error
    and NOT bet (decision "over_cap"), same rule as the live scripts.

    line_grid (optional): candidate half-point lines used to find the MODEL'S OWN LINE
    (the number where the model's P(over) crosses 50%). Default: 0.5 .. 3x the largest
    posted line, step 1.

    sides: which sides may be bet. A prop whose best side is excluded is logged with
    decision "side_excluded" (e.g. sides=("under",) for an unders-only strategy).

    Every prop is graded, bet or not. Pushes (result == line) return the stake.

    Returns the BETS (one row each, ready for clv_report). `.attrs` carries:
      periods_bet, periods_skipped_calibration
      predictions -- EVERY prop: model projection, model line, P(over), side picked,
                     model vs fair prob, edge, decision (bet / no_edge / over_cap /
                     gated / zero_stake), stake, actual, result, profit, CLV
    """
    periods = sorted(df["period"].unique())
    graded, log = [], []
    hist_raw: list[float] = []        # RAW model probs (used to FIT the recalibrator)
    hist_final: list[float] = []      # probs actually used (for the gate ECE)
    hist_over: list[int] = []
    n_bet = n_skip = 0
    src = df if train_df is None else train_df

    for i, p in enumerate(periods):
        if i < min_train_periods:
            continue  # need history before we can bet
        train = src[src["period"] < p]          # ONLY games before this period
        test = df[df["period"] == p]
        if len(train) < 50 or test.empty:
            continue
        model = model_factory().fit(train, train[target_col].values)
        raw_probs = np.asarray(model.predict_prob_over(test, test["line"].values), float)
        proj = np.asarray(model.predict_mean(test), float)
        model_line = (model.model_line(test) if hasattr(model, "model_line")
                      else _model_line(model, test, line_grid))
        actual = test[target_col].values.astype(float)
        lines_ = test["line"].values.astype(float)
        outcomes = (actual > lines_).astype(int)

        # --- optional recalibration on the trailing RAW window (past only) ---
        probs = raw_probs
        if recalibrate and len(hist_raw) >= calib_min_samples:
            cal = make_calibrator(recalibrate).fit(hist_raw[-calib_window:],
                                                   hist_over[-calib_window:])
            probs = np.asarray(cal.transform(raw_probs), float)

        # --- calibration gate decision (uses only PAST oos final predictions) ---
        may_bet = True
        if calibration_gate:
            if len(hist_final) < calib_min_samples or \
                    ece(hist_final[-calib_window:], hist_over[-calib_window:]) > max_ece:
                may_bet = False
        n_bet += int(may_bet)
        n_skip += int(calibration_gate and not may_bet)

        for j, (_, row) in enumerate(test.iterrows()):
            p_over = float(probs[j])
            fair_over, fair_under = devig_shin(row["over_odds"], row["under_odds"])
            side, mp, fair, odds = max(
                (("over", p_over, fair_over, row["over_odds"]),
                 ("under", 1.0 - p_over, fair_under, row["under_odds"])),
                key=lambda c: c[1] - c[2])
            e = edge(mp, fair)

            if side not in sides:
                decision = "side_excluded"
            elif not may_bet:
                decision = "gated"
            elif e < min_edge:
                decision = "no_edge"
            elif max_edge is not None and e > max_edge:
                decision = "over_cap"
            else:
                decision = "bet"
            s = stake(mp, odds, bankroll, kelly_frac, max_stake_frac) if decision == "bet" else 0.0
            if decision == "bet" and s <= 0:
                decision = "zero_stake"

            push = bool(actual[j] == lines_[j])
            hit = (actual[j] > lines_[j]) if side == "over" else (actual[j] < lines_[j])
            result = "push" if push else ("win" if hit else "loss")
            unit_profit = 0.0 if push else ((american_to_decimal(odds) - 1.0) if hit else -1.0)
            # CLV vs the close. Same number at the close -> devigged closing prob of our
            # side minus the implied prob we paid. If the NUMBER moved, the closing odds
            # price a different bet: CLV is blank and beat-the-close is directional
            # (over 16.5 that closed 17.5 beat the close).
            close_line = float(row["close_line"]) if "close_line" in row.index else lines_[j]
            if close_line == lines_[j]:
                c_over, c_under = devig_shin(row["close_over_odds"], row["close_under_odds"])
                clv = (c_over if side == "over" else c_under) - american_to_implied(odds)
                beat = clv > 0
            else:
                clv = float("nan")
                beat = (close_line > lines_[j]) if side == "over" else (close_line < lines_[j])
            kept = {c: row[c] for c in keep_cols if c in row.index and c != "line"}

            log.append({"period": p, **kept, "line": lines_[j],
                        "projection": round(float(proj[j]), 2), "model_line": model_line[j],
                        "p_over_raw": round(float(raw_probs[j]), 4), "p_over": round(p_over, 4),
                        "side": side, "odds": odds, "model_prob": round(mp, 4),
                        "fair_prob": round(fair, 4), "edge": round(e, 4),
                        "decision": decision, "stake": s, "actual": actual[j],
                        "result": result, "unit_profit": round(unit_profit, 4),
                        "close_line": close_line, "clv": round(clv, 4),
                        "beat_close": bool(beat)})
            if decision == "bet":
                graded.append({
                    "period": p, **kept, "line": lines_[j], "close_line": close_line,
                    "side": side, "bet_odds": odds,
                    "close_over_odds": row["close_over_odds"],
                    "close_under_odds": row["close_under_odds"],
                    "edge": round(e, 4), "won": int(hit and not push), "push": push,
                    "stake": s, "model_prob": round(mp, 4), "fair_prob": round(fair, 4),
                })

        # record this period's predictions for FUTURE gating/recalibration only
        hist_raw.extend(raw_probs.tolist())
        hist_final.extend(np.asarray(probs, float).tolist())
        hist_over.extend(outcomes.tolist())

    out = pd.DataFrame(graded)
    out.attrs["periods_bet"] = n_bet
    out.attrs["periods_skipped_calibration"] = n_skip
    out.attrs["predictions"] = pd.DataFrame(log)
    return out


def _model_line(model, test: pd.DataFrame, line_grid=None) -> np.ndarray:
    """The model's OWN line per row: the first half-point line where its P(over) drops
    to 50% or below -- the number the model would post itself."""
    if line_grid is None:
        top = float(np.nanmax(test["line"].values)) if len(test) else 10.0
        line_grid = np.arange(0.5, max(3.0 * top, 10.0) + 1.0, 1.0)
    grid = np.asarray(line_grid, float)
    probs = np.column_stack([model.predict_prob_over(test, np.full(len(test), L)) for L in grid])
    below = probs <= 0.5
    idx = below.argmax(axis=1)
    idx[~below.any(axis=1)] = len(grid) - 1
    return grid[idx]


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
        model = model_factory().fit(train, train[target_col].values)
        probs = model.predict_prob_over(test, test["line"].values)
        over = (test[target_col].values > test["line"].values).astype(int)
        out.append(pd.DataFrame({"period": p, "prob_over": probs, "over": over}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
