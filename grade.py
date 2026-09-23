"""Settle flagged bets against REAL outcomes and keep a running ledger.

Same-day you flag bets (model line vs posted line). After the games, this pulls the
actual strikeouts and settles each bet: won/lost/push, unit profit at the bet odds, and
CLV vs the closing line. It appends to a persistent ledger and reports the running
win% (with a confidence interval), unit ROI, and average CLV -- the honest scoreboard.

Actuals come from statsapi live (`fetch_actual_strikeouts`) or, offline, from a
game-log fixture (`actuals_from_fixture`) so the pipeline is testable without network.
"""
from __future__ import annotations
import math, os
import pandas as pd
from .devig import devig_shin, american_to_decimal, american_to_implied


# ------------------------------- actuals ----------------------------------- #

def actuals_from_fixture(path: str) -> pd.DataFrame:
    """Real actual strikeouts per (player, game_date) from a bundled game-log CSV."""
    df = pd.read_csv(path, parse_dates=["game_date"])
    return df[["pitcher", "game_date", "strikeouts"]].rename(columns={"pitcher": "player"})


def fetch_actual_strikeouts(player: str, game_date, season: int) -> "int | None":
    """Live: real strikeouts for a pitcher on a date via statsapi. Returns None if not found."""
    from .data.mlb_live import lookup_player_id, fetch_pitcher_gamelog
    ids = lookup_player_id(*reversed(player.split(" ", 1))) if " " in player else lookup_player_id(player)
    if not ids:
        return None
    d = str(pd.to_datetime(game_date).date())
    for sp in fetch_pitcher_gamelog(ids[0], season):
        if sp.get("date") == d:
            return int(sp["stat"].get("strikeOuts", 0))
    return None


# ------------------------------- settling ---------------------------------- #

def settle(bets: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """bets needs: game_date, player, side ('over'/'under'), line, bet_odds,
    close_over_odds, close_under_odds. Joins real strikeouts and grades each bet."""
    b = bets.merge(actuals, on=["player", "game_date"], how="left")
    rows = []
    for _, r in b.iterrows():
        k = r.get("strikeouts")
        if pd.isna(k):
            continue  # game not final / no actual yet
        line = r["line"]
        if k == line:
            won, push = 0, True
        else:
            over_hit = k > line
            won = int(over_hit if r["side"] == "over" else (not over_hit))
            push = False
        dec = american_to_decimal(r["bet_odds"])
        profit = 0.0 if push else ((dec - 1.0) if won else -1.0)
        fo, fu = devig_shin(r["close_over_odds"], r["close_under_odds"])
        clv = (fo if r["side"] == "over" else fu) - american_to_implied(r["bet_odds"])
        rows.append({**r.to_dict(), "actual_K": int(k), "won": won, "push": push,
                     "profit": round(profit, 4), "clv": round(clv, 4)})
    return pd.DataFrame(rows)


def append_ledger(settled: pd.DataFrame, path: str, fresh: bool = False) -> pd.DataFrame:
    """Append newly settled bets to the persistent ledger CSV; returns the full ledger.
    `fresh=True` ignores any existing ledger (used by the demo for a clean scoreboard)."""
    cols = ["game_date", "player", "side", "line", "bet_odds", "actual_K",
            "won", "push", "profit", "clv"]
    new = settled[[c for c in cols if c in settled.columns]]
    if os.path.exists(path) and not fresh:
        full = pd.concat([pd.read_csv(path), new], ignore_index=True)
    else:
        full = new.copy()
    full.to_csv(path, index=False)
    return full


def running_metrics(ledger: pd.DataFrame) -> dict:
    """Running scoreboard: n, win% (+95% CI), unit ROI, avg CLV, beat-close rate."""
    graded = ledger[ledger["push"] == False] if "push" in ledger else ledger
    n = len(graded)
    if n == 0:
        return {"n": 0}
    wr = graded["won"].mean()
    se = math.sqrt(wr * (1 - wr) / n)
    return {
        "n_settled": int(len(ledger)),
        "n_decisions": int(n),
        "win_rate": round(float(wr), 4),
        "win_rate_ci95": (round(float(wr - 1.96 * se), 4), round(float(wr + 1.96 * se), 4)),
        "break_even_-110": 0.524,
        "unit_roi": round(float(graded["profit"].mean()), 4),
        "avg_clv": round(float(graded["clv"].mean()), 4),
        "beat_close_rate": round(float((graded["clv"] > 0).mean()), 4),
    }
