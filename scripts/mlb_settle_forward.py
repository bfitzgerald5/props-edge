"""Settle the forward-test logs and keep a permanent track record.

For every prediction/bet you logged with mlb_today_live.py, this fetches the pitcher's
REAL strikeout total (once the game is final) and records the outcome, then appends to
two permanent files that grow over time:

  data/ledger/mlb/forward/forward_predictions.csv  -- every prediction + outcome (for CALIBRATION)
  data/ledger/mlb/forward/forward_bets.csv         -- every bet + outcome, profit, CLV (for ROI/CLV)

Run it any time after games finish (a day later is safe). It skips games that aren't
final yet and re-processes them next run. Safe to run repeatedly -- it de-dupes.

    python scripts/mlb_settle_forward.py
"""
import os, sys, glob, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from src.grade import fetch_actual_strikeouts
from src.devig import american_to_decimal, american_to_implied, devig_shin

LEDGER = "data/ledger/mlb/forward"
PRED_OUT = f"{LEDGER}/forward_predictions.csv"
BET_OUT = f"{LEDGER}/forward_bets.csv"


def _actual_k(player, date_str):
    season = int(date_str[:4])
    return fetch_actual_strikeouts(player, date_str, season)


def _load_existing(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def _key(df):
    return df["date"].astype(str) + "|" + df["player"] + "|" + df["line"].astype(str) + "|" + df["side"]


# ---------------- settle PREDICTIONS (calibration) ----------------
pred_files = sorted(glob.glob(f"{LEDGER}/predictions_*.csv"))
existing_pred = _load_existing(PRED_OUT)
done_pred = set(_key(existing_pred)) if not existing_pred.empty else set()

new_pred = []
for f in pred_files:
    for _, r in pd.read_csv(f).iterrows():
        k = f"{r['date']}|{r['player']}|{r['line']}|{r['side']}"
        if k in done_pred:
            continue
        actual = _actual_k(r["player"], str(r["date"]))
        if actual is None:
            continue  # game not final yet -- try again next run
        over_hit = actual > r["line"]
        hit = int(over_hit if r["side"] == "over" else (not over_hit))
        new_pred.append({**r.to_dict(), "actual_K": int(actual), "hit": hit})

if new_pred:
    allp = pd.concat([existing_pred, pd.DataFrame(new_pred)], ignore_index=True)
    allp.to_csv(PRED_OUT, index=False)
    print(f"predictions: +{len(new_pred)} newly settled  (total {len(allp)}) -> {PRED_OUT}")
else:
    print("predictions: nothing new to settle (games not final, or all done)")

# ---------------- settle BETS (ROI + CLV) ----------------
bet_files = sorted(glob.glob(f"{LEDGER}/pending_*.csv"))
existing_bet = _load_existing(BET_OUT)
done_bet = set(_key(existing_bet)) if not existing_bet.empty else set()

new_bet = []
for f in bet_files:
    dfp = pd.read_csv(f)
    if dfp.empty:
        continue
    for _, r in dfp.iterrows():
        k = f"{r['date']}|{r['player']}|{r['line']}|{r['side']}"
        if k in done_bet:
            continue
        actual = _actual_k(r["player"], str(r["date"]))
        if actual is None:
            continue
        line = r["line"]
        if actual == line:
            won, push, profit = 0, True, 0.0
        else:
            over_hit = actual > line
            won = int(over_hit if r["side"] == "over" else (not over_hit))
            push = False
            dec = american_to_decimal(r["odds"])
            profit = (dec - 1.0) if won else -1.0
        # CLV vs the closing line (here: the odds we logged; with open+close snapshots
        # you'd pass the true close). Uses the devigged fair price of our side.
        fo, fu = devig_shin(r["over_odds"] if "over_odds" in r else r["odds"],
                            r["under_odds"] if "under_odds" in r else r["odds"])
        fair_side = fo if r["side"] == "over" else fu
        clv = round(fair_side - american_to_implied(r["odds"]), 4)
        new_bet.append({**r.to_dict(), "actual_K": int(actual), "won": won,
                        "push": push, "profit": round(profit, 4), "clv": clv})

if new_bet:
    allb = pd.concat([existing_bet, pd.DataFrame(new_bet)], ignore_index=True)
    allb.to_csv(BET_OUT, index=False)
    print(f"bets:        +{len(new_bet)} newly settled  (total {len(allb)}) -> {BET_OUT}")
else:
    print("bets:        nothing new to settle")

# ---------------- scoreboard ----------------
allp = _load_existing(PRED_OUT)
allb = _load_existing(BET_OUT)

print("\n===== FORWARD-TEST TRACK RECORD =====")
if not allp.empty:
    n = len(allp)
    print(f"CALIBRATION sample: {n} settled predictions")
    # simple reliability: bucket model_prob, compare to hit rate
    allp["bucket"] = (allp["model_prob"] * 5).round() / 5
    rel = allp.groupby("bucket").agg(pred=("model_prob", "mean"),
                                     obs=("hit", "mean"), n=("hit", "size"))
    print(rel.round(3).to_string())
else:
    print("CALIBRATION: no settled predictions yet")

if not allb.empty:
    graded = allb[allb["push"] == False]
    if len(graded):
        wr = graded["won"].mean()
        print(f"\nBETS: {len(graded)} decisions | win {wr:.1%} | "
              f"unit ROI {graded['profit'].mean():+.3f} | "
              f"avg CLV {graded['clv'].mean():+.4f} | "
              f"beat close {(graded['clv'] > 0).mean():.1%}")
else:
    print("BETS: no settled bets yet")
    