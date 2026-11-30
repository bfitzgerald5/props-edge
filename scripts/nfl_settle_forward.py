"""Settle the NFL forward-test logs and keep a permanent track record.

The NFL counterpart of settle_forward.py. For every prediction/bet written by
nfl_today_live.py, fetch the player's REAL receiving yards from nflverse once the game
is final, then append to two permanent files:

  data/ledger/nfl/forward/<model>/forward_predictions.csv  every prediction + outcome (CALIBRATION)
  data/ledger/nfl/forward/<model>/forward_bets.csv         every bet + outcome, profit, CLV (ROI/CLV)

CLV is real: the closing number is the LAST pregame snapshot in your collected lines
file (the collector never records after kickoff). If the line moved off your number,
CLV is left blank for that bet rather than comparing two different bets.

Players who didn't play are VOID (stake returned), as at the book. Games that aren't
final -- or that nflverse hasn't published yet (usually the morning after) -- are
retried next run. Safe to run repeatedly; it de-dupes.

    python scripts/nfl_settle_forward.py              # v1b (default)
    python scripts/nfl_settle_forward.py --model s1   # original stats model
"""
import os, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from src.collect.collect_props import to_lines_schema, SPORTS
from src.data.nfl_live import actual_receiving_yards, normalize_name, canonical_key
from src.devig import american_to_decimal, american_to_implied, devig_shin

_ap = argparse.ArgumentParser()
_ap.add_argument("--model", choices=["v1b", "s1"], default="v1b")
LEDGER = {"v1b": "data/ledger/nfl/forward/v1b", "s1": "data/ledger/nfl/forward/s1"}[_ap.parse_args().model]
print(f"ledger: {LEDGER}")
PRED_OUT = f"{LEDGER}/forward_predictions.csv"
BET_OUT = f"{LEDGER}/forward_bets.csv"
SNAP = SPORTS["nfl"][3]


def _load(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def _key(r):
    return f"{r['game_date']}|{r['player_key']}|{r['line']}|{r['side']}"


def _logs(pattern):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(f"{LEDGER}/{pattern}"))
              if os.path.getsize(f) > 2]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # the same prop logged on several runs -> keep the first time you acted on it
    df["_k"] = df.apply(_key, axis=1)
    return df.drop_duplicates("_k", keep="first").drop(columns="_k")


_cache = {}


def _actual(r):
    k = (r["player_key"], r["team"], r["game_date"])
    if k not in _cache:
        _cache[k] = actual_receiving_yards(*k)
    return _cache[k]


closes = pd.DataFrame()
if os.path.exists(SNAP):
    closes = to_lines_schema(SNAP)
    closes = closes[closes["market"] == "receiving_yards"].copy()
    closes["player_key"] = closes["player"].map(canonical_key)
    closes["game_date"] = closes["game_date"].astype(str)
    closes = closes.drop_duplicates(["game_date", "player_key"]).set_index(["game_date", "player_key"])

# ---------------- predictions (calibration) ----------------
existing = _load(PRED_OUT)
done = set(existing.apply(_key, axis=1)) if not existing.empty else set()
new = []
for _, r in _logs("predictions_*.csv").iterrows():
    if _key(r) in done:
        continue
    status, yds = _actual(r)
    if status == "pending":
        continue
    rec = {**r.to_dict(), "status": status, "actual_yds": yds, "hit": None}
    if status == "final":
        over_hit = yds > r["line"]
        rec["hit"] = int(over_hit if r["side"] == "over" else (yds < r["line"]))
    new.append(rec)
if new:
    allp = pd.concat([existing, pd.DataFrame(new)], ignore_index=True)
    allp.to_csv(PRED_OUT, index=False)
    print(f"predictions: +{len(new)} settled (total {len(allp)}) -> {PRED_OUT}")
else:
    print("predictions: nothing new to settle (games not final / not published yet)")

# ---------------- bets (ROI + CLV) ----------------
existing = _load(BET_OUT)
done = set(existing.apply(_key, axis=1)) if not existing.empty else set()
new = []
for _, r in _logs("pending_*.csv").iterrows():
    if _key(r) in done:
        continue
    status, yds = _actual(r)
    if status == "pending":
        continue
    won, push, profit = 0, False, 0.0
    if status == "void" or yds == r["line"]:
        push = True
    else:
        over_hit = yds > r["line"]
        won = int(over_hit if r["side"] == "over" else not over_hit)
        profit = (american_to_decimal(r["odds"]) - 1.0) if won else -1.0
    clv, close_line = None, None
    k = (str(r["game_date"]), r["player_key"])
    if not closes.empty and k in closes.index:
        c = closes.loc[k]
        close_line = c["close_line"]
        if close_line == r["line"]:
            fo, fu = devig_shin(c["close_over_odds"], c["close_under_odds"])
            clv = round((fo if r["side"] == "over" else fu) - american_to_implied(r["odds"]), 4)
    new.append({**r.to_dict(), "status": status, "actual_yds": yds, "won": won,
                "push": push, "profit": round(profit, 4), "close_line": close_line, "clv": clv})
if new:
    allb = pd.concat([existing, pd.DataFrame(new)], ignore_index=True)
    allb.to_csv(BET_OUT, index=False)
    print(f"bets:        +{len(new)} settled (total {len(allb)}) -> {BET_OUT}")
else:
    print("bets:        nothing new to settle")

# ---------------- scoreboard ----------------
allp, allb = _load(PRED_OUT), _load(BET_OUT)
print("\n===== NFL FORWARD-TEST TRACK RECORD =====")
fin = allp[allp["status"] == "final"] if not allp.empty else allp
if len(fin):
    fin = fin.assign(bucket=(fin["model_prob"] * 10).round() / 10)
    print(f"CALIBRATION: {len(fin)} settled predictions")
    print(fin.groupby("bucket").agg(pred=("model_prob", "mean"), obs=("hit", "mean"),
                                    n=("hit", "size")).round(3).to_string())
else:
    print("CALIBRATION: no settled predictions yet")
if not allb.empty:
    g = allb[allb["push"] == False]
    if len(g):
        c = g["clv"].dropna()
        print(f"\nBETS: {len(g)} decisions | win {g['won'].mean():.1%} | unit ROI "
              f"{g['profit'].mean():+.3f} | CLV n={len(c)} avg {c.mean() if len(c) else float('nan'):+.4f} "
              f"| beat close {(c > 0).mean() if len(c) else float('nan'):.1%}")
    print(f"voids/pushes: {int((allb['push'] == True).sum())}")
else:
    print("BETS: no settled bets yet")
