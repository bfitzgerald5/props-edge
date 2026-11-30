"""LIVE pipeline: compare the model against TODAY'S REAL collected lines (no synthetic
line). Reads the props you collected with collect_props.py, pulls each pitcher's live
season-to-date form, runs the model, devigs the real odds, and produces TWO logs:

  1. PREDICTION LOG (data/ledger/mlb/forward/predictions_<date>.csv): EVERY prop, no threshold.
     Calibration needs this -- you must record predictions you would NOT bet, or you
     can't tell whether your ~50% calls are calibrated.
  2. BET LOG (data/ledger/mlb/forward/pending_<date>.csv): only props whose edge clears the bet
     threshold AND is below a sanity cap, sized with fractional Kelly, shown as % of
     bankroll. A >20% edge in an efficient prop market almost always means the MODEL is
     wrong, not the market -- so we skip those rather than bet them.

    # collect today's real lines first:
    #   $env:ODDS_API_KEY="..."; python -m src.collect.collect_props --sport mlb
    python scripts/mlb_today_live.py

Grades accumulate as games settle; run daily to build a real-line track record.
"""
import os, sys, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from src.collect.collect_props import to_lines_schema
from src.data.mlb_live import (lookup_player_id, fetch_pitcher_gamelog, gamelog_to_raw,
                               fetch_team_hitting, attach_opponent)
from src.data.mlb_savant import fetch_whiff_live, attach_whiff_live
from src.data.mlb_stats import build_features
from src.models.mlb_strikeouts import MLBStrikeoutsModel, FEATURES
from src.devig import devig_shin, edge as edge_fn
from src.kelly import stake

SNAP = "data/lines/mlb_strikeout_snapshots.csv"
LEDGER = "data/ledger/mlb/forward"
SEASON = dt.date.today().year
BANKROLL = 1000.0

MIN_EDGE = 0.03        # bet only if edge >= 3%
SANITY_CAP = 0.20      # skip "edges" above 20% -- untrustworthy, model likely wrong
KELLY_FRAC = 0.25
MAX_STAKE_FRAC = 0.02  # never risk more than 2% of bankroll on one bet

# ---- 1) today's REAL lines (one row per prop) ----
if not os.path.exists(SNAP):
    raise SystemExit(f"No collected lines at {SNAP}. Run collect_props.py first.")
lines = to_lines_schema(SNAP)
lines = lines[lines["market"] == "strikeouts"].copy()
if lines.empty:
    raise SystemExit("No strikeout props collected yet -- run collect_props.py on a slate day.")
print(f"real lines: {len(lines)} props collected\n")

# ---- 2) live features for those pitchers (season-to-date = as-of today) ----
teams = fetch_team_hitting(SEASON)
whiff = fetch_whiff_live(SEASON)

raw_frames = []
for name in lines["player"].unique():
    parts = name.split()
    first, last = parts[0], " ".join(parts[1:])
    ids = lookup_player_id(last, first)
    if not ids:
        print(f"  skip {name}: no MLBAM id"); continue
    splits = fetch_pitcher_gamelog(ids[0], SEASON)
    if not splits:
        print(f"  skip {name}: no {SEASON} game log yet"); continue
    raw_frames.append(gamelog_to_raw(splits, name))

if not raw_frames:
    raise SystemExit("No live features could be built for today's pitchers.")
raw = pd.concat(raw_frames, ignore_index=True)
raw = attach_opponent(raw, teams)
raw = attach_whiff_live(raw, whiff)

feat = pd.concat([build_features(g.sort_values("game_date")).assign(player=n)
                  for n, g in raw.groupby("pitcher")], ignore_index=True)
feat = feat.sort_values("game_date").groupby("player", as_index=False).tail(1)

# ---- 3) train on this season's starts, predict P(over) for every prop ----
model = MLBStrikeoutsModel()
train = pd.concat([build_features(g.sort_values("game_date"))
                   for _, g in raw.groupby("pitcher")], ignore_index=True)
model.fit(train[FEATURES], train["strikeouts"].values)

df = lines.merge(feat, on="player", how="inner")
if df.empty:
    raise SystemExit("No overlap between collected lines and live features today.")
p_over = model.predict_prob_over(df, df["line"].values)

# ---- 4) build BOTH logs ----
today = dt.date.today().isoformat()
pred_rows, bet_rows, n_absurd = [], [], 0
for (_, r), po in zip(df.iterrows(), p_over):
    po = float(po)
    fair_over, fair_under = devig_shin(r["over_odds"], r["under_odds"])
    side, mp, fair, odds = max(
        (("over", po, fair_over, r["over_odds"]),
         ("under", 1.0 - po, fair_under, r["under_odds"])),
        key=lambda c: c[1] - c[2])
    e = edge_fn(mp, fair)

    # PREDICTION LOG: always (for calibration)
    pred_rows.append({"date": today, "player": r["player"], "line": r["line"],
                      "side": side, "model_prob": round(mp, 4),
                      "fair_prob": round(fair, 4), "edge": round(e, 4),
                      "over_odds": r["over_odds"], "under_odds": r["under_odds"],
                      "result": ""})

    # BET LOG: only inside the trustworthy edge window
    if e > SANITY_CAP:
        n_absurd += 1
    elif e >= MIN_EDGE:
        dollars = stake(mp, odds, BANKROLL, KELLY_FRAC, MAX_STAKE_FRAC)
        pct = round(100.0 * dollars / BANKROLL, 2)
        bet_rows.append({"date": today, "player": r["player"], "line": r["line"],
                         "side": side, "odds": odds, "model_prob": round(mp, 4),
                         "fair_prob": round(fair, 4), "edge": round(e, 4),
                         "stake_pct": pct, "result": ""})

os.makedirs(LEDGER, exist_ok=True)
pred_df = pd.DataFrame(pred_rows)
bet_df = pd.DataFrame(bet_rows)
pred_df.to_csv(f"{LEDGER}/predictions_{today}.csv", index=False)
bet_df.to_csv(f"{LEDGER}/pending_{today}.csv", index=False)

# ---- 5) show ----
print(f"PREDICTION LOG: {len(pred_df)} props recorded for calibration "
      f"-> {LEDGER}/predictions_{today}.csv\n")
print(pred_df[["player", "line", "side", "model_prob", "fair_prob", "edge"]].to_string(index=False))

print(f"\nBET LOG: {len(bet_df)} bets clear the {int(MIN_EDGE*100)}%-{int(SANITY_CAP*100)}% "
      f"edge window -> {LEDGER}/pending_{today}.csv")
if n_absurd:
    print(f"  ({n_absurd} prop(s) skipped as untrustworthy: edge > {int(SANITY_CAP*100)}%, "
          f"model likely wrong, not the market)")
if not bet_df.empty:
    print()
    print(bet_df[["player", "line", "side", "odds", "edge", "stake_pct"]].to_string(index=False))
    print(f"\nstake_pct = % of bankroll (fractional Kelly, capped at "
          f"{int(MAX_STAKE_FRAC*100)}%). Odds are REAL, devigged.")
else:
    print("  No bets in the trustworthy window today -- a normal, disciplined result.")
    