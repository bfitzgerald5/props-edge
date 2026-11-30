"""NFL LIVE forward test: model vs the REAL receiving-yards lines you collected.

Two models (pick with --model; each writes to its own ledger so they never mix):

  v1b (default)  The final backtested strategy: market-informed LightGBM that starts at
                 DraftKings' devigged price and learns corrections from EVERY past prop
                 with a real line (purchased history + everything you've collected).
                 Bets UNDERS only, edge 3-20%, quarter Kelly capped at 2%.
                 Same model class, features, and bet rules as
                 `market_informed_backtest.py --version v1b` -- frozen, nothing tuned here.
                 Ledger: data/ledger/nfl/forward/v1b/
  s1             The original stats model (projects yards, makes its own line).
                 Ledger: data/ledger/nfl/forward/s1/

Bet-time features come from the same build_features() code the backtest uses (the
upcoming game appended with a blank outcome) -- no train/serve skew. The model is refit
on every run with only completed games, so it is walk-forward by construction.

Weekly routine (Eastern time). The backtest bet ~24h before kickoff, so match that:
    python -m src.collect.collect_props --sport nfl     # Wed/Thu + Sat morning
    python scripts/nfl_today_live.py                    # Thu morning (TNF), Sat (Sun/Mon games)
    python scripts/nfl_settle_forward.py                # Tue/Wed, after nflverse updates

Writes, per run (into the model's ledger folder):
  predictions_<run date>.csv  EVERY prop (calibration needs the ones you didn't bet)
  pending_<run date>.csv      bets that pass the rules, sized with fractional Kelly
"""
import os, sys, argparse, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from src.collect.collect_props import to_lines_schema, SPORTS
from src.data.nfl_live import build_raw, upcoming_rows, canonical_key, _current_season
from src.data.nfl_stats import build_features
from src.devig import devig_shin, edge as edge_fn
from src.kelly import stake

LEDGERS = {"v1b": "data/ledger/nfl/forward/v1b", "s1": "data/ledger/nfl/forward/s1"}
HISTORY = "data/lines/nfl_receiving_yards_history.csv"
FIRST_SEASON = 2022    # v1b: 2022 = feature warm-up, lines start 2023 (same as backtest)
BANKROLL = 1000.0
MIN_EDGE = 0.03        # bet only if edge >= 3%
SANITY_CAP = 0.20      # skip "edges" above 20% -- model likely wrong, not the market
KELLY_FRAC = 0.25
MAX_STAKE_FRAC = 0.02
S1_TRAIN_SEASONS = 3   # s1: full prior seasons of history + the current season to date
SIDES = {"v1b": ("under",), "s1": ("over", "under")}

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=sorted(LEDGERS), default="v1b")
ap.add_argument("--snapshots", default=SPORTS["nfl"][3])
ap.add_argument("--history", default=HISTORY, help="v1b: purchased historical lines")
ap.add_argument("--date", default=None, help="only this ET game date (default: all upcoming)")
args = ap.parse_args()
LEDGER = LEDGERS[args.model]

# ---- 1) REAL lines still to be played (one row per prop: open line + latest odds) ----
if not os.path.exists(args.snapshots):
    raise SystemExit(f"No collected lines at {args.snapshots}. "
                     "Run: python -m src.collect.collect_props --sport nfl")
all_snap = to_lines_schema(args.snapshots)
all_snap = all_snap[all_snap["market"] == "receiving_yards"].copy()
all_snap["game_date"] = pd.to_datetime(all_snap["game_date"])
all_snap["player_key"] = all_snap["player"].map(canonical_key)
today = pd.Timestamp(dt.date.today())
lines = all_snap[all_snap["game_date"] == pd.Timestamp(args.date)] if args.date \
    else all_snap[all_snap["game_date"] >= today]
if lines.empty:
    raise SystemExit("No upcoming receiving-yards props in the snapshot file.")
print(f"model {args.model} | real lines: {len(lines)} props across "
      f"{lines['game_date'].dt.date.nunique()} game date(s)\n")

# ---- 2) history (completed games) + pregame rows for each lined player ----
season = _current_season()
first = FIRST_SEASON if args.model == "v1b" else season - S1_TRAIN_SEASONS
hist = build_raw(range(first, season + 1))
ups, skipped = [], []
for gd, grp in lines.groupby("game_date"):
    u = upcoming_rows(hist, grp["player_key"], gd)
    skipped += u.attrs["skipped"]
    if not u.empty:
        ups.append(u)
if skipped:
    print(f"  skipped {len(skipped)} prop player(s): "
          + "; ".join(f"{k} ({why})" for k, why in skipped[:8])
          + (" ..." if len(skipped) > 8 else ""))
if not ups:
    raise SystemExit("No lined players could be matched to an upcoming game.")
up = pd.concat(ups, ignore_index=True)
up = up[~up["game_id"].isin(hist["game_id"])]  # never re-predict a completed game

feat = build_features(pd.concat([hist, up], ignore_index=True))
feat["game_date"] = pd.to_datetime(feat["game_date"])
train = feat[feat["receiving_yards"].notna()]
live = feat[feat["game_id"].isin(up["game_id"]) & feat["receiving_yards"].isna()]

df = live.merge(lines.drop(columns=["player"]), on=["game_date", "player_key"], how="inner")
if df.empty:
    raise SystemExit("No overlap between lines and pregame feature rows.")
# act on the LATEST captured number + price (what you can bet now); open kept for reference
df["open_line"] = df["line"]
df["line"] = df["close_line"]
df["over_odds"], df["under_odds"] = df["close_over_odds"], df["close_under_odds"]

# ---- 3) fit on completed games only, predict P(over) for every prop ----
if args.model == "v1b":
    from src.backtest.datasets import load_lines, LINE_COLS
    from src.models.market_informed import MarketInformedModel, NFL_FEATURES, add_features
    # every past prop with a real line: purchased history + collected snapshots
    past = [load_lines(args.history, "receiving_yards", canonical_key)] \
        if os.path.exists(args.history) else []
    past.append(all_snap[all_snap["game_date"] < today])
    past = (pd.concat([p[LINE_COLS] for p in past], ignore_index=True)
            .drop_duplicates(["game_date", "player_key"], keep="first"))
    tr = train.merge(past, on=["game_date", "player_key"], how="inner")
    tr["mkt_fair_over"] = [devig_shin(o, u)[0] for o, u in zip(tr["over_odds"], tr["under_odds"])]
    tr = (add_features(tr, "nfl")
          .sort_values(["game_date", "player_key"], kind="mergesort").reset_index(drop=True))
    df["mkt_fair_over"] = [devig_shin(o, u)[0] for o, u in zip(df["over_odds"], df["under_odds"])]
    df = add_features(df, "nfl")
    model = MarketInformedModel(NFL_FEATURES, kind="boosted").fit(tr, tr["receiving_yards"].values)
    df["proj_yds"] = np.nan                       # this model prices the line, no projection
    df["p_over"] = model.predict_prob_over(df)
    print(f"v1b trained on {len(tr):,} past real props "
          f"({tr['game_date'].min().date()} to {tr['game_date'].max().date()}); "
          f"holdout choice: {model.choice_}")
    if model.choice_ == "market":
        print("  -> features did not beat the market on the training holdout: "
              "model = market, no bets this run (that is a valid result)")
    print()
else:
    from src.models.nfl_yards import NFLYardsModel
    model = NFLYardsModel().fit(train, train["receiving_yards"].values)
    df["proj_yds"] = model.predict_mean(df)
    df["p_over"] = model.predict_prob_over(df, df["line"].values)
    print(f"s1 trained on {len(train):,} real player-games "
          f"({train['season'].min()}-{train['season'].max()})\n")

# ---- 4) both logs (same decision rule as the walk-forward backtest) ----
run_date = dt.date.today().isoformat()
pred_rows, bet_rows = [], []
for _, r in df.iterrows():
    po = float(r["p_over"])
    fair_over, fair_under = devig_shin(r["over_odds"], r["under_odds"])
    side, mp, fair, odds = max(
        (("over", po, fair_over, r["over_odds"]),
         ("under", 1.0 - po, fair_under, r["under_odds"])),
        key=lambda c: c[1] - c[2])
    e = edge_fn(mp, fair)
    if side not in SIDES[args.model]:
        decision = "side_excluded"
    elif e < MIN_EDGE:
        decision = "no_edge"
    elif e > SANITY_CAP:
        decision = "over_cap"
    else:
        decision = "bet"
    dollars = stake(mp, odds, BANKROLL, KELLY_FRAC, MAX_STAKE_FRAC) if decision == "bet" else 0.0
    if decision == "bet" and dollars <= 0:
        decision = "zero_stake"
    proj = r["proj_yds"]
    common = {"run_date": run_date, "model": args.model,
              "game_date": r["game_date"].date().isoformat(),
              "week": int(r["week"]), "player": r["player"], "player_key": r["player_key"],
              "team": r["team"], "opponent": r["opponent"], "line": r["line"],
              "open_line": r["open_line"], "side": side,
              "proj_yds": None if pd.isna(proj) else round(float(proj), 1),
              "p_over": round(po, 4), "model_prob": round(mp, 4),
              "fair_prob": round(fair, 4), "edge": round(e, 4), "decision": decision,
              "over_odds": int(r["over_odds"]), "under_odds": int(r["under_odds"])}
    pred_rows.append({**common, "result": ""})
    if decision == "bet":
        bet_rows.append({**common, "odds": int(odds),
                         "stake_pct": round(100.0 * dollars / BANKROLL, 2), "result": ""})

os.makedirs(LEDGER, exist_ok=True)
pred_df, bet_df = pd.DataFrame(pred_rows), pd.DataFrame(bet_rows)
pred_df.to_csv(f"{LEDGER}/predictions_{run_date}.csv", index=False)
bet_df.to_csv(f"{LEDGER}/pending_{run_date}.csv", index=False)

# ---- 5) show ----
print(f"PREDICTION LOG: {len(pred_df)} props -> {LEDGER}/predictions_{run_date}.csv")
print(pred_df["decision"].value_counts().to_string(), "\n")
print(pred_df[["game_date", "player", "team", "line", "side", "model_prob", "fair_prob",
               "edge", "decision"]].sort_values("edge", ascending=False).to_string(index=False))
rule = ("UNDERS only, " if args.model == "v1b" else "") + \
       f"{int(MIN_EDGE*100)}%-{int(SANITY_CAP*100)}% edge"
print(f"\nBET LOG: {len(bet_df)} bets ({rule}) -> {LEDGER}/pending_{run_date}.csv")
if not bet_df.empty:
    print(bet_df[["game_date", "player", "line", "side", "odds", "edge", "stake_pct"]]
          .to_string(index=False))
