"""Market-informed backtest: does anything we know beat the DraftKings line?

Same props, same leakage rules, same bet rules and grading as nfl_backtest_real.py /
mlb_backtest_real.py -- only the model changes (src/models/market_informed.py): it
starts AT the market's devigged probability and is trained on "did the over hit?" over
earlier weeks' real props, so it can only bet where features have beaten the line
before.

Versions (each saves to its own folder so results can be compared):
  v1  original: all past props weighted equally.
  v2  recency weighting: the half-life (none / 365 / 120 days) is chosen on the
      time-ordered training holdout along with regularization, so a league-wide
      over/under lean can fade when it stops holding.
  v1b v1 boosted, UNDER bets only, edge 3-20%, bet at the OPEN price (24h before NFL
      kickoff / 4h before first pitch). Frozen after the under-only analysis.
  v1c identical to v1b but bets the CLOSING line and price (5 min before the start) --
      tests whether public over money pushes lines up late, so unders are better
      bet late. The model is trained on past closing prices too (all known at bet
      time). CLV is meaningless here (you bet the close) -- judge on ROI.

Every version is compared against TWO baselines, out of sample, season by season:
  market       DraftKings' devigged price (the thing to beat)
  market+lean  the market price plus ONE learned over/under shift and nothing else.
               Features only add value if they beat THIS -- otherwise the "edge" is
               just a league-wide under (or over) lean.

    python scripts/market_informed_backtest.py --sport nfl --lines data/lines/nfl_receiving_yards_history.csv --version v2
    python scripts/market_informed_backtest.py --sport mlb --lines data/lines/mlb_strikeouts_history.csv --no-per-start-whiff --version v2

Logs every prop to data/ledger/market_informed/<version>/<sport>_<model>_predictions.csv
(and _bets.csv).
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from src.backtest.datasets import nfl_frame, mlb_frame
from src.backtest.walkforward import run_walkforward
from src.backtest.report import summarize, confidence_report, save
from src.models.market_informed import (MarketInformedModel, NFL_FEATURES, MLB_FEATURES,
                                        add_features, _HAS_LGB)

# half_lives -> model setting; sides / price / models -> betting rule (see docstring)
VERSIONS = {
    "v1":  dict(half_lives=(None,)),
    "v2":  dict(half_lives=(None, 365, 120)),
    "v1b": dict(half_lives=(None,), models=("boosted",), sides=("under",), price="open"),
    "v1c": dict(half_lives=(None,), models=("boosted",), sides=("under",), price="close"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--sport", choices=["nfl", "mlb"], required=True)
ap.add_argument("--lines", required=True)
ap.add_argument("--version", choices=sorted(VERSIONS), default="v1")
ap.add_argument("--test-from", type=int, default=2023, help="NFL: first season with lines")
ap.add_argument("--no-per-start-whiff", action="store_true", help="MLB: fast stats mode")
ap.add_argument("--min-edge", type=float, default=0.03)
ap.add_argument("--max-edge", type=float, default=0.20)
args = ap.parse_args()
cfg = dict(VERSIONS[args.version])
model_cfg = {"half_lives": cfg.pop("half_lives")}
use_models = cfg.pop("models", None)
sides = cfg.pop("sides", ("over", "under"))
price = cfg.pop("price", "open")

if args.sport == "nfl":
    print("Building NFL point-in-time features + joining real lines ...")
    feat, df, lines = nfl_frame(args.lines, range(args.test_from - 1, args.test_from + 4),
                                args.test_from)
    features, target = NFL_FEATURES, "receiving_yards"
    keep = ("game_date", "player", "team", "opponent")
else:
    print("Building MLB as-of features + joining real lines ...")
    feat, df, lines = mlb_frame(args.lines, per_start_whiff=not args.no_per_start_whiff)
    features, target = MLB_FEATURES, "strikeouts"
    keep = ("game_date", "pitcher", "opponent")

if price == "close":
    # bet the CLOSING number: line, odds and the market's fair price all from the
    # snapshot 5 minutes before the start (known at that bet time)
    from src.devig import devig_shin
    df = df.copy()
    df["line"] = df["close_line"]
    df["over_odds"], df["under_odds"] = df["close_over_odds"], df["close_under_odds"]
    df["mkt_fair_over"] = [devig_shin(o, u)[0] for o, u in zip(df["over_odds"], df["under_odds"])]

# deterministic order: ties on the same date broken by player, stable sort -- the
# model's internal holdout is cut by position, so order must not depend on other rows
df = (add_features(df, args.sport)
      .sort_values(["game_date", "player_key"], kind="mergesort").reset_index(drop=True))
print(f"{len(df):,} of {len(lines):,} real lines matched; {df['period'].nunique()} "
      f"walk-forward periods | version {args.version}: {model_cfg}, sides={sides}, "
      f"price={price}\n")

models = {"lean": ([], "logistic"), "logistic": (features, "logistic")}
if _HAS_LGB:
    models["boosted"] = (features, "boosted")
if use_models:   # lean baseline always kept for comparison
    models = {k: v for k, v in models.items() if k == "lean" or k in use_models}

runs, preds = {}, {}
for name, (feats, kind) in models.items():
    runs[name] = run_walkforward(
        df, lambda f=feats, k=kind: MarketInformedModel(f, kind=k, **model_cfg), feats, target,
        min_train_periods=0, min_edge=args.min_edge, max_edge=args.max_edge, keep_cols=keep,
        sides=sides)
    p = runs[name].attrs["predictions"]
    p = p[p["result"] != "push"].copy()
    d = pd.to_datetime(p["game_date"])
    p["season"] = (np.where(d.dt.month <= 2, d.dt.year - 1, d.dt.year)
                   if args.sport == "nfl" else d.dt.year)
    p["y"] = (p["actual"] > p["line"]).astype(int)
    p["p_mkt"] = np.clip(np.where(p["side"] == "over", p["fair_prob"], 1 - p["fair_prob"]),
                         1e-6, 1 - 1e-6)
    p["p_mod"] = np.clip(p["p_over"], 1e-6, 1 - 1e-6)
    preds[name] = p


def _ll(pr, y):
    return -(y * np.log(pr) + (1 - y) * np.log(1 - pr))


def _z(d):
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    return d.mean(), (d.mean() / se if se else np.nan)


lean = preds["lean"].set_index(["game_date", keep[1], "line"])["p_mod"]
lean = lean[~lean.index.duplicated()]

# ---------------- 1) out-of-sample log-loss, overall and by season ----------------
print("=" * 92)
print("OUT-OF-SAMPLE LOG-LOSS IMPROVEMENT (positive = better; z > ~2 = real evidence)")
print("  vs market     : beats DraftKings' price at all?")
print("  vs market+lean: beats a single learned over/under shift? (= player features add value)")
print("=" * 92)
for name, p in preds.items():
    pl = lean.reindex(pd.MultiIndex.from_frame(p[["game_date", keep[1], "line"]])).values
    p["p_lean"] = np.where(np.isnan(pl), p["p_mkt"], pl)
    rows = [("ALL", p)] + [(str(s), x) for s, x in p.groupby("season")]
    print(f"[{name}]")
    for label, x in rows:
        dm, zm = _z(_ll(x["p_mkt"], x["y"]) - _ll(x["p_mod"], x["y"]))
        dl, zl = _z(_ll(x["p_lean"], x["y"]) - _ll(x["p_mod"], x["y"]))
        lean_txt = "" if name == "lean" else f"   vs market+lean {dl:+.5f} (z={zl:+.2f})"
        print(f"   {label:>4}  n={len(x):6,}  vs market {dm:+.5f} (z={zm:+.2f}){lean_txt}")
print()

# ---------------- 2) bets by season and side ----------------
print("=" * 92)
print(f"BETS AT EDGE {args.min_edge:.0%}-{args.max_edge:.0%} BY SEASON (flat units; break-even at -110 = 52.4%)")
print("=" * 92)


def _bets_line(b, label):
    if not len(b):
        return f"   {label:>10}  0 bets"
    w = (b["result"] == "win").mean(); h = 1.96 * np.sqrt(w * (1 - w) / len(b))
    return (f"   {label:>10}  bets {len(b):5,}  win {w:.1%} ({w - h:.1%}-{w + h:.1%})  "
            f"unit ROI {b['unit_profit'].mean():+.3f}  unders {(b['side'] == 'under').mean():.0%}")


for name, p in preds.items():
    b = p[p["decision"] == "bet"]
    print(f"[{name}]")
    print(_bets_line(b, "ALL"))
    for s, x in b.groupby("season"):
        print(_bets_line(x, str(s)))
    for side, x in b.groupby("side"):
        print(_bets_line(x, side))
print()

# ---------------- 3) edge thresholds ----------------
if price == "close":
    print("NOTE: bets are placed AT the close, so CLV / beat-the-close are meaningless here;")
    print("      judge this version on win % and ROI.")
    print()
print("=" * 92)
print("RESULTS BY EDGE THRESHOLD (all seasons, flat units)")
print("=" * 92)
for name, p in preds.items():
    print(f"[{name}]")
    for t in (0.01, 0.02, 0.03, 0.05):
        b = p[(p["edge"] >= t) & (p["edge"] <= args.max_edge) & p["side"].isin(sides)]
        print(_bets_line(b, f"edge>={t:.0%}") + (f"  CLV {b['clv'].mean():+.4f}" if len(b) else ""))
print()

# ---------------- 4) standard summary + logs ----------------
out_dir = f"data/ledger/market_informed/{args.version}"
for name in models:
    summarize(runs[name], f"{name}, quarter Kelly")
    if name != "lean":
        confidence_report(runs[name])
    save(runs[name], f"{out_dir}/{args.sport}_{name}")

# ---------------- 5) what moves the price? (descriptive, all data) ----------------
full = MarketInformedModel(features, kind="logistic", **model_cfg).fit(df, df[target].values)
print("\n" + "=" * 92)
print(f"DESCRIPTIVE all-data logistic fit (in-sample; chosen lambda={full.choice_}, "
      f"half-life={getattr(full, 'half_life_', None)} days)")
print("=" * 92)
coefs = full.coefficients()
if coefs:
    for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
        print(f"   {k:22s} {v:+.4f}   (change in log-odds of OVER per 1 SD)")
else:
    print("   all slopes 0: no regularization level beat the market on the holdout")
