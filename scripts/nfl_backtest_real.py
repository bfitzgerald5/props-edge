"""NFL receiving-yards walk-forward backtest on REAL, leakage-safe data.

The NFL counterpart of scripts/demos/demo_mlb_calibration_real.py, plus the real-lines backtest.

  Data   : nflverse weekly stats + snap counts + schedule (closing spread/total), built
           point-in-time by src/data/nfl_live.py + src/data/nfl_stats.py.
  Method : for every week from --test-from on, train ONLY on games before that week,
           predict that week, never look forward. Retrained every week.

PART A (free, runs today): model quality on honest features.
    * Mean accuracy vs the naive "last-6 average" baseline (the model must beat it).
    * Calibration of P(over) -- Brier / LogLoss / ECE + reliability table -- against a
      PROXY line (trailing average rounded to a half). Same idea as the MLB script.
    Evaluated on prop-like players only (a real role: targets_l6 >= 3, snaps >= 40%).

PART B (when you have lines, --lines CSV in LINES_SCHEMA): the real backtest.
    Joins real posted lines on (game date, player). For every prop, with a model
    trained only on earlier weeks: the model's own line + P(over) -> compared to the
    real line -> side with the larger edge vs the devigged price -> bet rules (edge
    3-20%, fractional Kelly, 2% cap) -> graded on the real result (pushes refunded,
    players who didn't play are absent = void). EVERY prop is logged with its
    confidence, bet or not; ROI, CLV, beat-the-close and the calibration gate follow. Lines come from:
      - src/collect/odds_history.py   (purchased Odds API history)
      - your forward-collected snapshots: data/lines/nfl_receiving_yards_snapshots.csv

    python scripts/nfl_backtest_real.py                         # Part A
    python scripts/nfl_backtest_real.py --lines data/lines/nfl_receiving_yards_history.csv
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from src.data.nfl_live import build_raw, normalize_name, canonical_key, _current_season
from src.data.nfl_stats import build_features
import src.models.nfl_yards as M
from src.backtest.walkforward import run_walkforward
from src.backtest.calibration import brier_score, log_loss, ece, print_reliability
from src.backtest.report import summarize, confidence_report, save
from src.devig import devig_shin

ap = argparse.ArgumentParser()
ap.add_argument("--seasons", type=int, nargs="+",
                default=list(range(2022, _current_season() + 1)))
ap.add_argument("--test-from", type=int, default=2024, help="first season to evaluate")
ap.add_argument("--lines", default=None, help="LINES_SCHEMA csv of real posted lines")
ap.add_argument("--min-edge", type=float, default=0.03)
ap.add_argument("--max-edge", type=float, default=0.20, help="sanity cap, as in live")
ap.add_argument("--skip-part-a", action="store_true", help="go straight to the real-lines backtest")
args = ap.parse_args()

print(f"Building real NFL dataset {args.seasons} (nflverse; cached after first pull)...")
feat = build_features(build_raw(args.seasons))
feat["period"] = feat["season"] * 100 + feat["week"]
feat = feat.sort_values(["game_date", "player_id"]).reset_index(drop=True)
print(f"  {len(feat):,} player-games, {feat['player_id'].nunique():,} players\n")

prop_like = (feat["targets_l6"] >= 3) & (feat["snap_share_l4"] >= 0.40) & (feat["games_prior"] >= 2)
test_periods = sorted(feat.loc[feat["season"] >= args.test_from, "period"].unique())


def walk(factory, rows_mask):
    """Weekly retrain; predict mean + P(over proxy line) for masked rows of each week."""
    out = []
    for p in test_periods:
        train = feat[feat["period"] < p]
        test = feat[(feat["period"] == p) & rows_mask]
        if test.empty:
            continue
        m = factory().fit(train, train["receiving_yards"].values)
        line = np.round(test["rec_yds_l6"].values) + 0.5
        out.append(pd.DataFrame({
            "period": p, "mu": m.predict_mean(test), "naive": test["rec_yds_l6"].values,
            "y": test["receiving_yards"].values, "line": line,
            "prob_over": m.predict_prob_over(test, line),
            "over": (test["receiving_yards"].values > line).astype(int)}))
    return pd.concat(out, ignore_index=True)


# ----------------------------- PART A ------------------------------------- #
if not args.skip_part_a:
    print("=" * 72)
    print(f"PART A  model quality, walk-forward weekly from {args.test_from} "
          f"({len(test_periods)} weeks), prop-like players")
    print("=" * 72)
    configs = [("linear", lambda: M.NFLYardsModel(force_linear=True))]
    if M._HAS_LGB:
        configs.append(("lightgbm", lambda: M.NFLYardsModel()))
    summary = []
    for name, factory in configs:
        pr = walk(factory, prop_like)
        mae, mae_naive = np.abs(pr.mu - pr.y).mean(), np.abs(pr.naive - pr.y).mean()
        summary.append((name, len(pr), mae, mae_naive, brier_score(pr.prob_over, pr.over),
                        log_loss(pr.prob_over, pr.over), ece(pr.prob_over, pr.over)))
        print_reliability(pr.prob_over, pr.over, n_bins=8, label=f"[{name}]")
        print()
    print(f"{'model':>9} {'n':>6} {'MAE':>6} {'naiveMAE':>9} {'Brier':>7} {'LogLoss':>8} {'ECE':>7}")
    for r in summary:
        print(f"{r[0]:>9} {r[1]:6d} {r[2]:6.2f} {r[3]:9.2f} {r[4]:7.4f} {r[5]:8.4f} {r[6]:7.4f}")
    print("\nMAE must beat the naive last-6 average, and ECE should be <= ~0.05, before any")
    print("edge against a real line is worth trusting.\n")

# ----------------------------- PART B ------------------------------------- #
if not args.lines:
    print("PART B skipped: pass --lines <csv> once you have real historical lines")
    print("(src/collect/odds_history.py, or your collected snapshots).")
    sys.exit(0)

lines = pd.read_csv(args.lines)
if "captured_at" in lines.columns:  # raw snapshot file -> reduce to open/close
    from src.collect.collect_props import to_lines_schema
    lines = to_lines_schema(args.lines)
if "market" in lines.columns:
    lines = lines[lines["market"] == "receiving_yards"]
lines = lines.copy()
lines["game_date"] = pd.to_datetime(lines["game_date"])
lines["player_key"] = lines["player"].map(canonical_key)
lines = lines.drop_duplicates(["game_date", "player_key"])
if "close_line" not in lines.columns:
    lines["close_line"] = lines["line"]
moved = lines["close_line"] != lines["line"]

df = feat.merge(lines[["game_date", "player_key", "line", "over_odds", "under_odds",
                       "close_over_odds", "close_under_odds", "close_line"]],
                on=["game_date", "player_key"], how="inner")
df = df[df["season"] >= args.test_from]
print("=" * 72)
print(f"PART B  real-line backtest: {len(lines):,} lines, {len(df):,} matched to stats "
      f"({len(df) / max(len(lines), 1):.0%}); line moved open->close on {moved.mean():.0%}")
print("=" * 72)
if df.empty:
    sys.exit("No lines matched -- check dates (ET) and player names.")

# market vs model on the same props: who is better calibrated?
fair_over = np.array([devig_shin(o, u)[0] for o, u in zip(df["over_odds"], df["under_odds"])])
over = (df["receiving_yards"] > df["line"]).astype(int).values
print(f"market (devigged open) Brier on these props: {brier_score(fair_over, over):.4f}")


def wf(**kw):
    return run_walkforward(df, lambda: M.NFLYardsModel(), M.FEATURES, "receiving_yards",
                           train_df=feat, min_train_periods=0, min_edge=args.min_edge,
                           max_edge=args.max_edge,
                           keep_cols=("game_date", "player", "team", "opponent"), **kw)


runs = {"ungated": wf(),
        "gated": wf(calibration_gate=True, max_ece=0.05),
        "gated_isotonic": wf(calibration_gate=True, max_ece=0.05, recalibrate="isotonic")}
for label, bets in runs.items():
    summarize(bets, label)
confidence_report(runs["ungated"])
for label, bets in runs.items():
    save(bets, f"data/ledger/nfl/backtest/{label}")
print("Judge on CLV first (positive avg_clv, beat_close > 50%), ROI second. Positive ROI")
print("with negative CLV is variance or overfit, not edge.")
