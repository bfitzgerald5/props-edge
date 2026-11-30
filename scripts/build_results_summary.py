"""Build the side-by-side results tables for the poster from the saved prediction logs.

Every number is recomputed the same way for every version so they are comparable:
  * bets = props the version actually bet (decision == "bet": edge 3-20%, Kelly stake > 0)
  * win % = wins / (wins + losses); pushes excluded
  * ROI = flat 1-unit stakes at the posted (open) price
  * break-even at -110 odds = 52.4%

Writes CSVs to results/ :
  versions_summary.csv      one row per sport x version (the headline table)
  nfl_roi_by_season.csv     NFL ROI by season for every version
  nfl_same_seasons.csv      NFL versions compared on the SAME seasons (2023-2025)
  side_split.csv            over vs under bets for every version
  calibration.csv           model confidence vs actual hit rate (S1 vs v1)
  market_lean.csv           how often overs actually hit vs what the market priced

    python scripts/build_results_summary.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

OUT = "results"
L = "data/ledger"
# (sport, version label, model, description, predictions log)
RUNS = [
    ("NFL", "S1", "LightGBM stats model", "Model makes its own line from stats, then compares to DraftKings",
     f"{L}/nfl/backtest/ungated_predictions.csv"),
    ("NFL", "v1-logistic", "Market-informed (logistic)", "Starts from DraftKings' price; learns from past props which stats beat the line",
     f"{L}/market_informed/v1/nfl_logistic_predictions.csv"),
    ("NFL", "v1-boosted", "Market-informed (LightGBM)", "Same idea, tree model instead of logistic",
     f"{L}/market_informed/v1/nfl_boosted_predictions.csv"),
    ("NFL", "v2-boosted", "Market-informed (LightGBM) + recency", "Recent weeks weighted more (tried, made it worse)",
     f"{L}/market_informed/v2/nfl_boosted_predictions.csv"),
    ("NFL", "v1b", "Market-informed (LightGBM), unders only", "Only bet unders (the public over-bets overs)",
     f"{L}/market_informed/v1b/nfl_boosted_predictions.csv"),
    ("MLB", "S1", "LightGBM stats model", "Model makes its own line from stats, then compares to DraftKings",
     f"{L}/mlb/backtest/ungated_predictions.csv"),
    ("MLB", "v1-logistic", "Market-informed (logistic)", "Starts from DraftKings' price",
     f"{L}/market_informed/v1/mlb_logistic_predictions.csv"),
    ("MLB", "v1-boosted", "Market-informed (LightGBM)", "Starts from DraftKings' price, tree model",
     f"{L}/market_informed/v1/mlb_boosted_predictions.csv"),
]


def load(sport, path):
    p = pd.read_csv(path)
    p = p[p["result"] != "push"].copy()
    d = pd.to_datetime(p["game_date"])
    p["season"] = (d.dt.year - (d.dt.month <= 2)) if sport == "NFL" else d.dt.year
    p["over_hit"] = (p["actual"] > p["line"]).astype(int)
    return p


def stats(b):
    n = len(b)
    if n == 0:
        return dict(bets=0, win_pct=np.nan, ci_low=np.nan, ci_high=np.nan, roi_pct=np.nan)
    w = (b["result"] == "win").mean()
    h = 1.96 * np.sqrt(w * (1 - w) / n)
    return dict(bets=n, win_pct=round(100 * w, 1), ci_low=round(100 * (w - h), 1),
                ci_high=round(100 * (w + h), 1), roi_pct=round(100 * b["unit_profit"].mean(), 1))


def ece(prob, y, bins=10):
    prob, y = np.asarray(prob), np.asarray(y)
    idx = np.minimum((prob * bins).astype(int), bins - 1)
    return sum(abs(prob[idx == i].mean() - y[idx == i].mean()) * (idx == i).mean()
               for i in range(bins) if (idx == i).any())


os.makedirs(OUT, exist_ok=True)
summary, by_season, same, sides, calib = [], [], [], [], []
for sport, ver, model, desc, path in RUNS:
    if not os.path.exists(path):
        print(f"missing {path} -- skipped"); continue
    p = load(sport, path)
    bets = p[p["decision"] == "bet"]
    seasons = sorted(p["season"].unique())
    summary.append(dict(sport=sport, version=ver, model=model, what_changed=desc,
                        seasons=f"{seasons[0]}-{seasons[-1]}", props_graded=len(p),
                        **stats(bets), unders_pct=round(100 * (bets["side"] == "under").mean(), 0),
                        calibration_error=round(ece(p["p_over"], p["over_hit"]), 3)))
    for s, x in bets.groupby("season"):
        by_season.append(dict(sport=sport, version=ver, season=s, **stats(x)))
    if sport == "NFL":
        same.append(dict(version=ver, **stats(bets[bets["season"] <= 2025])))
    for side, x in bets.groupby("side"):
        sides.append(dict(sport=sport, version=ver, side=side, **stats(x)))
    if ver in ("S1", "v1-boosted"):
        q = p.copy()
        q["bucket"] = pd.cut(q["model_prob"], [0, .5, .55, .6, .65, .7, 1.01], right=False)
        for bk, x in q.groupby("bucket", observed=True):
            calib.append(dict(sport=sport, version=ver, confidence_bucket=str(bk), props=len(x),
                              avg_confidence_pct=round(100 * x["model_prob"].mean(), 1),
                              actual_hit_pct=round(100 * (x["result"] == "win").mean(), 1)))

pd.DataFrame(summary).to_csv(f"{OUT}/versions_summary.csv", index=False)
bs = pd.DataFrame(by_season)
bs.to_csv(f"{OUT}/nfl_roi_by_season.csv", index=False) if bs.empty else \
    bs[bs["sport"] == "NFL"].to_csv(f"{OUT}/nfl_roi_by_season.csv", index=False)
pd.DataFrame(same).to_csv(f"{OUT}/nfl_same_seasons.csv", index=False)
pd.DataFrame(sides).to_csv(f"{OUT}/side_split.csv", index=False)
pd.DataFrame(calib).to_csv(f"{OUT}/calibration.csv", index=False)

# market lean: how often overs hit vs what the market priced (all props, from v1 logs)
lean = []
for sport, path in (("NFL", f"{L}/market_informed/v1/nfl_lean_predictions.csv"),
                    ("MLB", f"{L}/market_informed/v1/mlb_lean_predictions.csv")):
    if os.path.exists(path):
        p = load(sport, path)
        mkt_over = np.where(p["side"] == "over", p["fair_prob"], 1 - p["fair_prob"])
        for s, x in list(p.groupby("season")) + [("ALL", p)]:
            m = mkt_over[p["season"] == s] if s != "ALL" else mkt_over
            lean.append(dict(sport=sport, season=s, props=len(x),
                             market_priced_over_pct=round(100 * m.mean(), 1),
                             overs_actually_hit_pct=round(100 * x["over_hit"].mean(), 1)))
pd.DataFrame(lean).to_csv(f"{OUT}/market_lean.csv", index=False)

pd.set_option("display.width", 200, "display.max_columns", 20)
print("=== versions_summary.csv"); print(pd.DataFrame(summary).drop(columns=["what_changed"]).to_string(index=False))
print("\n=== nfl_roi_by_season.csv (bets | win% | ROI%)")
t = bs[bs["sport"] == "NFL"].assign(cell=lambda d: d["bets"].astype(str) + " | " + d["win_pct"].astype(str) + " | " + d["roi_pct"].map("{:+.1f}".format))
print(t.pivot(index="season", columns="version", values="cell").to_string())
print("\n=== nfl_same_seasons.csv (2023-2025 only)"); print(pd.DataFrame(same).to_string(index=False))
print("\n=== side_split.csv"); print(pd.DataFrame(sides).to_string(index=False))
print("\n=== calibration.csv"); print(pd.DataFrame(calib).to_string(index=False))
print("\n=== market_lean.csv"); print(pd.DataFrame(lean).to_string(index=False))
print(f"\nCSVs written to {OUT}/")
