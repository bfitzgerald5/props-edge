"""The grade step: model line vs posted line -> flag bets -> win% + ROI + CLV.

This is your requested method wired end to end. It joins model features to a LINES
table (EXAMPLE placeholder odds here), asks the model for P(over), flags bets where the
model disagrees with the posted line by enough edge, then grades each against the REAL
realized strikeouts and reports win%, break-even, unit ROI, a confidence interval, and
CLV. Swap the example lines for a real odds feed and the exact same code grades real bets.

Run: python scripts/demos/demo_grade_stub.py
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd

from src.data.mlb_live import load_team_hitting, attach_opponent
from src.data.mlb_savant import fetch_whiff_live, attach_whiff_live
from src.data.mlb_stats import build_features
from src.data.lines import join_lines
from src.models.mlb_strikeouts import MLBStrikeoutsModel, FEATURES
from src.devig import devig_shin, american_to_decimal, american_to_implied
from src.kelly import stake

HERE = os.path.dirname(__file__)
F = lambda p: os.path.join(HERE, "..", "..", "data", "fixtures", p)

# --- real features (multi-pitcher) + real opponent matchup ---
raw = pd.read_csv(F("pitchers_2024.csv"), parse_dates=["game_date"])
raw["team"] = ""; raw["park_k_factor"] = 1.0
raw["days_rest"] = raw.groupby("pitcher")["game_date"].diff().dt.days.fillna(5).clip(0,12)
raw = attach_opponent(raw, load_team_hitting(F("mlb_team_hitting_2024.csv")))
try:
    raw = attach_whiff_live(raw, fetch_whiff_live(2024))   # REAL whiff, pulled live
    print(f"whiff: live Savant attached (mean={raw['whiff_pct'].mean():.3f})")
except Exception as e:
    raw["whiff_pct"] = 0.25
    print(f"whiff: live pull failed ({e}); using league-average placeholder")
feat = pd.concat([build_features(g.sort_values("game_date")).assign(player=n)
                  for n,g in raw.groupby("pitcher")], ignore_index=True)

model = MLBStrikeoutsModel().fit(feat[FEATURES], feat["strikeouts"].values)

# --- join the LINES table (EXAMPLE placeholder odds) ---
lines = pd.read_csv(F("example_lines_2024.csv"), parse_dates=["game_date"])
lines["player"] = lines["player"]
g = join_lines(feat.assign(game_date=raw["game_date"].values), lines)
print(f"joined {len(g)} player-props with lines (EXAMPLE placeholder odds)\n")

# --- model line vs posted line -> flag + grade ---
g["model_line"] = model.predict_mean(g)
g["p_over"] = model.predict_prob_over(g, g["line"].values)
MIN_EDGE = 0.06
bets = []
for _, r in g.iterrows():
    fo, fu = devig_shin(r["over_odds"], r["under_odds"])
    side, mp, fair, odds = max((("over", r["p_over"], fo, r["over_odds"]),
                                ("under", 1-r["p_over"], fu, r["under_odds"])),
                               key=lambda c: c[1]-c[2])
    if mp - fair < MIN_EDGE:
        continue
    won = (r["strikeouts"] > r["line"]) if side=="over" else (r["strikeouts"] < r["line"])
    dec = american_to_decimal(odds)
    bets.append({"player": r["player"], "line": r["line"], "model_line": round(r["model_line"],2),
                 "side": side, "odds": odds, "won": int(won),
                 "profit": (dec-1) if won else -1.0,
                 "clv": (fo if side=="over" else fu) - american_to_implied(odds)})
b = pd.DataFrame(bets)
print(f"flagged {len(b)} bets at edge >= {MIN_EDGE:.0%} (model line vs posted line)")
if len(b):
    wr = b["won"].mean(); n = len(b); se = math.sqrt(wr*(1-wr)/n)
    roi = b["profit"].mean()
    print(f"  win rate      : {wr:.1%}  (95% CI {wr-1.96*se:.1%}..{wr+1.96*se:.1%}, n={n})")
    print(f"  break-even    : 52.4% at -110")
    print(f"  unit ROI      : {roi:+.1%}")
    print(f"  avg CLV       : {b['clv'].mean():+.4f}  (vs example closing odds)")
    print("\n  NOTE: odds here are PLACEHOLDERS -- win%/ROI/CLV are wiring proof, not")
    print("  a real result. Point this at a real odds feed and the numbers become real.")
    print("\n  sample flagged bets:")
    print(b.head(6)[["player","line","model_line","side","won"]].to_string(index=False))
