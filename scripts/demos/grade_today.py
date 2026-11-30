"""After the games: settle flagged bets vs REAL strikeouts and update the ledger.

End to end: real features (+ real opponent K% + real whiff) -> train model -> join lines
-> FLAG bets (model line vs posted line) -> SETTLE against actual strikeouts -> append to
the running ledger -> print win% (with CI), unit ROI, and CLV.

Offline (default): actuals come from the real game-log fixture, lines from the example
fixture -> proves the whole settle+ledger loop on real strikeouts. Live: pass your
collected lines and let actuals come from statsapi.

Run: python scripts/demos/grade_today.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pandas as pd

from src.data.mlb_live import load_team_hitting, attach_opponent
from src.data.mlb_savant import load_whiff_fixture, attach_whiff
from src.data.mlb_stats import build_features
from src.data.lines import join_lines
from src.models.mlb_strikeouts import MLBStrikeoutsModel, FEATURES
from src.pipeline import flag_prop_bets
from src.grade import actuals_from_fixture, settle, append_ledger, running_metrics

HERE = os.path.dirname(__file__)
F = lambda p: os.path.join(HERE, "..", "..", "data", "fixtures", p)
LEDGER = os.path.join(HERE, "..", "..", "data", "ledger", "demo", "settled_bets.csv")

# --- real features + real matchup + real whiff ---
raw = pd.read_csv(F("pitchers_2024.csv"), parse_dates=["game_date"])
raw["team"] = ""; raw["park_k_factor"] = 1.0
raw["days_rest"] = raw.groupby("pitcher")["game_date"].diff().dt.days.fillna(5).clip(0,12)
raw = attach_opponent(raw, load_team_hitting(F("mlb_team_hitting_2024.csv")))
raw = attach_whiff(raw, load_whiff_fixture(F("mlb_pitcher_whiff_2024.csv")))
feat = pd.concat([build_features(g.sort_values("game_date")).assign(player=n, game_date=g.sort_values("game_date")["game_date"].values)
                  for n, g in raw.groupby("pitcher")], ignore_index=True)
model = MLBStrikeoutsModel().fit(feat[FEATURES], feat["strikeouts"].values)

# --- join lines + FLAG bets (model line vs posted line) ---
lines = pd.read_csv(F("example_lines_2024.csv"), parse_dates=["game_date"])
fl = join_lines(feat, lines)
bets = flag_prop_bets(fl, model, min_edge=0.06)
print(f"flagged {len(bets)} bets (EXAMPLE placeholder odds)")

# --- SETTLE vs REAL strikeouts (offline: fixture; live: statsapi) ---
actuals = actuals_from_fixture(F("pitchers_2024.csv"))
settled = settle(bets, actuals)
print(f"settled {len(settled)} bets against REAL strikeouts")

ledger = append_ledger(settled, LEDGER, fresh=True)   # fresh scoreboard for the demo

print("\n--- running ledger scoreboard ---")
for k, v in running_metrics(ledger).items():
    print(f"  {k:16s}: {v}")
print("\nsample settled bets (model line vs posted line, graded on real Ks):")
print(settled.head(6)[["game_date","player","side","line","model_line","actual_K","won","profit"]].to_string(index=False))
print("\nWin% here is driven by PLACEHOLDER odds; the grading against real strikeouts is")
print("real. Point --lines at collected real lines and the scoreboard becomes real.")
