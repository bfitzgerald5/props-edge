"""Offline self-test of the forward-collector (no network, no key).

Feeds a SAMPLE payload in The Odds API's shape through the real parser, appends two
snapshots (morning 'open' + evening 'close' with slightly moved odds), then reduces to
LINES_SCHEMA. Proves the collect -> store -> lines pipeline works; a live run just swaps
the sample for a real API pull. Run: python scripts/demos/demo_collect_selftest.py
"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import src.collect.collect_props as C

# --- SAMPLE payload in The Odds API shape (not real odds) ---
EVENTS = [{"id": "evt1", "commence_time": "2026-08-11T23:05:00Z",
           "home_team": "New York Yankees", "away_team": "Boston Red Sox"}]
def _odds(over_price, under_price):
    return {"bookmakers": [{"key": "draftkings", "markets": [{"key": "pitcher_strikeouts",
        "outcomes": [
            {"description": "Gerrit Cole", "name": "Over",  "point": 6.5, "price": over_price},
            {"description": "Gerrit Cole", "name": "Under", "point": 6.5, "price": under_price},
        ]}]}]}

snap = os.path.join(tempfile.gettempdir(), "selftest_snapshots.csv")
if os.path.exists(snap): os.remove(snap)

# morning capture (open) then evening capture (close moved)
for over, under in [(-115, -105), (-108, -112)]:
    orig = C._get_json
    C._get_json = lambda url, timeout=30, _o=over, _u=under: (EVENTS if url.endswith("/events?apiKey=DEMO")
                                                              else _odds(_o, _u))
    recs = C.fetch_theoddsapi("DEMO", skip_started=False)
    C._get_json = orig
    C.append_snapshots(recs, snap)

print("snapshot history (open + close captures):")
import pandas as pd
print(pd.read_csv(snap).to_string(index=False))

print("\nreduced to LINES_SCHEMA (open line/odds + closing odds for CLV):")
print(C.to_lines_schema(snap).to_string(index=False))
print("\nThis is exactly the table lines.join_lines() feeds to the model + grade step.")
print("Live: set ODDS_API_KEY and run `python -m src.collect.collect_props` daily.")
