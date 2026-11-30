"""REAL MLB demo -- real pitcher stats + real opponent matchup. No synthetic data.

Reads a real pitcher game log (bundled Cole 2024 fixture; --live for statsapi) AND the
real 2024 team-hitting table, then projects strikeouts with a matchup adjustment: the
pitcher's own recent K rate scaled by how much the OPPONENT lineup strikes out relative
to league average. Shows P(over) per start and a matchup-sensitivity view (same pitcher
vs the leaguest highest- and lowest-strikeout lineups).

Grading real bets still needs real prop LINES (paid feed), joined on (game_date,pitcher).

Offline:  python scripts/demos/demo_mlb_real.py
Live:     python scripts/demos/demo_mlb_real.py --live Cole Gerrit 2024
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np

from src.data.mlb_live import (load_fixture, gamelog_to_raw, fetch_pitcher_gamelog,
                               lookup_player_id, load_team_hitting, attach_opponent,
                               LEAGUE_AVG_K_RATE)
from src.data.mlb_savant import fetch_whiff_live, attach_whiff_live
from src.models.distributions import nb_sf, nb_dispersion_mom

HERE = os.path.dirname(__file__)
FIX = os.path.join(HERE, "..", "..", "data", "fixtures", "cole_2024.csv")
TEAMS = os.path.join(HERE, "..", "..", "data", "fixtures", "mlb_team_hitting_2024.csv")

if len(sys.argv) >= 2 and sys.argv[1] == "--live":
    last, first, season = sys.argv[2], sys.argv[3], int(sys.argv[4])
    pid = lookup_player_id(last, first)[0]; name = f"{first} {last}"
    print(f"LIVE statsapi id {pid} for {name}, {season}")
    raw = gamelog_to_raw(fetch_pitcher_gamelog(pid, season), name)
else:
    season = 2024
    print("OFFLINE: real fixtures (Gerrit Cole 2024 + 2024 team hitting, from statsapi)")
    raw = load_fixture(FIX, "Gerrit Cole")

teams = load_team_hitting(TEAMS)
raw = attach_opponent(raw, teams)          # REAL opponent K% joined by opponent

# REAL whiff% pulled live from Baseball Savant (season-to-date), joined per pitcher.
try:
    whiff = fetch_whiff_live(season)
    raw = attach_whiff_live(raw, whiff)
    print(f"whiff: real Savant season-to-date attached "
          f"(Cole = {raw['whiff_pct'].iloc[0]:.3f}, vs 0.25 league avg)")
except Exception as e:
    print(f"whiff: live pull failed ({e}); leaving league-average placeholder")
    
ks = raw["strikeouts"].to_numpy(float)
bf = raw["batters_faced"].to_numpy(float)
print(f"real starts: {len(raw)} | season mean K = {ks.mean():.2f} | league avg opp K% = {LEAGUE_AVG_K_RATE}")
print("\n  date        opp  oppK%  baseK  adjK   P(o5.5)  actual")
for i in range(3, len(raw)):
    kpb = ks[:i].sum() / bf[:i].sum()               # pitcher's own K per batter faced
    proj_bf = bf[:i].mean()
    base = kpb * proj_bf                             # matchup-neutral projection
    oppk = raw["opp_k_rate"].iloc[i]
    adj = base * (oppk / LEAGUE_AVG_K_RATE)          # <-- OPPONENT MATCHUP adjustment
    r = nb_dispersion_mom(ks[:i], np.full(i, adj))
    p55 = nb_sf(5.5, adj, r)
    print(f"  {raw['game_date'].iloc[i].date()}  {raw['opponent'].iloc[i]:>3}  {oppk:5.3f}  "
          f"{base:5.2f}  {adj:5.2f}   {p55:5.3f}    {int(ks[i])}")

# matchup sensitivity: same pitcher form, best vs worst lineup to face
kpb = ks.sum() / bf.sum(); proj_bf = bf.mean(); base = kpb * proj_bf
hi = teams.loc[teams.k_rate.idxmax()]; lo = teams.loc[teams.k_rate.idxmin()]
print(f"\nMatchup sensitivity (Cole, same form, proj vs different lineups):")
for tm, kr in [(lo.team, lo.k_rate), ("LEAGUE", LEAGUE_AVG_K_RATE), (hi.team, hi.k_rate)]:
    adj = base * (kr / LEAGUE_AVG_K_RATE)
    r = nb_dispersion_mom(ks, np.full(len(ks), adj))
    print(f"  vs {tm:>6} (K%={kr:.3f}): projected K = {adj:4.2f}, P(over 5.5) = {nb_sf(5.5,adj,r):.3f}")
print("\nSame pitcher, different opponent -> different line. That's the matchup driving it.")
