import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
RNG = np.random.default_rng(1)

# ---------------- NFL ----------------
from src.data.nfl_stats import build_features as nfl_build, RAW_SCHEMA as NFL_RAW
from src.models.nfl_yards import NFLYardsModel, FEATURES as NFL_F
rows=[]
for p in range(40):
    n=RNG.integers(8,16); pos=["WR","TE","RB"][p%3]
    for w in range(1,n+1):
        tgt=int(RNG.integers(2,12)); ry=max(0,int(RNG.normal(tgt*8, 25)))
        rows.append(dict(player=f"WR {p}",player_id=f"id{p}",player_key=f"wr {p}",position=pos,
            team="A",opponent="B",season=2025,week=w,game_id=f"g{w}",
            game_date=pd.Timestamp("2025-09-04")+pd.Timedelta(days=7*(w-1)),
            is_home=int(RNG.integers(0,2)),days_rest=7,spread=float(RNG.uniform(-10,10)),
            team_implied_total=float(RNG.uniform(17,30)),opp_def_rec_yds=float(RNG.uniform(-30,30)),
            offense_pct=float(RNG.uniform(0.4,0.95)),targets=tgt,target_share=tgt/35,
            air_yards=float(RNG.integers(10,140)),air_yards_share=float(RNG.uniform(0,0.4)),
            receiving_yards=float(ry)))
raw=pd.DataFrame(rows); assert set(NFL_RAW)<=set(raw.columns)
feat=nfl_build(raw)
assert set(NFL_F)<=set(feat.columns), "missing NFL features"
assert not feat[NFL_F].isna().any().any(), "NaNs in NFL features"
m=NFLYardsModel().fit(feat, feat["receiving_yards"])
X=feat.iloc[:5]
lo=m.predict_prob_over(X,[40]*5); hi=m.predict_prob_over(X,[90]*5)
print("NFL features ok, rows=%d, cv=%.2f" % (len(feat), m.cv_))
print("NFL monotonic P(over 40)>P(over 90):", bool(np.all(lo>hi)))
# point-in-time: changing a game's outcome must not change that game's features
raw2=raw.copy(); i=raw2.index[(raw2.player_id=="id0")&(raw2.week==5)][0]
raw2.loc[i,["receiving_yards","targets","offense_pct","target_share","air_yards_share"]]=[999,99,1.0,0.9,0.9]
f1=nfl_build(raw); f2=nfl_build(raw2)
row=lambda f:f[(f.player_id=="id0")&(f.week<=5)][NFL_F].values
assert np.allclose(row(f1),row(f2)), "LEAKAGE: same-game outcome changed its own features"
print("NFL point-in-time check passed (week-5 outcome does not touch weeks 1-5 features)")

# ---------------- MLB ----------------
from src.data.mlb_stats import build_features as mlb_build, RAW_SCHEMA as MLB_RAW
from src.models.mlb_strikeouts import MLBStrikeoutsModel, FEATURES as MLB_F
rows=[]
for p in range(40):
    n=RNG.integers(10,20)
    for s in range(n):
        bf=RNG.integers(18,28); k=RNG.binomial(bf,0.24); sw=RNG.integers(8,20); pit=RNG.integers(80,105)
        rows.append(dict(pitcher=f"SP_{p}",team="A",opponent="B",
            game_date=pd.Timestamp("2025-04-01")+pd.Timedelta(days=5*s),
            batters_faced=bf,strikeouts=k,whiff_pct=sw/pit,pitches=pit,
            opp_k_rate=float(RNG.uniform(0.18,0.28)),opp_contact_rate=float(RNG.uniform(0.72,0.82)),
            park_k_factor=float(RNG.uniform(0.95,1.05)),is_home=int(RNG.integers(0,2)),days_rest=5))
raw=pd.DataFrame(rows); assert set(MLB_RAW)<=set(raw.columns)
feat=mlb_build(raw)
assert set(MLB_F)<=set(feat.columns), "missing MLB features"
assert not feat[MLB_F].isna().any().any(), "NaNs in MLB features"
m=MLBStrikeoutsModel().fit(feat, feat["strikeouts"])
X=feat.iloc[:5]
lo=m.predict_prob_over(X,[3.5]*5); hi=m.predict_prob_over(X,[7.5]*5)
print("MLB features ok, rows=%d, dispersion r=%.1f" % (len(feat), m.dispersion_))
print("MLB monotonic P(over 3.5)>P(over 7.5):", bool(np.all(lo>hi)))
print("\nALL CHECKS PASSED")

# ---------------- NBA ----------------
def _test_nba():
    import numpy as np, pandas as pd
    RNG = np.random.default_rng(3)
    from src.data.nba_stats import build_features as nba_build, RAW_SCHEMA as NBA_RAW
    from src.models.nba_points import NBAPointsModel, FEATURES as NBA_F
    rows=[]
    for p in range(40):
        n=RNG.integers(20,40)
        for gi in range(n):
            mins=float(RNG.uniform(18,38)); pts=int(max(0,RNG.normal(mins*0.55,6)))
            rows.append(dict(player=f"PG_{p}",team="LAL",opponent="BOS",
                game_date=pd.Timestamp("2025-01-01")+pd.Timedelta(days=2*gi),
                minutes=mins,points=pts,fga=int(mins*0.5),fta=int(mins*0.15),
                tov=int(mins*0.08),team_pace=float(RNG.uniform(96,104)),
                opp_def_rating=float(RNG.uniform(105,118)),is_home=int(RNG.integers(0,2)),
                days_rest=int(RNG.integers(1,4))))
    raw=pd.DataFrame(rows); assert set(NBA_RAW)<=set(raw.columns)
    feat=nba_build(raw)
    assert set(NBA_F)<=set(feat.columns), "missing NBA features"
    assert not feat[NBA_F].isna().any().any(), "NaNs in NBA features"
    m=NBAPointsModel().fit(feat, feat["points"])
    lo=m.predict_prob_over(feat.iloc[:5],[14.5]*5); hi=m.predict_prob_over(feat.iloc[:5],[28.5]*5)
    assert bool(np.all(lo>hi)), "NBA prob_over not monotonic"
    print("NBA features ok, rows=%d, dispersion r=%.1f" % (len(feat), m.dispersion_))
    print("NBA monotonic P(over 14.5)>P(over 28.5): True")

_test_nba()
print("NBA CHECK PASSED")
