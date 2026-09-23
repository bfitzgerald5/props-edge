"""Baseball Savant / Statcast advanced-metrics layer for the strikeout model.

statsapi (mlb_live.py) gives the core counting stats. Savant adds the ADVANCED signals
that actually predict strikeouts better than raw K totals do:
  - swinging_strike_pct / whiff_pct : how often batters miss (leading indicator of Ks)
  - csw_pct (called+swinging strike %): a stable skill metric
  - put_away_pct : rate of finishing 2-strike counts
  - xwoba / k_pct  : expected quality + strikeout rate
Layer these onto the per-start rows so the model leans on skill, not just recent luck.

Needs `pip install pybaseball` (Statcast via Baseball Savant) + network. Savant is
pitch-level; we aggregate to one row per start and merge on (pitcher, game_date).

NOTE: run this on a machine with network. It is code-complete but was not executed in
the build sandbox.
"""
from __future__ import annotations
import io
import urllib.request
import pandas as pd

BASE_STATSAPI = "https://statsapi.mlb.com/api/v1"   # for per-start play-by-play whiff

# Baseball Savant custom leaderboard CSV (verified reachable). Season whiff% per pitcher.
_WHIFF_URL = ("https://baseballsavant.mlb.com/leaderboard/custom?year={year}&type=pitcher"
              "&filter=&min={min_pa}&selections=pa,k_percent,whiff_percent"
              "&sort=whiff_percent&sortDir=desc&csv=true")


def fetch_whiff_leaderboard(year: int, min_pa: int = 50) -> pd.DataFrame:
    """REAL season whiff% per pitcher from Baseball Savant -> columns player, player_id,
    whiff_pct (fraction). This is the skill metric that replaces the swing-strike proxy."""
    req = urllib.request.Request(_WHIFF_URL.format(year=year, min_pa=min_pa),
                                 headers={"User-Agent": "props-edge/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        df = pd.read_csv(io.BytesIO(r.read()))
    name = df.columns[0]  # "last_name, first_name"
    out = pd.DataFrame({
        "player": df[name].apply(lambda s: " ".join([p.strip() for p in str(s).split(",")][::-1])),
        "player_id": df["player_id"],
        "whiff_pct": df["whiff_percent"] / 100.0,
    })
    return out


def fetch_whiff_live(season: "int | None" = None, min_pa: int = 20) -> pd.DataFrame:
    """LIVE season-to-date whiff% per pitcher, fetched fresh every run (no CSV).

    Baseball Savant's leaderboard for the CURRENT year returns season-TO-DATE numbers,
    so calling this each day naturally reflects only games played so far -- exactly what a
    daily live system needs. Defaults to the current calendar year. Lower min_pa (20) so
    pitchers with few starts early in the season are still included.

    Returns columns: player, player_id, whiff_pct (fraction). Attach with
    attach_whiff_live() (by id, robust to name spelling).
    """
    import datetime as _dt
    yr = season or _dt.date.today().year
    return fetch_whiff_leaderboard(yr, min_pa=min_pa)


def attach_whiff_live(raw: pd.DataFrame, whiff: pd.DataFrame,
                      league_avg: float = 0.25) -> pd.DataFrame:
    """Attach season-to-date whiff to RAW rows by MLBAM player_id when available (more
    reliable than name), else by name. Unmatched pitchers fall back to league average.
    build_features then turns this into a leakage-safe trailing whiff feature."""
    raw = raw.copy()
    w = whiff.drop_duplicates("player_id") if "player_id" in whiff.columns else whiff
    wn = whiff.drop_duplicates("player")
    if "pitcher_id" in raw.columns and "player_id" in w.columns:
        m = w.set_index("player_id")["whiff_pct"]
        raw["whiff_pct"] = raw["pitcher_id"].map(m)
        # name fallback for any id miss
        mn = wn.set_index("player")["whiff_pct"]
        raw["whiff_pct"] = raw["whiff_pct"].fillna(raw["pitcher"].map(mn))
    else:
        mn = wn.set_index("player")["whiff_pct"]
        raw["whiff_pct"] = raw["pitcher"].map(mn)
    raw["whiff_pct"] = raw["whiff_pct"].fillna(league_avg)
    return raw


def load_whiff_fixture(path: str) -> pd.DataFrame:
    """Load a bundled real whiff fixture -> player, player_id, whiff_pct (fraction)."""
    return pd.read_csv(path)


def attach_whiff(raw: pd.DataFrame, whiff: pd.DataFrame, league_avg: float = 0.25) -> pd.DataFrame:
    """Add/overwrite the SEASON whiff_pct column on RAW rows, joined by pitcher name."""
    m = whiff.set_index("player")["whiff_pct"]
    raw = raw.copy()
    raw["whiff_pct"] = raw["pitcher"].map(m).fillna(league_avg)
    return raw


# --------------------------------------------------------------------------- #
# PER-START whiff (pitch-level). Two real, free/reachable methods.
# statsapi pitch call codes:
#   S=swinging strike, W=swinging strike (blocked), T=foul tip, M=missed bunt  -> WHIFF
#   plus F=foul, X/D/E=in play (out/no-out/run), L=foul bunt                   -> SWING
# whiff% = whiffs / swings (Baseball Savant definition).
# --------------------------------------------------------------------------- #
WHIFF_CODES = {"S", "W", "T", "M"}
SWING_CODES = WHIFF_CODES | {"F", "X", "D", "E", "L"}


def per_start_whiff_from_playbyplay(game_pk: int, pitcher_id: int) -> dict:
    """REAL per-start whiff for one pitcher in one game, from statsapi play-by-play
    (free, no key). Returns {pitches, swings, whiffs, whiff_pct}."""
    import urllib.request, json
    url = f"{BASE_STATSAPI}/game/{game_pk}/playByPlay"
    req = urllib.request.Request(url, headers={"User-Agent": "props-edge/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode())
    pitches = swings = whiffs = 0
    for p in data.get("allPlays", []):
        if p.get("matchup", {}).get("pitcher", {}).get("id") != pitcher_id:
            continue
        for ev in p.get("playEvents", []):
            if not ev.get("isPitch"):
                continue
            c = ev.get("details", {}).get("call", {}).get("code", "")
            pitches += 1
            if c in SWING_CODES: swings += 1
            if c in WHIFF_CODES: whiffs += 1
    return {"pitches": pitches, "swings": swings, "whiffs": whiffs,
            "whiff_pct": whiffs / swings if swings else float("nan")}


def fetch_pitcher_per_start_whiff(splits: list, pitcher_id: int) -> pd.DataFrame:
    """Loop a pitcher's game-log splits (each carries game.gamePk + date) and compute
    REAL per-start whiff% for every start. Returns [game_date, whiff_pct].
    Runs on a networked machine; one statsapi call per start."""
    rows = []
    for sp in splits:
        gpk = sp.get("game", {}).get("gamePk")
        if gpk is None:
            continue
        w = per_start_whiff_from_playbyplay(gpk, pitcher_id)
        rows.append({"game_date": pd.to_datetime(sp.get("date")), "whiff_pct": w["whiff_pct"]})
    return pd.DataFrame(rows)


def fetch_pitcher_statcast_per_start(mlbam_id: int, start_date: str, end_date: str) -> pd.DataFrame:
    """Alternative per-start whiff from Statcast via pybaseball (richer, needs the pkg).
    Returns [game_date, whiff_pct, csw_pct]. See fetch_pitcher_statcast above for detail."""
    adv = fetch_pitcher_statcast(mlbam_id, start_date, end_date)
    return adv.rename(columns={})[["game_date", "whiff_pct", "csw_pct"]]


def attach_whiff_per_start(raw: pd.DataFrame, per_start: pd.DataFrame,
                           season_whiff: "pd.DataFrame | None" = None,
                           league_avg: float = 0.25) -> pd.DataFrame:
    """Overwrite whiff_pct with REAL per-start values joined on (pitcher, game_date).
    Missing starts fall back to the pitcher's season whiff, then league average.
    build_features then turns this into a leakage-safe trailing whiff feature."""
    raw = raw.copy()
    ps = per_start.copy()
    if "pitcher" in ps.columns:
        raw = raw.merge(ps[["pitcher", "game_date", "whiff_pct"]], on=["pitcher", "game_date"],
                        how="left", suffixes=("", "_ps"))
    else:
        raw = raw.merge(ps[["game_date", "whiff_pct"]], on="game_date",
                        how="left", suffixes=("", "_ps"))
    raw["whiff_pct"] = raw.pop("whiff_pct_ps") if "whiff_pct_ps" in raw else raw["whiff_pct"]
    if season_whiff is not None:
        m = season_whiff.set_index("player")["whiff_pct"]
        raw["whiff_pct"] = raw["whiff_pct"].fillna(raw["pitcher"].map(m))
    raw["whiff_pct"] = raw["whiff_pct"].fillna(league_avg)
    return raw

# descriptions that count as a swing and as a whiff (Statcast `description` field)
_SWING = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play"}
_WHIFF = {"swinging_strike", "swinging_strike_blocked", "foul_tip"}
_CALLED_OR_SWSTR = _WHIFF | {"called_strike"}


def fetch_pitcher_statcast(mlbam_id: int, start_date: str, end_date: str) -> pd.DataFrame:
    """Per-start advanced metrics from Statcast for one pitcher.

    Returns columns: game_date, swinging_strikes, whiff_pct, csw_pct, pitches.
    Merge these onto the mlb_live RAW_SCHEMA rows to replace the swinging_strikes
    approximation and add whiff/CSW features.
    """
    from pybaseball import statcast_pitcher
    sc = statcast_pitcher(start_date, end_date, mlbam_id)
    if sc is None or sc.empty:
        return pd.DataFrame(columns=["game_date", "swinging_strikes", "whiff_pct", "csw_pct", "pitches"])
    sc = sc.copy()
    sc["game_date"] = pd.to_datetime(sc["game_date"])
    sc["is_swing"] = sc["description"].isin(_SWING)
    sc["is_whiff"] = sc["description"].isin(_WHIFF)
    sc["is_csw"] = sc["description"].isin(_CALLED_OR_SWSTR)

    g = sc.groupby("game_date")
    out = g.agg(
        pitches=("description", "size"),
        swings=("is_swing", "sum"),
        swinging_strikes=("is_whiff", "sum"),
        csw=("is_csw", "sum"),
    ).reset_index()
    out["whiff_pct"] = out["swinging_strikes"] / out["swings"].clip(lower=1)
    out["csw_pct"] = out["csw"] / out["pitches"].clip(lower=1)
    return out[["game_date", "swinging_strikes", "whiff_pct", "csw_pct", "pitches"]]


def merge_advanced(raw: pd.DataFrame, adv: pd.DataFrame) -> pd.DataFrame:
    """Overlay real Statcast advanced metrics onto the statsapi RAW_SCHEMA rows.
    Replaces the approximated swinging_strikes and adds whiff_pct / csw_pct columns
    (extend models.mlb_strikeouts.FEATURES to use them once populated)."""
    adv = adv.rename(columns={"pitches": "pitches_sc"})
    m = raw.merge(adv, on="game_date", how="left", suffixes=("", "_sc"))
    if "swinging_strikes_sc" in m:
        m["swinging_strikes"] = m["swinging_strikes_sc"].fillna(m["swinging_strikes"])
        m = m.drop(columns=[c for c in ["swinging_strikes_sc", "pitches_sc"] if c in m])
    return m