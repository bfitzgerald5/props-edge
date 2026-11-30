"""Real MLB ingestion from the official MLB Stats API (statsapi.mlb.com).

No API key, no paid subscription -- statsapi is a free public endpoint. This module
was verified live against it. It provides the CORE counting stats a strikeout model
needs (strikeouts, batters faced, pitches, opponent, home/away, date). The truly
ADVANCED metrics (swinging-strike %, whiff%, expected stats) live on Baseball Savant /
Statcast -- see `fetch_statcast_note` for how to add them; without them the model still
runs on the real core stats, it just leans on fewer features.

Usage (on a machine with network):
    ids = lookup_player_id("Cole", "Gerrit")            # -> [543037, ...]
    rows = fetch_pitcher_gamelog(543037, 2024)          # real per-start rows
    raw  = gamelog_to_raw(rows, "Gerrit Cole")          # -> MLB RAW_SCHEMA DataFrame
    from src.data.mlb_stats import build_features
    feat = build_features(raw)                           # ready for the model

LINES SEAM: this returns stats + outcomes only. Your prop LINES (and odds) come from a
separate odds feed and get joined on (game_date, player) before betting/backtesting.
"""
from __future__ import annotations
import json
import urllib.parse
import urllib.request
import pandas as pd

BASE = "https://statsapi.mlb.com/api/v1"

# opponent team-id -> abbreviation (MLB team ids are stable)
_TEAM_ABBR = {
    108: "LAA", 109: "AZ", 110: "BAL", 111: "BOS", 112: "CHC", 113: "CIN", 114: "CLE",
    115: "COL", 116: "DET", 117: "HOU", 118: "KC", 119: "LAD", 120: "WSH", 121: "NYM",
    133: "OAK", 134: "PIT", 135: "SD", 136: "SEA", 137: "SF", 138: "STL", 139: "TB",
    140: "TEX", 141: "TOR", 142: "MIN", 143: "PHI", 144: "ATL", 145: "CWS", 146: "MIA",
    147: "NYY", 158: "MIL",
}


LEAGUE_AVG_K_RATE = 0.226   # 2024 MLB league average (real, from statsapi team hitting)


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "props-edge/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def fetch_team_hitting(season: int) -> "pd.DataFrame":
    """Real per-team hitting totals -> opponent K% / contact% (the matchup factor).

    Returns columns: team, k_rate, contact_rate. This is what makes the opponent
    matchup real: a lineup that whiffs a lot (high k_rate) lifts a pitcher's strikeout
    projection; a contact-heavy lineup drags it down.
    """
    data = _get(f"{BASE}/teams/stats?stats=season&group=hitting&season={season}&sportId=1")
    rows = []
    for sp in data["stats"][0]["splits"]:
        st = sp["stat"]; tid = sp["team"]["id"]
        pa = float(st.get("plateAppearances", 0)) or 1.0
        k = float(st.get("strikeOuts", 0))
        rows.append({"team": _TEAM_ABBR.get(tid, str(tid)),
                     "k_rate": k / pa, "contact_rate": 1.0 - k / pa})
    return pd.DataFrame(rows)


def load_team_hitting(path: str) -> "pd.DataFrame":
    """Load the bundled real team-hitting fixture -> team, k_rate, contact_rate."""
    d = pd.read_csv(path)
    d["k_rate"] = d["strikeouts"] / d["plate_appearances"]
    d["contact_rate"] = 1.0 - d["k_rate"]
    return d[["team", "k_rate", "contact_rate"]]


def attach_opponent(raw: "pd.DataFrame", team_hitting: "pd.DataFrame") -> "pd.DataFrame":
    """Replace placeholder opp_k_rate/opp_contact_rate with REAL values joined by the
    opponent abbreviation. This is the matchup layer.

    NOTE: team_hitting here is SEASON-FINAL, so this is correct for LIVE bets today
    (season-to-date = past) but LEAKS in a backtest of a past date. For backtesting use
    attach_opponent_asof(), which uses only the opponent's games before each bet date.
    """
    m = team_hitting.set_index("team")
    raw = raw.copy()
    raw["opp_k_rate"] = raw["opponent"].map(m["k_rate"]).fillna(LEAGUE_AVG_K_RATE)
    raw["opp_contact_rate"] = raw["opponent"].map(m["contact_rate"]).fillna(1 - LEAGUE_AVG_K_RATE)
    return raw


def fetch_team_hitting_gamelog(season: int) -> "pd.DataFrame":
    """Each team's game-by-game hitting for a season -> columns team, game_date,
    strikeouts, plate_appearances. The raw material for a LEAKAGE-SAFE opponent K%:
    we can sum only the games before any given date. One statsapi call per team.
    """
    frames = []
    for tid, abbr in _TEAM_ABBR.items():
        url = (f"{BASE}/teams/{tid}/stats?stats=gameLog&group=hitting"
               f"&season={season}&sportId=1")
        try:
            data = _get(url)
        except Exception:
            continue
        stats = data.get("stats", [])
        if not stats:
            continue
        for sp in stats[0].get("splits", []):
            st = sp.get("stat", {})
            frames.append({
                "team": abbr,
                "game_date": pd.to_datetime(sp.get("date")),
                "strikeouts": float(st.get("strikeOuts", 0)),
                "plate_appearances": float(st.get("plateAppearances", 0)),
            })
    return pd.DataFrame(frames)


def attach_opponent_asof(raw: "pd.DataFrame", team_gamelog: "pd.DataFrame") -> "pd.DataFrame":
    """LEAKAGE-SAFE opponent K%: for each pitcher start, use the opponent lineup's
    strikeout rate computed ONLY from that team's games strictly BEFORE the start date.

    team_gamelog: from fetch_team_hitting_gamelog(season). Falls back to league average
    for a team with no prior games (e.g. opening series). This is the backtest-correct
    replacement for attach_opponent().
    """
    raw = raw.copy()
    tg = team_gamelog.sort_values(["team", "game_date"]).copy()
    # running totals per team INCLUDING each game; the lookup below only takes games
    # dated strictly BEFORE the start, so a doubleheader's game 1 never leaks into
    # game 2 (it may be this pitcher's own start)
    tg["cum_k"] = tg.groupby("team")["strikeouts"].cumsum()
    tg["cum_pa"] = tg.groupby("team")["plate_appearances"].cumsum()

    def _asof(team: str, date) -> float:
        rows = tg[(tg["team"] == team) & (tg["game_date"] < date)]
        if rows.empty or not (rows["cum_pa"].iloc[-1] > 0):
            return LEAGUE_AVG_K_RATE
        return float(rows["cum_k"].iloc[-1] / rows["cum_pa"].iloc[-1])

    kr = [_asof(t, d) for t, d in zip(raw["opponent"], raw["game_date"])]
    raw["opp_k_rate"] = kr
    raw["opp_contact_rate"] = [1.0 - x for x in kr]
    return raw


def lookup_player_id(last: str, first: str = "") -> list[int]:
    """Resolve MLBAM player id(s) by name via statsapi search."""
    q = urllib.parse.quote(f"{first} {last}".strip())
    data = _get(f"{BASE}/people/search?names={q}")
    return [p["id"] for p in data.get("people", [])]


def fetch_pitcher_gamelog(mlbam_id: int, season: int) -> list[dict]:
    """Real per-start pitching game log for one pitcher & season (list of splits)."""
    url = (f"{BASE}/people/{mlbam_id}/stats"
           f"?stats=gameLog&group=pitching&season={season}")
    data = _get(url)
    stats = data.get("stats", [])
    return stats[0]["splits"] if stats else []


def gamelog_to_raw(splits: list[dict], pitcher_name: str) -> pd.DataFrame:
    """Map statsapi game-log splits -> the MLB RAW_SCHEMA used by build_features.

    Fields statsapi provides directly: strikeouts, batters faced, pitches, opponent,
    home/away, date. Fields it does NOT provide (advanced) are filled with neutral
    placeholders you should replace from Baseball Savant / your own tables:
        swinging_strikes  -> approximated from pitches (replace w/ Statcast whiffs)
        opp_k_rate        -> league-average 0.22
        opp_contact_rate  -> 0.78
        park_k_factor     -> 1.0 (neutral)
    """
    rows = []
    for sp in splits:
        st = sp.get("stat", {})
        opp_id = sp.get("opponent", {}).get("id")
        rows.append({
            "pitcher": pitcher_name,
            "team": "",
            "opponent": _TEAM_ABBR.get(opp_id, str(opp_id)),
            "game_date": pd.to_datetime(sp.get("date")),
            "batters_faced": int(st.get("battersFaced", 0)),
            "games_started": int(st.get("gamesStarted", 0)),   # known pregame (probable SP)
            "strikeouts": int(st.get("strikeOuts", 0)),
            "pitches": int(st.get("numberOfPitches", 0)),
            "whiff_pct": 0.25,                  # league avg -> overwrite via savant.attach_whiff
            "opp_k_rate": 0.22,                 # placeholder -> replace via attach_opponent
            "opp_contact_rate": 0.78,           # placeholder -> replace via attach_opponent
            "park_k_factor": 1.0,               # placeholder -> replace
            "is_home": int(bool(sp.get("isHome"))),
            "days_rest": 5,                      # refine from date diffs downstream
        })
    df = pd.DataFrame(rows).sort_values("game_date")
    df["days_rest"] = df["game_date"].diff().dt.days.fillna(5).clip(0, 12)
    return df.reset_index(drop=True)


def load_fixture(path: str, pitcher_name: str) -> pd.DataFrame:
    """Load a bundled real fixture CSV (offline) into the same RAW_SCHEMA shape."""
    df = pd.read_csv(path, parse_dates=["game_date"])
    df["pitcher"] = pitcher_name
    df["team"] = ""
    df["whiff_pct"] = 0.25   # league avg -> overwrite with real value via savant.attach_whiff
    df["opp_k_rate"] = 0.22
    df["opp_contact_rate"] = 0.78
    df["park_k_factor"] = 1.0
    df["days_rest"] = df["game_date"].diff().dt.days.fillna(5).clip(0, 12)
    return df


def fetch_active_pitchers(season: int, min_starts: int = 5) -> list[dict]:
    """Roster pull: every pitcher with >= min_starts that season (id + name).

    Uses the season pitching leaderboard so you can build a league-wide training set.
    Returns [{"id": mlbam_id, "name": full_name, "gamesStarted": n}, ...].
    """
    url = (f"{BASE}/stats?stats=season&group=pitching&season={season}"
           f"&sportId=1&playerPool=All&limit=2000")
    data = _get(url)
    out = []
    for sp in data["stats"][0]["splits"]:
        gs = int(sp["stat"].get("gamesStarted", 0))
        if gs >= min_starts:
            out.append({"id": sp["player"]["id"], "name": sp["player"]["fullName"],
                        "gamesStarted": gs})
    return out


def build_pitcher_dataset(pitcher_ids, season: int, team_hitting=None,
                          per_start_whiff: bool = True,
                          team_gamelog=None) -> "pd.DataFrame":
    """Loop the roster, fetch each pitcher's real game log, attach the real opponent
    matchup, and concatenate into one training-ready RAW_SCHEMA DataFrame.

    per_start_whiff=True (default): attach each start's OWN real whiff% from statsapi
    play-by-play, so whiff is an as-of-date value (no season-final leakage). build_features
    then trails+shifts it. This is the leakage-safe path for BACKTESTING. Costs one extra
    play-by-play call per start (slower); set False for a quick smoke-test pull.

    team_gamelog (from fetch_team_hitting_gamelog): if given, opponent K% is computed
    AS-OF each start date (leakage-safe, for backtesting). If omitted, falls back to
    season-final team_hitting via attach_opponent (correct for LIVE bets only).
    """
    from .mlb_savant import fetch_pitcher_per_start_whiff, attach_whiff_per_start

    frames = []
    for pid in pitcher_ids:
        splits = fetch_pitcher_gamelog(pid, season)
        if not splits:
            continue
        name = splits[0]["player"]["fullName"]
        raw = gamelog_to_raw(splits, name)
        raw["pitcher_id"] = pid
        if team_gamelog is not None:
            raw = attach_opponent_asof(raw, team_gamelog)     # as-of, no leak (backtest)
        elif team_hitting is not None:
            raw = attach_opponent(raw, team_hitting)          # season-final (live only)
        if per_start_whiff:
            try:
                ps = fetch_pitcher_per_start_whiff(splits, pid)   # real per-start whiff
                raw = attach_whiff_per_start(raw, ps)             # as-of-date, no leak
            except Exception:
                pass  # leave placeholder whiff if PBP unavailable
        frames.append(raw)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_statcast_note() -> str:
    return ("For advanced whiff/expected metrics install pybaseball and pull Statcast: "
            "from pybaseball import statcast_pitcher; then aggregate swinging_strikes "
            "and expected stats per game and merge on (game_date).")