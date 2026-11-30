"""Pull PURCHASED historical prop lines from The Odds API -> LINES_SCHEMA csv.

Sports / markets (same as the live collector, src/collect/collect_props.SPORTS):
    nfl : player_reception_yds -> receiving_yards
    mlb : pitcher_strikeouts   -> strikeouts

    python -m src.collect.odds_history --sport nfl --seasons 2023 2024 2025 --dry-run
    python -m src.collect.odds_history --sport nfl --seasons 2024 --weeks 1      # cheap test
    python -m src.collect.odds_history --sport mlb --seasons 2025 --dry-run
    python -m src.collect.odds_history --sport mlb --seasons 2025 --start 2025-04-01 --end 2025-04-03

Output feeds the real-lines backtests directly:
    python scripts/nfl_backtest_real.py --lines data/lines/nfl_receiving_yards_history.csv
    python scripts/mlb_backtest_real.py --lines data/lines/mlb_strikeouts_history.csv

For every game it takes TWO snapshots so CLV is real:
    open  = --open-hours before first pitch / kickoff  (the number you would have bet)
    close = --close-minutes before                      (the closing line)
Defaults: NFL opens 24h out (props go up midweek); MLB 4h out (strikeout props are
mostly posted the day of the game). A prop with no 'open' snapshot uses the close for
both (CLV 0 for that row).

Game times come from the official schedule (nflverse for NFL, statsapi for MLB), so we
query exactly the right moments. Games are processed one SLATE at a time (an NFL week,
or an MLB date) with one historical event listing per slate.

Needs a paid Odds API plan with historical access (key in ODDS_API_KEY). Historical
calls cost more credits than live ones -- run --dry-run first and check the call count
against your plan. Resumable: events already in the output file are skipped.
"""
from __future__ import annotations
import argparse, csv, json, os, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

from .collect_props import parse_event_props, local_game_date, SPORTS

HIST = "https://api.the-odds-api.com/v4/historical/sports/{sport_key}"
DEFAULTS = {  # sport -> (default open hours, output csv)
    "nfl": (24.0, "data/lines/nfl_receiving_yards_history.csv"),
    "mlb": (4.0, "data/lines/mlb_strikeouts_history.csv"),
}
OUT_COLS = ["game_date", "player", "market", "book", "line", "over_odds", "under_odds",
            "close_line", "close_over_odds", "close_under_odds", "event_id",
            "open_snapshot", "close_snapshot"]


def _get(url: str, retries: int = 4) -> dict:
    """GET JSON. Retries rate limits (429), server errors (5xx) and network blips with
    backoff; any other HTTP error (e.g. 404) is raised to the caller."""
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "props-edge/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if (e.code == 429 or e.code >= 500) and attempt < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries:
                time.sleep(2 ** attempt * 2)
                continue
            raise


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------ schedules ---------------------------------- #

def nfl_games(seasons, weeks=None) -> pd.DataFrame:
    """Completed NFL games: slate (season-week) + kickoff UTC (gametime is ET)."""
    from ..data.nfl_live import fetch_games
    g = fetch_games()
    g = g[g["season"].isin(seasons) & g["result"].notna()].copy()
    if weeks:
        g = g[g["week"].isin(weeks)]
    et = pd.to_datetime(g["gameday"].dt.strftime("%Y-%m-%d") + " " + g["gametime"])
    try:
        g["kickoff"] = et.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    except Exception:  # no tz database: ET is UTC-4 for most of the season
        g["kickoff"] = (et + pd.Timedelta(hours=4)).dt.tz_localize("UTC")
    g["slate"] = g["season"].astype(str) + " wk" + g["week"].astype(str).str.zfill(2)
    return g[["slate", "kickoff"]].sort_values("kickoff")


def mlb_games(seasons, start=None, end=None) -> pd.DataFrame:
    """Completed MLB regular-season games: slate (official date) + first pitch UTC."""
    rows = []
    for s in seasons:
        url = f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&season={s}&gameType=R"
        for d in _get(url).get("dates", []):
            for g in d.get("games", []):
                if g.get("status", {}).get("detailedState") != "Final":
                    continue
                rows.append({"slate": g["officialDate"],
                             "kickoff": pd.Timestamp(g["gameDate"])})
    df = pd.DataFrame(rows)
    if start:
        df = df[df["slate"] >= start]
    if end:
        df = df[df["slate"] <= end]
    return df.sort_values("kickoff")


# ------------------------------ API calls ---------------------------------- #

def slate_events(api_key, sport_key, at: datetime, frm: datetime, to: datetime) -> list[dict]:
    """Events listed at snapshot time `at` with first pitch / kickoff in [frm, to]."""
    q = urllib.parse.urlencode({"apiKey": api_key, "date": _iso(at),
                                "commenceTimeFrom": _iso(frm), "commenceTimeTo": _iso(to)})
    return _get(f"{HIST.format(sport_key=sport_key)}/events?{q}").get("data", [])


def event_props(api_key, sport_key, market, event_id, at: datetime, book, region):
    q = urllib.parse.urlencode({"apiKey": api_key, "date": _iso(at), "regions": region,
                                "markets": market, "oddsFormat": "american",
                                "bookmakers": book})
    try:
        js = _get(f"{HIST.format(sport_key=sport_key)}/events/{event_id}/odds?{q}")
    except urllib.error.HTTPError as e:
        if e.code in (404, 422):
            # event not in the feed at that moment: postponed / rescheduled / pulled
            # (MLB rainouts), or a snapshot time the API can't serve -> no props
            return None, {}
        raise
    return js.get("timestamp"), js.get("data") or {}


# --------------------------------- main ------------------------------------ #

def main():
    ap = argparse.ArgumentParser(description="Fetch purchased historical prop lines")
    ap.add_argument("--sport", choices=sorted(DEFAULTS), required=True)
    ap.add_argument("--seasons", type=int, nargs="+", required=True)
    ap.add_argument("--weeks", type=int, nargs="+", default=None, help="NFL: only these weeks")
    ap.add_argument("--start", default=None, help="MLB: first date YYYY-MM-DD")
    ap.add_argument("--end", default=None, help="MLB: last date YYYY-MM-DD")
    ap.add_argument("--out", default=None)
    ap.add_argument("--book", default="draftkings")
    ap.add_argument("--region", default="us")
    ap.add_argument("--open-hours", type=float, default=None)
    ap.add_argument("--close-minutes", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sport_key, market, label, _ = SPORTS[args.sport]
    open_hours = args.open_hours if args.open_hours is not None else DEFAULTS[args.sport][0]
    out = args.out or DEFAULTS[args.sport][1]

    games = (nfl_games(args.seasons, args.weeks) if args.sport == "nfl"
             else mlb_games(args.seasons, args.start, args.end))
    slates = games.groupby("slate")
    print(f"{len(games)} completed {args.sport.upper()} games in {sorted(args.seasons)} "
          f"across {len(slates)} slates")
    print(f"calls: {len(slates)} event listings + {2 * len(games)} event-odds snapshots "
          f"(1 market x 1 region each). Check credit cost per historical call on your plan.")
    if args.dry_run:
        return
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        raise SystemExit("set ODDS_API_KEY (paid plan with historical access)")

    done = set()
    if os.path.exists(out):
        done = set(pd.read_csv(out, usecols=["event_id"])["event_id"])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    new_file = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        if new_file:
            w.writeheader()
        for slate, g in slates:
            first = g["kickoff"].min().to_pydatetime()
            last = g["kickoff"].max().to_pydatetime()
            evs = slate_events(key, sport_key, first - timedelta(hours=open_hours),
                               first - timedelta(hours=1), last + timedelta(hours=1))
            n_rows = skipped = 0
            for ev in evs:
                if ev["id"] in done:
                    continue
                kick = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
                gdate = local_game_date(ev["commence_time"])
                o_ts, o_data = event_props(key, sport_key, market, ev["id"],
                                           kick - timedelta(hours=open_hours),
                                           args.book, args.region)
                c_ts, c_data = event_props(key, sport_key, market, ev["id"],
                                           kick - timedelta(minutes=args.close_minutes),
                                           args.book, args.region)
                if not o_data and not c_data:
                    skipped += 1
                    continue
                opens = {r["player"]: r for r in parse_event_props(o_data, market, label, gdate, args.book)}
                closes = {r["player"]: r for r in parse_event_props(c_data, market, label, gdate, args.book)}
                for player in set(opens) | set(closes):
                    o = opens.get(player) or closes[player]
                    c = closes.get(player) or o
                    w.writerow({**{k: o[k] for k in ("game_date", "player", "market", "book",
                                                       "line", "over_odds", "under_odds")},
                                "close_line": c["line"], "close_over_odds": c["over_odds"],
                                "close_under_odds": c["under_odds"], "event_id": ev["id"],
                                "open_snapshot": o_ts, "close_snapshot": c_ts})
                    n_rows += 1
                f.flush()
                time.sleep(0.2)
            print(f"  {slate}: {len(evs)} events, {n_rows} props"
                  + (f"  ({skipped} event(s) with no odds -- postponed/pulled)" if skipped else ""))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
