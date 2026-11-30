"""Forward-collector: snapshot today's MLB pitcher-strikeout prop lines, for free.

Run this daily and it appends the current lines to a growing CSV. Two things fall out:
  1. TODAY: you have real market lines to compare the model's line against and flag bets.
  2. OVER TIME: you accumulate your OWN historical lines DB (with opening + closing
     numbers) so you can backtest and measure CLV -- the free alternative to buying
     historical odds.

Provider-agnostic: each `fetch_*` returns a list of normalized records
    {"game_date","player","market","book","line","over_odds","under_odds"}
which `append_snapshots()` stamps with capture time and writes. `to_lines_schema()`
then reduces the day's snapshots to the LINES_SCHEMA the model/backtest consume:
open = first capture (the number you act on), close = last capture (for CLV).

Adapters:
  - fetch_theoddsapi(api_key): reliable, documented. Player props (market
    'pitcher_strikeouts') require The Odds API Business tier + a key.
  - fetch_draftkings_public(): unofficial DK sportsbook JSON, no key. FREE but fragile
    (DK changes endpoints/shape; treat as best-effort and expect maintenance).
"""
from __future__ import annotations
import csv, json, os, urllib.request, urllib.parse
from datetime import datetime, timezone, timedelta

SNAP_COLS = ["captured_at", "game_date", "player", "market", "book", "line",
             "over_odds", "under_odds"]


def _get_json(url: str, timeout: int = 30) -> dict | list:
    # Browser-like headers: DraftKings returns 403 to non-browser requests.
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/128.0.0.0 Safari/537.36"),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://sportsbook.draftkings.com/",
        "Origin": "https://sportsbook.draftkings.com",
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# --------------------------- provider adapters ----------------------------- #

# sport -> (Odds API sport key, prop market key, our market label, default snapshot CSV)
SPORTS = {
    "mlb": ("baseball_mlb", "pitcher_strikeouts", "strikeouts",
            "data/lines/mlb_strikeout_snapshots.csv"),
    "nfl": ("americanfootball_nfl", "player_reception_yds", "receiving_yards",
            "data/lines/nfl_receiving_yards_snapshots.csv"),
}


def local_game_date(commence_iso: str) -> str:
    """US Eastern calendar date of a kickoff. The Odds API's commence_time is UTC, so a
    7pm PT first pitch or an 8:20pm ET kickoff is already 'tomorrow' in UTC -- slicing
    the UTC string puts the game on the wrong date and it never joins to stats."""
    if not commence_iso:
        return ""
    t = datetime.fromisoformat(commence_iso.replace("Z", "+00:00"))
    try:
        from zoneinfo import ZoneInfo
        return t.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    except Exception:  # no tz database (Windows without tzdata): ET is UTC-4/-5
        return (t - timedelta(hours=5)).date().isoformat()


def _started(commence_iso: str) -> bool:
    if not commence_iso:
        return False
    t = datetime.fromisoformat(commence_iso.replace("Z", "+00:00"))
    return t <= datetime.now(timezone.utc)


def parse_event_props(data: dict, market: str, label: str, gdate: str,
                      default_book: str = "draftkings") -> list[dict]:
    """One event's Odds API odds payload -> normalized two-way prop records."""
    out = []
    for bk in data.get("bookmakers", []):
        for mkt in bk.get("markets", []):
            if mkt.get("key") != market:
                continue
            by_player: dict = {}
            for oc in mkt.get("outcomes", []):
                name = oc.get("description") or oc.get("name")
                by_player.setdefault(name, {})[oc["name"].lower()] = oc
            for player, sides in by_player.items():
                if "over" in sides and "under" in sides:
                    out.append({"game_date": gdate, "player": player,
                                "market": label, "book": bk.get("key", default_book),
                                "line": float(sides["over"]["point"]),
                                "over_odds": int(sides["over"]["price"]),
                                "under_odds": int(sides["under"]["price"])})
    return out


def fetch_theoddsapi(api_key: str, market: str = "pitcher_strikeouts",
                     book: str = "draftkings", region: str = "us",
                     sport_key: str = "baseball_mlb", label: str = "strikeouts",
                     skip_started: bool = True, days_ahead: "int | None" = None) -> list[dict]:
    """The Odds API player props for upcoming events -> normalized records.

    skip_started: drop games already under way -- their props are LIVE in-game odds,
    not pregame lines, and would poison the 'close'.
    days_ahead: only query events kicking off within this many days (NFL lists the whole
    season; each event call costs credits, so stick to this week's games).
    """
    base = f"https://api.the-odds-api.com/v4/sports/{sport_key}"
    events = _get_json(f"{base}/events?apiKey={api_key}")
    horizon = (datetime.now(timezone.utc) + timedelta(days=days_ahead)) if days_ahead else None
    out = []
    for ev in events:
        ct = ev.get("commence_time") or ""
        if skip_started and _started(ct):
            continue
        if horizon and ct and datetime.fromisoformat(ct.replace("Z", "+00:00")) > horizon:
            continue
        q = urllib.parse.urlencode({"apiKey": api_key, "regions": region,
                                    "markets": market, "oddsFormat": "american",
                                    "bookmakers": book})
        data = _get_json(f"{base}/events/{ev['id']}/odds?{q}")
        out += parse_event_props(data, market, label, local_game_date(ct), book)
    return out


def fetch_draftkings_public(eventgroup_url: str | None = None) -> list[dict]:
    """Unofficial DraftKings public sportsbook JSON (no key). FREE but FRAGILE.

    DK exposes JSON at sportsbook endpoints that change over time. Pass the current
    MLB pitcher-strikeouts URL (find it via your browser's network tab) as
    `eventgroup_url`; this parses the common shape (offerCategories -> offers ->
    outcomes with label Over/Under, line, oddsAmerican). Expect to update selectors
    when DK changes their site.
    """
    if not eventgroup_url:
        raise ValueError("Pass the current DK MLB strikeouts JSON URL (see docstring).")
    data = _get_json(eventgroup_url)
    return _parse_draftkings(data)


def _parse_draftkings(data: dict) -> list[dict]:
    """Parse a DK eventgroup-style payload into normalized records (best-effort)."""
    # event id -> (player? , date). DK nests events under eventGroup.events
    ev_date = {}
    eg = data.get("eventGroup", data)
    for ev in eg.get("events", []):
        ev_date[ev.get("eventId")] = (ev.get("startDate") or "")[:10]
    out = []
    for cat in eg.get("offerCategories", []):
        for sub in cat.get("offerSubcategoryDescriptors", []):
            subc = sub.get("offerSubcategory") or {}
            for offergroup in subc.get("offers", []):
                for offer in offergroup:
                    label = (offer.get("label") or "").lower()
                    if "strikeout" not in label:
                        continue
                    eid = offer.get("eventId")
                    sides = {}
                    for oc in offer.get("outcomes", []):
                        lab = (oc.get("label") or "").lower()
                        player = oc.get("participant") or offer.get("label")
                        sides.setdefault(player, {})[lab] = oc
                    for player, s in sides.items():
                        if "over" in s and "under" in s:
                            out.append({
                                "game_date": ev_date.get(eid, ""), "player": player,
                                "market": "strikeouts", "book": "draftkings",
                                "line": float(s["over"].get("line")),
                                "over_odds": int(s["over"].get("oddsAmerican")),
                                "under_odds": int(s["under"].get("oddsAmerican"))})
    return out


# ------------------------------ storage ------------------------------------ #

def append_snapshots(records: list[dict], path: str) -> int:
    """Stamp records with capture time and append to the snapshot CSV. Returns count."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SNAP_COLS)
        if not new:
            w.writeheader()
        for r in records:
            row = {"captured_at": now, **{k: r.get(k) for k in SNAP_COLS if k != "captured_at"}}
            w.writerow(row)
    return len(records)


def to_lines_schema(snapshot_csv: str):
    """Reduce the snapshot history to LINES_SCHEMA: for each (game_date, player, market)
    the OPEN (first capture) line/odds and the CLOSE (last capture) line/odds -> ready
    for the model + grade step. CLV is only meaningful when close_line == line (if the
    number moved, the closing odds are for a different bet). Requires pandas."""
    import pandas as pd
    df = pd.read_csv(snapshot_csv).sort_values("captured_at")
    rows = []
    for (gd, pl, mk), g in df.groupby(["game_date", "player", "market"]):
        first, last = g.iloc[0], g.iloc[-1]
        rows.append({"game_date": gd, "player": pl, "market": mk,
                     "line": first["line"], "over_odds": first["over_odds"],
                     "under_odds": first["under_odds"],
                     "close_line": last["line"],
                     "close_over_odds": last["over_odds"],
                     "close_under_odds": last["under_odds"]})
    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Collect today's prop lines (MLB Ks / NFL rec yds)")
    ap.add_argument("--sport", choices=sorted(SPORTS), default="mlb")
    ap.add_argument("--out", default=None, help="snapshot CSV (default per sport)")
    ap.add_argument("--provider", choices=["theoddsapi", "draftkings"], default="theoddsapi")
    ap.add_argument("--dk-url", default=None, help="DK eventgroup JSON URL (draftkings provider)")
    ap.add_argument("--days-ahead", type=int, default=None,
                    help="only events within N days (default: 7 for NFL, all for MLB)")
    args = ap.parse_args()
    sport_key, market, label, default_out = SPORTS[args.sport]
    out = args.out or default_out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if args.provider == "theoddsapi":
        key = os.environ.get("ODDS_API_KEY")
        if not key:
            raise SystemExit("set ODDS_API_KEY env var (Business tier for props)")
        days = args.days_ahead if args.days_ahead is not None else (7 if args.sport == "nfl" else None)
        recs = fetch_theoddsapi(key, market=market, sport_key=sport_key, label=label,
                                days_ahead=days)
    else:
        recs = fetch_draftkings_public(args.dk_url)
    n = append_snapshots(recs, out)
    print(f"appended {n} {label} prop snapshots -> {out}")


if __name__ == "__main__":
    main()
