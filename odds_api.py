"""DraftKings player-prop line ingestion.

DraftKings has no official public props API. In practice you pull DK's lines from
an odds AGGREGATOR that scrapes many books (see SPEC for tiers). Below is a client
skeleton written against The Odds API's shape; adapt the parser to your provider.

CRITICAL: call this on a schedule (e.g. every 10 min from open to close) and store
every snapshot. The final snapshot before tip-off is the CLOSING line -- the number
you grade yourself against (CLV).
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List
import requests


@dataclass
class PropLine:
    captured_at: datetime
    game_id: str
    player: str
    market: str          # e.g. "player_points"
    line: float          # e.g. 24.5
    over_odds: float     # American
    under_odds: float    # American
    book: str = "draftkings"


class OddsApiClient:
    def __init__(self, api_key: str, base_url: str, sport_key: str,
                 regions: str = "us", bookmaker: str = "draftkings"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.sport_key = sport_key
        self.regions = regions
        self.bookmaker = bookmaker

    def fetch_player_points(self) -> List[PropLine]:
        """Fetch current DK player-points lines.

        TODO: The player-props endpoint is per-event on most providers:
          1) GET /sports/{sport}/events            -> list of event ids
          2) GET /sports/{sport}/events/{id}/odds  -> markets=player_points
        Wire that up with your key, then map the JSON into PropLine objects.
        The parser below shows the expected shape.
        """
        raise NotImplementedError(
            "Implement against your provider. See _parse_event for the target shape."
        )

    @staticmethod
    def _parse_event(event_json: dict, bookmaker: str = "draftkings") -> List[PropLine]:
        out: List[PropLine] = []
        now = datetime.now(timezone.utc)
        gid = event_json.get("id", "")
        for bk in event_json.get("bookmakers", []):
            if bk.get("key") != bookmaker:
                continue
            for mkt in bk.get("markets", []):
                if mkt.get("key") != "player_points":
                    continue
                # Outcomes come in Over/Under pairs keyed by player name ("description")
                by_player: dict = {}
                for oc in mkt.get("outcomes", []):
                    player = oc.get("description") or oc.get("name")
                    by_player.setdefault(player, {})[oc["name"].lower()] = oc
                for player, sides in by_player.items():
                    if "over" in sides and "under" in sides:
                        out.append(PropLine(
                            captured_at=now, game_id=gid, player=player,
                            market="player_points", line=float(sides["over"]["point"]),
                            over_odds=float(sides["over"]["price"]),
                            under_odds=float(sides["under"]["price"]),
                            book=bookmaker,
                        ))
        return out
