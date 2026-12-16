"""Starting lineups from the NBA's daily lineups feed (DECISIONS 58).

www.nba.com/players/todays-lineups reads one file per day from stats.nba.com:
each team's full roster with the starting five (the players with a position),
Active or Inactive, and "Expected" until the team confirms its starters (about
30 minutes before tip-off), then "Confirmed". The file appears during the day
(HTTP 404 before that). GitHub's servers can read it (probe of Dec 16, 2026).
"""

from __future__ import annotations

import logging

import pandas as pd
import requests

log = logging.getLogger(__name__)

URL = "https://stats.nba.com/js/data/leaders/00_daily_lineups_{ymd}.json"
TIMEOUT = 30
COLUMNS = ["game_id", "team_id", "player_id", "player_name", "starter", "slot", "active",
           "confirmed", "as_of"]


def fetch(day, http: requests.Session | None = None) -> dict | None:
    """The day's feed, or None if it is not published yet."""
    r = (http or requests).get(URL.format(ymd=pd.Timestamp(day).strftime("%Y%m%d")), timeout=TIMEOUT)
    if r.status_code in (403, 404):
        return None
    r.raise_for_status()
    return r.json()


def parse(feed: dict | None) -> pd.DataFrame:
    """One row per player listed: starter (slot 1 to 5 in the feed's order), active, confirmed."""
    rows = []
    for g in (feed or {}).get("games", []):
        for side in ("homeTeam", "awayTeam"):
            team = g.get(side) or {}
            slot = 0
            for p in team.get("players") or []:
                starter = bool(p.get("position"))
                slot += starter
                rows.append({"game_id": g["gameId"], "team_id": int(team["teamId"]),
                             "player_id": int(p["personId"]), "player_name": p.get("playerName"),
                             "starter": starter, "slot": slot if starter else None,
                             "active": p.get("rosterStatus") != "Inactive",
                             "confirmed": p.get("lineupStatus") == "Confirmed",
                             "as_of": pd.Timestamp(p["timestamp"]).tz_localize("America/New_York")
                             if p.get("timestamp") else pd.NaT})
    return pd.DataFrame(rows, columns=COLUMNS)


def confirmed_starts(lineup: pd.DataFrame) -> dict:
    """{(team_id, player_id): 1 or 0} for teams whose starting five is confirmed (exactly 5
    starters): 1 for a starter, 0 for everyone else listed. Other teams are left out."""
    out = {}
    for team, t in lineup.groupby("team_id"):
        if t.confirmed.all() and t.starter.sum() == 5:
            out.update({(int(team), int(p)): int(s) for p, s in zip(t.player_id, t.starter)})
    return out


def inactive(lineup: pd.DataFrame) -> set:
    """{(team_id, player_id)} the feed lists as inactive tonight."""
    t = lineup[~lineup.active]
    return set(zip(t.team_id.astype(int), t.player_id.astype(int)))


def table_rows(lineup: pd.DataFrame, known_players: set) -> pd.DataFrame:
    """Rows for the lineups table: the starters, projected or confirmed."""
    s = lineup[lineup.starter & lineup.player_id.isin(known_players)]
    return pd.DataFrame({"game_id": s.game_id, "team_id": s.team_id, "player_id": s.player_id,
                         "slot": s.slot.astype(int), "kind": s.confirmed.map({True: "confirmed", False: "projected"}),
                         "source": "nba_daily_lineups", "as_of": s.as_of})
