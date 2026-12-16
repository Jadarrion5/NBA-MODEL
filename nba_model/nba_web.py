"""Official NBA data from www.nba.com pages, for the cloud jobs (DECISIONS 49).

stats.nba.com and cdn.nba.com do not answer GitHub Actions (probe run Dec 16, 2026),
but www.nba.com does. Its pages carry the same official data as JSON in the page
(the __NEXT_DATA__ block):

  /games?date=YYYY-MM-DD   the games on a date: ids, teams, tip-off, status, scores
  /game/<game_id>/box-score the full box score, the same structure as BoxScoreTraditionalV3

The box score goes through history.parse_box, so the rows match the stats.nba.com
history exactly (checked on two games: identical apart from plus_minus being an
integer). Final games are cached under data/raw/nba_web/; anything not final is
fetched again each time.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

from nba_model import config, history

log = logging.getLogger(__name__)

BASE = "https://www.nba.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
           "Accept": "text/html,application/xhtml+xml"}
NEXT_DATA = re.compile(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S)
MIN_INTERVAL = 1.0
TIMEOUT = 45
RETRIES = 4


class NbaWebError(RuntimeError):
    pass


class NbaWeb:
    def __init__(self, raw_dir: Path | None = None, session: requests.Session | None = None,
                 min_interval: float = MIN_INTERVAL):
        self.raw_dir = raw_dir or (config.RAW_DIR / "nba_web")
        self.http = session or requests.Session()
        self.min_interval = min_interval
        self._last = 0.0

    def page_props(self, path: str) -> dict:
        last = None
        for attempt in range(1, RETRIES + 1):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.http.get(BASE + path, headers=HEADERS, timeout=TIMEOUT)
                if r.status_code == 200:
                    m = NEXT_DATA.search(r.text)
                    if not m:
                        raise NbaWebError(f"{path}: page has no __NEXT_DATA__ block (layout changed?)")
                    return json.loads(m.group(1))["props"]["pageProps"]
                last = NbaWebError(f"{path}: HTTP {r.status_code}")
            except requests.RequestException as e:
                last = e
            if attempt < RETRIES:
                time.sleep(2 ** attempt)
        raise NbaWebError(f"{path} failed after {RETRIES} attempts: {last}")

    def _cached(self, kind: str, key: str, fetch, keep) -> dict:
        path = self.raw_dir / kind / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        data = fetch()
        if keep(data):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(path)
        return data

    def day(self, date) -> list[dict]:
        """Game cards for one US Eastern date. Cached once every game on it is final."""
        d = pd.Timestamp(date).date().isoformat()

        def fetch():
            pp = self.page_props(f"/games?date={d}")
            return [c["cardData"] for m in pp["gameCardFeed"]["modules"] for c in m.get("cards", [])
                    if "cardData" in c and c["cardData"].get("gameId")]
        return self._cached("day", d, fetch, lambda cards: bool(cards) and all(c.get("gameStatus") == 3 for c in cards))

    def game(self, game_id: str) -> dict:
        """The box score page's game object. Cached once final."""
        return self._cached("game", game_id, lambda: self.page_props(f"/game/{game_id}/box-score")["game"],
                            lambda g: g.get("gameStatus") == 3)


def parse_day(cards: list[dict], date) -> pd.DataFrame:
    """Games rows (history.GAME_COLUMNS) from the cards of one date."""
    rows = []
    for c in cards:
        st = history.SEASON_TYPES.get(c["gameId"][:3])
        if st is None:
            continue
        status = history.STATUS.get(c.get("gameStatus"), "scheduled")
        text = (c.get("gameStatusText") or "").upper()
        if "PPD" in text or "POSTPONED" in text:
            status = "postponed"
        elif "CANCEL" in text:
            status = "cancelled"
        tip = c.get("gameTimeUtc")
        tip = pd.Timestamp(tip).tz_convert("UTC") if tip and "TBD" not in text else pd.NaT
        final = status == "final"
        rows.append({"game_id": c["gameId"], "season": c.get("seasonYear"), "season_type": st,
                     "game_date": pd.Timestamp(date).date(), "tipoff_utc": tip,
                     "home_team_id": c["homeTeam"]["teamId"], "away_team_id": c["awayTeam"]["teamId"],
                     "status": status,
                     "home_score": c["homeTeam"]["score"] if final else None,
                     "away_score": c["awayTeam"]["score"] if final else None})
    return pd.DataFrame(rows, columns=history.GAME_COLUMNS)


def parse_game(g: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Player rows, player names and team rows (before ratings) from a box score page."""
    players, names = history.parse_box({"boxScoreTraditional": g})
    players["plus_minus"] = players.plus_minus.astype(float)
    teams = []
    post = g.get("postgameCharts") or {}
    for side, home in (("homeTeam", True), ("awayTeam", False)):
        t, s = g[side], g[side]["statistics"]
        # the game log counts team turnovers (shot clock and the like); the box totals do not
        tov = (post.get(side) or {}).get("statistics", {}).get("turnoversTotal", s["turnovers"])
        teams.append({"game_id": g["gameId"], "team_id": t["teamId"], "is_home": home,
                      "minutes": history.parse_minutes(s["minutes"]), "pts": s["points"],
                      "fgm": s["fieldGoalsMade"], "fga": s["fieldGoalsAttempted"],
                      "fg3m": s["threePointersMade"], "fg3a": s["threePointersAttempted"],
                      "ftm": s["freeThrowsMade"], "fta": s["freeThrowsAttempted"],
                      "oreb": s["reboundsOffensive"], "dreb": s["reboundsDefensive"],
                      "reb": s["reboundsTotal"], "ast": s["assists"], "stl": s["steals"],
                      "blk": s["blocks"], "tov": tov, "pf": s["foulsPersonal"]})
    return players, names, pd.DataFrame(teams)
