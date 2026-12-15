"""Polite, cached access to stats.nba.com through nba_api.

Every response is saved as JSON under data/raw/<endpoint>/<key>.json. A cached
response is reused unless refresh=True, so an interrupted history build resumes
where it stopped and a rebuild does not hit the NBA servers again. Failures are
never cached.

Requests are spaced at least MIN_INTERVAL seconds apart and retried with
exponential backoff. If a request still fails after all retries, FetchError is
raised: callers must stop, not fill the gap with made-up values.
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Callable

from nba_model import config

log = logging.getLogger(__name__)

MIN_INTERVAL = 0.8      # seconds between requests
TIMEOUT = 60            # seconds per request
RETRIES = 5
BACKOFF_BASE = 4        # seconds; doubles each retry (4, 8, 16, 32)


class FetchError(RuntimeError):
    pass


class NbaFetcher:
    def __init__(self, raw_dir: Path | None = None, min_interval: float = MIN_INTERVAL):
        self.raw_dir = raw_dir or config.RAW_DIR
        self.min_interval = min_interval
        self._last_request = 0.0
        self.requests_made = 0
        self.cache_hits = 0

    def cache_path(self, endpoint: str, key: str) -> Path:
        return self.raw_dir / endpoint / f"{key}.json"

    def get(self, endpoint: str, key: str, call: Callable[[], Any], refresh: bool = False) -> dict:
        """Return the JSON for (endpoint, key). `call` builds the nba_api endpoint object."""
        path = self.cache_path(endpoint, key)
        if path.exists() and not refresh:
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))

        last_error: Exception | None = None
        for attempt in range(1, RETRIES + 1):
            self._wait()
            try:
                data = call().get_dict()
                self.requests_made += 1
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(path)   # atomic: never leaves a half-written cache file
                return data
            except Exception as e:  # network errors, timeouts, bad JSON
                last_error = e
                if attempt < RETRIES:
                    delay = BACKOFF_BASE * 2 ** (attempt - 1) + random.uniform(0, 1)
                    log.warning("%s %s failed (attempt %d/%d): %s. Retrying in %.0fs",
                                endpoint, key, attempt, RETRIES, e, delay)
                    time.sleep(delay)
        raise FetchError(f"{endpoint} {key} failed after {RETRIES} attempts: {last_error}")

    def _wait(self) -> None:
        gap = time.monotonic() - self._last_request
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap + random.uniform(0, 0.2))
        self._last_request = time.monotonic()


# --- endpoint helpers -------------------------------------------------------

def schedule(f: NbaFetcher, season: str, refresh: bool = False) -> dict:
    from nba_api.stats.endpoints import ScheduleLeagueV2
    return f.get("schedule", season,
                 lambda: ScheduleLeagueV2(season=season, timeout=TIMEOUT), refresh)


def team_game_log(f: NbaFetcher, season: str, season_type: str, refresh: bool = False) -> dict:
    from nba_api.stats.endpoints import LeagueGameLog
    key = f"{season}_{season_type.replace(' ', '')}"
    return f.get("team_game_log", key,
                 lambda: LeagueGameLog(season=season, season_type_all_star=season_type,
                                       player_or_team_abbreviation="T", timeout=TIMEOUT),
                 refresh)


def box_score(f: NbaFetcher, game_id: str) -> dict:
    """Traditional box score for a finished game. Final box scores do not change, so never refreshed."""
    from nba_api.stats.endpoints import BoxScoreTraditionalV3
    return f.get("box_score", game_id,
                 lambda: BoxScoreTraditionalV3(game_id=game_id, timeout=TIMEOUT))
