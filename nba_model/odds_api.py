"""The Odds API (v4): historical and live odds, with a credit guard.

Costs (checked on the-odds-api.com, Dec 16, 2026):
  historical odds        10 credits per market per region per call
  historical event odds  10 credits per market per region per event per call
  historical events       1 credit per call
  live odds               1 credit per market per region per call

Every response is cached under data/raw/odds_api/ so a rerun never pays twice.
Before each paid call the client checks the credits left (from the response
headers) against a reserve and stops with CreditLimit instead of overspending.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import math

import pandas as pd
import requests

from nba_model import config

log = logging.getLogger(__name__)

BASE = "https://api.the-odds-api.com/v4"
SPORT = "basketball_nba"
GAME_MARKETS = ["h2h", "spreads", "totals"]

# Player prop markets the client asked for (Dec 16). Steals and blocks are kept as
# separate markets and as the combined one, since books list all three.
PROP_MARKETS = [
    "player_points", "player_rebounds", "player_assists", "player_threes",
    "player_points_rebounds_assists", "player_points_assists",
    "player_points_rebounds", "player_rebounds_assists",
    "player_steals", "player_blocks", "player_blocks_steals",
]
# The two prop markets in the first backtest (client's priority).
BACKTEST_PROP_MARKETS = ["player_points", "player_points_rebounds_assists"]

# The client's platforms that The Odds API carries (Onyx Odds is not listed there).
CLIENT_BOOKS = ["novig", "kalshi", "prizepicks", "underdog", "courtside"]
# Reference books for fair (no-vig) prices: one sharp book plus the deepest US markets.
REFERENCE_BOOKS = ["pinnacle", "draftkings", "fanduel", "williamhill_us", "circasports"]
# Ten books in total, so every request is billed as a single region.
DEFAULT_BOOKMAKERS = REFERENCE_BOOKS + CLIENT_BOOKS
TIMEOUT = 60
RETRIES = 4


class OddsApiError(RuntimeError):
    pass


class CreditLimit(OddsApiError):
    pass


class OddsApiClient:
    def __init__(self, api_key: str | None = None, reserve: int = 1_000,
                 raw_dir: Path | None = None, session: requests.Session | None = None):
        self.api_key = api_key or config.secret("ODDS_API_KEY")
        self.reserve = reserve
        self.raw_dir = raw_dir or (config.RAW_DIR / "odds_api")
        self.session = session or requests.Session()
        self.remaining: int | None = None
        self.used_this_run = 0
        self.calls = 0
        self.cache_hits = 0

    # --- low level -------------------------------------------------------------
    def _get(self, path: str, params: dict, cache_key: str | None, cost: int) -> dict | list:
        """cache_key None: live prices, never cached."""
        cache = self.raw_dir / f"{cache_key}.json" if cache_key else None
        if cache is not None and cache.exists():
            self.cache_hits += 1
            return json.loads(cache.read_text(encoding="utf-8"))

        if self.remaining is not None and self.remaining - cost < self.reserve:
            raise CreditLimit(f"{self.remaining} credits left; this call costs about {cost} "
                              f"and the reserve is {self.reserve}. Stopped.")

        last = None
        for attempt in range(1, RETRIES + 1):
            try:
                r = self.session.get(f"{BASE}{path}", params={**params, "apiKey": self.api_key},
                                     timeout=TIMEOUT)
            except requests.RequestException as e:
                last = e
            else:
                self._read_headers(r)
                if r.status_code == 200:
                    data = r.json()
                    if cache is not None:
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        tmp = cache.with_suffix(".tmp")
                        tmp.write_text(json.dumps(data), encoding="utf-8")
                        tmp.replace(cache)
                    self.calls += 1
                    return data
                if r.status_code in (401, 403):
                    raise OddsApiError(f"{r.status_code}: key rejected or plan does not include this "
                                       f"endpoint. {r.text[:200]}")
                if r.status_code == 422:
                    raise OddsApiError(f"422: bad request for {path} {params}: {r.text[:200]}")
                last = OddsApiError(f"{r.status_code}: {r.text[:200]}")
            if attempt < RETRIES:
                time.sleep(2 ** attempt)
        raise OddsApiError(f"{path} failed after {RETRIES} attempts: {last}")

    def _read_headers(self, r) -> None:
        rem = r.headers.get("x-requests-remaining")
        last = r.headers.get("x-requests-last")
        if rem is not None:
            self.remaining = int(float(rem))
        if last is not None:
            self.used_this_run += int(float(last))

    # --- endpoints ---------------------------------------------------------------
    def historical_odds(self, when: pd.Timestamp, markets=GAME_MARKETS, regions="us",
                        bookmakers: list[str] | None = None) -> dict:
        """All NBA events' odds in the snapshot at or before `when`."""
        iso = _iso(when)
        params, where = _book_params(regions, bookmakers)
        params.update({"markets": ",".join(markets), "oddsFormat": "decimal",
                       "dateFormat": "iso", "date": iso})
        cost = 10 * len(markets) * region_units(regions, bookmakers)
        key = f"historical_odds/{iso.replace(':', '')}_{'-'.join(markets)}_{where}"
        return self._get(f"/historical/sports/{SPORT}/odds", params, key, cost)

    def historical_event_odds(self, event_id: str, when: pd.Timestamp, markets: list[str],
                              regions="us", bookmakers: list[str] | None = None) -> dict:
        iso = _iso(when)
        params, where = _book_params(regions, bookmakers)
        params.update({"markets": ",".join(markets), "oddsFormat": "decimal",
                       "dateFormat": "iso", "date": iso})
        cost = 10 * len(markets) * region_units(regions, bookmakers)
        key = f"historical_event_odds/{event_id}/{iso.replace(':', '')}_{'-'.join(markets)}_{where}"
        return self._get(f"/historical/sports/{SPORT}/events/{event_id}/odds", params, key, cost)


    # --- live (1 credit per market per region; the events list is free) -------------
    def events(self) -> list:
        """Upcoming NBA events (ids, teams, start times). Free."""
        return self._get(f"/sports/{SPORT}/events", {"dateFormat": "iso"}, None, 0)

    def live_odds(self, markets=GAME_MARKETS, bookmakers: list[str] | None = None, regions="us") -> list:
        """Current prices for every upcoming NBA event, game markets."""
        params, _ = _book_params(regions, bookmakers or DEFAULT_BOOKMAKERS)
        params.update({"markets": ",".join(markets), "oddsFormat": "decimal", "dateFormat": "iso"})
        cost = len(markets) * region_units(regions, bookmakers or DEFAULT_BOOKMAKERS)
        return self._get(f"/sports/{SPORT}/odds", params, None, cost)

    def live_event_odds(self, event_id: str, markets: list[str], bookmakers: list[str] | None = None,
                        regions="us") -> dict:
        """Current prices for one event (player props are only offered per event)."""
        params, _ = _book_params(regions, bookmakers or DEFAULT_BOOKMAKERS)
        params.update({"markets": ",".join(markets), "oddsFormat": "decimal", "dateFormat": "iso"})
        cost = len(markets) * region_units(regions, bookmakers or DEFAULT_BOOKMAKERS)
        return self._get(f"/sports/{SPORT}/events/{event_id}/odds", params, None, cost)


def live_cost(n_events: int, game_markets: int = 3, prop_markets: int = len(PROP_MARKETS)) -> int:
    """Credits for one full pull: game markets once, props per event (one region of 10 books)."""
    return game_markets + n_events * prop_markets


def region_units(regions: str = "us", bookmakers: list[str] | None = None) -> int:
    """How many regions a request is billed as. With a bookmaker list, the API bills
    every group of up to 10 bookmakers as one region, and ignores `regions`."""
    if bookmakers:
        return math.ceil(len(set(bookmakers)) / 10)
    return len(regions.split(","))


def _book_params(regions: str, bookmakers: list[str] | None) -> tuple[dict, str]:
    """Request params for the book selection, and a cache-key tag that names it."""
    if bookmakers:
        books = sorted(set(bookmakers))
        return {"bookmakers": ",".join(books)}, "books-" + "-".join(books)
    return {"regions": regions}, regions


def _iso(ts) -> str:
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


# --- planning --------------------------------------------------------------------

DECISION_HOUR_UTC = 16      # 11:00 Eastern in winter, 12:00 in daylight time
CLOSE_OFFSET = pd.Timedelta(minutes=1)


def plan_game_line_snapshots(games: pd.DataFrame) -> pd.DataFrame:
    """Snapshot times for the game-line download.

    Per game day: one decision snapshot at 16:00 UTC (11:00 ET), or 3 hours before the
    first tip-off if that is earlier: the price the model would act on. Plus one closing
    snapshot 1 minute before each distinct tip-off time.
    """
    g = games[(games.status == "final") & games.tipoff_utc.notna()].copy()
    g["tipoff_utc"] = pd.to_datetime(g.tipoff_utc, utc=True)
    rows = []
    for day, d in g.groupby("game_date"):
        # 16:00 UTC, or 3 hours before the first tip-off if that is earlier (holiday games).
        decision = min(pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(hours=DECISION_HOUR_UTC),
                       d.tipoff_utc.min() - pd.Timedelta(hours=3))
        rows.append({"game_date": day, "kind": "decision", "snapshot_at": decision})
        for tip in sorted(d.tipoff_utc.unique()):
            rows.append({"game_date": day, "kind": "close", "snapshot_at": pd.Timestamp(tip) - CLOSE_OFFSET})
    return pd.DataFrame(rows).sort_values("snapshot_at").reset_index(drop=True)


def estimate_credits(n_snapshots: int, markets: int, regions: int = 1) -> int:
    return n_snapshots * 10 * markets * regions


# --- parsing --------------------------------------------------------------------

def parse_odds_response(data: dict | list, snapshot_at=None) -> pd.DataFrame:
    """Rows for odds_snapshots from a historical (dict with 'data') or live (list) response."""
    if isinstance(data, dict):
        snapshot_at = data.get("timestamp", snapshot_at)
        events = data["data"]
        events = events if isinstance(events, list) else [events]
    else:
        events = data
    rows = []
    for ev in events:
        for book in ev.get("bookmakers", []):
            for m in book.get("markets", []):
                for o in m.get("outcomes", []):
                    rows.append({
                        "event_id": ev["id"],
                        "commence_time": ev["commence_time"],
                        "home_team": ev["home_team"],
                        "away_team": ev["away_team"],
                        "snapshot_at": snapshot_at,
                        "bookmaker": book["key"],
                        "book_updated_at": m.get("last_update") or book.get("last_update"),
                        "market": m["key"],
                        "outcome": o["name"],
                        "player_name_raw": o.get("description"),
                        "point": o.get("point"),
                        "price_decimal": o["price"],
                    })
    df = pd.DataFrame(rows)
    for c in ["commence_time", "snapshot_at", "book_updated_at"]:
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True)
    return df


# --- matching to our games ---------------------------------------------------------

# The Odds API spells team names as "City Name". The NBA schedule writes the
# Clippers' city as "LA"; this is the only known difference.
ODDS_NAME_OVERRIDES = {"LA Clippers": "Los Angeles Clippers"}


def odds_team_names(teams: pd.DataFrame) -> dict[str, int]:
    names = {}
    for t in teams.itertuples():
        full = f"{t.city} {t.name}"
        names[ODDS_NAME_OVERRIDES.get(full, full)] = t.team_id
    return names


def match_events(odds: pd.DataFrame, games: pd.DataFrame, teams: pd.DataFrame,
                 max_gap: pd.Timedelta = pd.Timedelta(hours=6)) -> pd.DataFrame:
    """Add game_id to odds rows: same home and away team, start time within max_gap."""
    names = odds_team_names(teams)
    ev = odds[["event_id", "home_team", "away_team", "commence_time"]].drop_duplicates("event_id")
    ev = ev.assign(home_team_id=ev.home_team.map(names), away_team_id=ev.away_team.map(names))
    unknown = ev[ev.home_team_id.isna() | ev.away_team_id.isna()]
    if len(unknown):
        raise ValueError(f"unknown team names from The Odds API: "
                         f"{sorted(set(unknown.home_team) | set(unknown.away_team))[:10]}")
    g = games[games.tipoff_utc.notna()][["game_id", "home_team_id", "away_team_id", "tipoff_utc"]].copy()
    g["tipoff_utc"] = pd.to_datetime(g.tipoff_utc, utc=True)
    m = ev.merge(g, on=["home_team_id", "away_team_id"], how="left")
    m = m[(m.commence_time - m.tipoff_utc).abs() <= max_gap]
    m = m.sort_values("commence_time").drop_duplicates("event_id")
    return odds.merge(m[["event_id", "game_id"]], on="event_id", how="left")


# --- matching prop players to NBA player ids ----------------------------------------

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
# Known spellings that differ after normalising (odds name -> NBA name), added when seen.
PLAYER_NAME_ALIASES: dict[str, str] = {
    "Nicolas Claxton": "Nic Claxton",
    "Carlton Carrington": "Bub Carrington",
    "Herb Jones": "Herbert Jones",
    "Vincent Williams Jr": "Vince Williams Jr.",
    "Ron Holland": "Ronald Holland II",
    "Moe Wagner": "Moritz Wagner",
    "Yang Hansen": "Hansen Yang",
}


def normalize_name(name: str) -> str:
    """Lower case, accents and punctuation removed, suffixes (Jr., III) dropped."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = "".join(ch if ch.isalnum() or ch == " " else " " if ch == "-" else "" for ch in s.lower())
    parts = [p for p in s.split() if p not in _SUFFIXES]
    return " ".join(parts)


def match_players(odds: pd.DataFrame, players: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """Add player_id to prop rows. A name only matches a player in `pool` for that game
    (game_id, player_id: both teams' players), so two players with one name never mix.
    Unmatched rows keep player_id NaN; their props are treated as void."""
    names = players[["player_id", "full_name"]].assign(key=lambda d: d.full_name.map(normalize_name))
    cand = pool[["game_id", "player_id"]].drop_duplicates().merge(names[["player_id", "key"]], on="player_id")
    cand = cand.drop_duplicates(["game_id", "key"], keep=False)        # ambiguous names never match
    alias = {normalize_name(k): normalize_name(v) for k, v in PLAYER_NAME_ALIASES.items()}
    out = odds.copy()
    raw_key = out.player_name_raw.map(lambda n: None if pd.isna(n) else normalize_name(n))
    out["key"] = raw_key.map(lambda k: alias.get(k, k))
    out = out.merge(cand, on=["game_id", "key"], how="left").drop(columns="key")
    return out
