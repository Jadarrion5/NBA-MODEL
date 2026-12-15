"""Odds API client and parsing, offline. Responses are shaped like the v4 docs."""

import pandas as pd
import pytest

from nba_model import odds_api


class FakeResponse:
    def __init__(self, data, status=200, remaining=5000, last=30):
        self._data, self.status_code = data, status
        self.headers = {"x-requests-remaining": str(remaining), "x-requests-last": str(last)}
        self.text = str(data)

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params, timeout):
        self.calls.append((url, params))
        return self.responses.pop(0)


SNAPSHOT = {
    "timestamp": "2026-01-10T16:00:00Z",
    "data": [{
        "id": "evt1", "sport_key": "basketball_nba", "commence_time": "2026-01-11T00:30:00Z",
        "home_team": "Los Angeles Clippers", "away_team": "Boston Celtics",
        "bookmakers": [{"key": "draftkings", "title": "DraftKings", "last_update": "2026-01-10T15:58:00Z",
                        "markets": [
                            {"key": "spreads", "last_update": "2026-01-10T15:58:00Z", "outcomes": [
                                {"name": "Los Angeles Clippers", "price": 1.91, "point": 3.5},
                                {"name": "Boston Celtics", "price": 1.91, "point": -3.5}]},
                            {"key": "h2h", "outcomes": [
                                {"name": "Los Angeles Clippers", "price": 2.5},
                                {"name": "Boston Celtics", "price": 1.57}]}]}],
    }],
}

PROPS = {
    "timestamp": "2026-01-10T16:00:00Z",
    "data": {"id": "evt1", "commence_time": "2026-01-11T00:30:00Z",
             "home_team": "Los Angeles Clippers", "away_team": "Boston Celtics",
             "bookmakers": [{"key": "fanduel", "markets": [{"key": "player_points", "outcomes": [
                 {"name": "Over", "description": "Jayson Tatum", "price": 1.87, "point": 27.5},
                 {"name": "Under", "description": "Jayson Tatum", "price": 1.95, "point": 27.5}]}]}]},
}

TEAMS = pd.DataFrame([
    {"team_id": 1610612746, "city": "LA", "name": "Clippers"},
    {"team_id": 1610612738, "city": "Boston", "name": "Celtics"},
])
GAMES = pd.DataFrame([{"game_id": "0022500500", "home_team_id": 1610612746, "away_team_id": 1610612738,
                       "tipoff_utc": pd.Timestamp("2026-01-11 00:30", tz="UTC"), "status": "final",
                       "game_date": pd.Timestamp("2026-01-10").date()}])


def test_parse_game_lines():
    df = odds_api.parse_odds_response(SNAPSHOT)
    assert len(df) == 4
    spread = df[(df.market == "spreads") & (df.outcome == "Boston Celtics")].iloc[0]
    assert spread.point == -3.5 and spread.price_decimal == 1.91
    assert spread.snapshot_at == pd.Timestamp("2026-01-10 16:00", tz="UTC")
    assert pd.isna(df[df.market == "h2h"].point).all()


def test_parse_event_props():
    df = odds_api.parse_odds_response(PROPS)
    assert df.player_name_raw.tolist() == ["Jayson Tatum", "Jayson Tatum"]
    assert set(df.outcome) == {"Over", "Under"}


def test_match_events_handles_clipper_name():
    df = odds_api.match_events(odds_api.parse_odds_response(SNAPSHOT), GAMES, TEAMS)
    assert (df.game_id == "0022500500").all()


def test_match_events_rejects_unknown_team():
    bad = odds_api.parse_odds_response(SNAPSHOT).assign(home_team="Seattle SuperSonics")
    with pytest.raises(ValueError, match="unknown team"):
        odds_api.match_events(bad, GAMES, TEAMS)


def test_client_caches_and_tracks_credits(tmp_path):
    s = FakeSession([FakeResponse(SNAPSHOT, remaining=99_970, last=30)])
    c = odds_api.OddsApiClient(api_key="test", raw_dir=tmp_path, session=s)
    when = pd.Timestamp("2026-01-10 16:00", tz="UTC")
    first = c.historical_odds(when)
    again = c.historical_odds(when)          # served from cache, no second request
    assert first == again and len(s.calls) == 1
    assert c.remaining == 99_970 and c.used_this_run == 30
    url, params = s.calls[0]
    assert url.endswith("/historical/sports/basketball_nba/odds")
    assert params["date"] == "2026-01-10T16:00:00Z" and params["markets"] == "h2h,spreads,totals"
    assert params["oddsFormat"] == "decimal"


def test_client_stops_before_reserve(tmp_path):
    s = FakeSession([FakeResponse(SNAPSHOT, remaining=1_020, last=30)])
    c = odds_api.OddsApiClient(api_key="test", raw_dir=tmp_path, session=s, reserve=1_000)
    c.historical_odds(pd.Timestamp("2026-01-10 16:00", tz="UTC"))
    with pytest.raises(odds_api.CreditLimit):
        c.historical_odds(pd.Timestamp("2026-01-10 17:00", tz="UTC"))   # would leave 990
    assert len(s.calls) == 1


def test_client_reports_rejected_key(tmp_path):
    s = FakeSession([FakeResponse({"message": "plan"}, status=401)])
    c = odds_api.OddsApiClient(api_key="test", raw_dir=tmp_path, session=s)
    with pytest.raises(odds_api.OddsApiError, match="401"):
        c.historical_odds(pd.Timestamp("2026-01-10 16:00", tz="UTC"))


def test_snapshot_plan():
    games = pd.DataFrame([
        {"game_id": "a", "game_date": pd.Timestamp("2026-01-10").date(), "status": "final",
         "tipoff_utc": pd.Timestamp("2026-01-11 00:00", tz="UTC")},
        {"game_id": "b", "game_date": pd.Timestamp("2026-01-10").date(), "status": "final",
         "tipoff_utc": pd.Timestamp("2026-01-11 00:00", tz="UTC")},
        {"game_id": "c", "game_date": pd.Timestamp("2026-01-10").date(), "status": "final",
         "tipoff_utc": pd.Timestamp("2026-01-11 03:00", tz="UTC")},
        {"game_id": "d", "game_date": pd.Timestamp("2025-12-25").date(), "status": "final",   # noon ET tip
         "tipoff_utc": pd.Timestamp("2025-12-25 17:00", tz="UTC")},
    ])
    plan = odds_api.plan_game_line_snapshots(games)
    jan = plan[plan.game_date == pd.Timestamp("2026-01-10").date()]
    assert jan.kind.tolist() == ["decision", "close", "close"]      # 2 distinct tip times
    assert jan.snapshot_at.iloc[0] == pd.Timestamp("2026-01-10 16:00", tz="UTC")
    assert jan.snapshot_at.iloc[1] == pd.Timestamp("2026-01-10 23:59", tz="UTC")
    xmas = plan[plan.game_date == pd.Timestamp("2025-12-25").date()]
    assert xmas.snapshot_at.iloc[0] == pd.Timestamp("2025-12-25 14:00", tz="UTC")  # 3h before early tip
    assert odds_api.estimate_credits(len(plan), 3) == len(plan) * 30


def test_bookmaker_list_billing_and_cache_key():
    assert odds_api.region_units("us") == 1
    assert odds_api.region_units("us,us2,us_dfs") == 3
    assert odds_api.region_units("us,eu", bookmakers=odds_api.DEFAULT_BOOKMAKERS) == 1
    assert odds_api.region_units(bookmakers=[f"b{i}" for i in range(11)]) == 2
    params, tag = odds_api._book_params("us", ["kalshi", "fanduel"])
    assert params == {"bookmakers": "fanduel,kalshi"} and "regions" not in params
    assert tag == "books-fanduel-kalshi"
    _, tag_other = odds_api._book_params("us", ["kalshi", "pinnacle"])
    assert tag != tag_other  # different book lists never share a cache file
    assert len(odds_api.DEFAULT_BOOKMAKERS) == 10


def test_player_name_matching():
    assert odds_api.normalize_name("Dennis Schröder") == "dennis schroder"
    assert odds_api.normalize_name("P.J. Washington Jr.") == "pj washington"
    assert odds_api.normalize_name("De'Andre Hunter") == "deandre hunter"
    assert odds_api.normalize_name("Karl-Anthony Towns") == "karl anthony towns"
    players = pd.DataFrame({"player_id": [1, 2, 3, 4],
                            "full_name": ["Nic Claxton", "Jalen Williams", "Jaylin Williams", "Jalen Williams"]})
    pool = pd.DataFrame({"game_id": ["G1", "G1", "G1", "G2"], "player_id": [1, 2, 3, 4]})
    odds = pd.DataFrame({"game_id": ["G1", "G1", "G2", "G1"],
                         "player_name_raw": ["Nicolas Claxton", "Jalen Williams", "Jalen Williams", "Nobody Here"]})
    m = odds_api.match_players(odds, players, pool)
    assert m.player_id.tolist()[:3] == [1, 2, 4]          # alias, and same name on different teams
    assert pd.isna(m.player_id.iloc[3])                    # unknown name stays unmatched (void)
