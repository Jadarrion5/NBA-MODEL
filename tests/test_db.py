"""Supabase writer: request shape (fake HTTP) and that the rows publish.py makes fit the real schema."""

import json

import numpy as np
import pandas as pd
import pytest

from nba_model import db, publish


class FakeResponse:
    def __init__(self, status=201, body=None):
        self.status_code = status
        self._body = body
        self.content = b"" if body is None else json.dumps(body).encode()
        self.headers = {"content-type": "application/json"} if body is not None else {}
        self.text = self.content.decode()

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses=None):
        self.headers = {}
        self.calls = []
        self.responses = list(responses or [])

    def request(self, method, url, params=None, headers=None, data=None, timeout=None):
        self.calls.append({"method": method, "url": url, "params": params, "headers": headers,
                           "body": None if data is None else json.loads(data)})
        return self.responses.pop(0) if self.responses else FakeResponse()

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"method": "GET", "url": url, "params": params, "headers": headers})
        return self.responses.pop(0)


def test_clean_makes_json_safe_values():
    row = db.records(pd.DataFrame({"a": [np.nan], "b": [np.int64(3)], "c": [pd.Timestamp("2026-12-16T01:00Z")],
                                   "d": [np.bool_(True)]}))[0]
    assert row == {"a": None, "b": 3, "c": "2026-12-16T01:00:00+00:00", "d": True}
    json.dumps(row)


def test_upsert_chunks_and_merges():
    s = FakeSession()
    sb = db.Supabase("https://x.supabase.co/", "k", session=s)
    n = sb.upsert("plays", [{"i": i} for i in range(1201)], on_conflict=db.PLAY_KEY)
    assert n == 1201 and [len(c["body"]) for c in s.calls] == [500, 500, 201]
    c = s.calls[0]
    assert c["url"] == "https://x.supabase.co/rest/v1/plays"
    assert c["params"] == {"on_conflict": db.PLAY_KEY}
    assert c["headers"]["Prefer"] == "resolution=merge-duplicates,return=minimal"
    assert s.headers["Authorization"] == "Bearer k"


def test_error_raises_with_status():
    s = FakeSession([FakeResponse(400, {"message": "column x does not exist"})])
    with pytest.raises(db.SupabaseError, match="HTTP 400"):
        db.Supabase("https://x", "k", session=s).upsert("plays", [{"x": 1}])


def test_run_lifecycle():
    s = FakeSession([FakeResponse(201, [{"run_id": 7}]), FakeResponse(204)])
    sb = db.Supabase("https://x", "k", session=s)
    assert sb.start_run("live", "2026-12-16T15:00:00Z", "v2") == 7
    sb.finish_run(7, "ok")
    assert s.calls[1]["method"] == "PATCH" and s.calls[1]["params"] == {"run_id": "eq.7"}
    assert s.calls[1]["body"]["status"] == "ok"


def test_select_pages():
    s = FakeSession([FakeResponse(200, [{"i": i} for i in range(1000)]), FakeResponse(200, [{"i": 1000}])])
    rows = db.Supabase("https://x", "k", session=s).select("teams")
    assert len(rows) == 1001 and s.calls[1]["headers"]["Range"] == "1000-1999"


def _sample_rows():
    games = pd.DataFrame({"game_id": ["0022600001"], "home_team_id": [1], "away_team_id": [2]})
    lines = pd.DataFrame({
        "game_id": ["0022600001"] * 3, "market": ["spreads", "totals", "player_points"],
        "player_id": [-1, -1, 77], "line": [-3.5, 221.5, 20.5], "bookmaker": ["pinnacle", "novig", "novig"],
        "price_a": [1.91, 1.95, 2.10], "price_b": [1.95, 1.91, 1.80],
        "p_a": [0.5, 0.48, 0.56], "p_push": [0.0, 0.0, 0.0], "p_b": [0.5, 0.52, 0.44],
        "model_only_a": [0.52, 0.47, 0.60]})
    gm = pd.DataFrame({"game_id": ["0022600001"], "exp_home_pts": [112.0], "exp_away_pts": [108.0],
                       "margin_sd": [12.0], "total_sd": [17.0]})
    pm = pd.DataFrame({"game_id": ["0022600001"], "player_id": [77], "team_id": [1], "cond": [33.0],
                       "min_sd": [5.0], "p_play": [0.97], "pts_mean": [22.0], "reb_mean": [5.0],
                       "ast_mean": [4.0], "fg3m_mean": [2.0], "stl_mean": [1.0], "blk_mean": [0.5]})
    return publish.projection_rows(lines, gm, pm, games, {1: "Home Team", 2: "Away Team"}), pm


def test_projection_rows_both_sides():
    rows, _ = _sample_rows()
    assert len(rows) == 6
    sp = rows[rows.market == "spreads"].set_index("outcome")
    assert sp.loc["Home Team", "point"] == -3.5 and sp.loc["Away Team", "point"] == 3.5
    assert sp.loc["Home Team", "model_mean"] == 4.0 and sp.loc["Away Team", "model_mean"] == -4.0
    pts = rows[rows.market == "player_points"].set_index("outcome")
    assert pts.loc["Over", "model_mean"] == 22.0
    # Over 20.5 at 2.10 with p 0.56: EV = 0.56 * 1.10 - 0.44 = 0.176, client book, a prop: flagged
    assert pts.loc["Over", "ev"] == pytest.approx(0.176) and pts.loc["Over", "flagged"]
    assert not rows[rows.market != "player_points"].flagged.any()       # game lines never flagged


def test_rows_fit_the_schema(pg):
    """Load publish.py output into the real tables to prove names and types match.

    One transaction, rolled back at the end, so the shared test database is left as it was."""
    rows, pm = _sample_rows()
    pp = publish.player_projection_rows(pm)
    sql = ["begin;",
           "insert into teams (team_id, abbreviation, city, name) values (9001, 'HMX', 'Home', 'Team'), (9002, 'AWX', 'Away', 'Team');",
           "insert into players (player_id, full_name) values (77, 'Test Player');",
           "insert into games (game_id, season, season_type, game_date, home_team_id, away_team_id) "
           "values ('0022600001', '2026-27', 'Regular Season', '2026-10-20', 9001, 9002);",
           "insert into model_runs (run_kind, data_cutoff, model_version) values ('live', now(), 'test');"]
    pp = pp.assign(team_id=9001)
    for table, df in (("projections", rows), ("player_projections", pp)):
        payload = json.dumps(db.records(df)).replace("'", "''")
        cols = ", ".join(df.columns)
        sql.append(f"insert into {table} (run_id, {cols}) select (select max(run_id) from model_runs), {cols} "
                   f"from json_populate_recordset(null::{table}, '{payload}');")
    sql += ["select count(*), count(*) filter (where flagged) from projections where game_id = '0022600001';",
            "select play_prob from player_projections where game_id = '0022600001';",
            "rollback;"]
    out = pg.psql("\n".join(sql)).stdout.split()
    assert out == ["6|1", "0.9700"]
    assert pg.scalar("select count(*) from teams where team_id = 9001") == "0"     # rolled back


def test_clean_sends_whole_floats_as_integers():
    from nba_model.db import clean
    assert clean(117.0) == 117 and isinstance(clean(117.0), int)
    assert clean(np.float64(0.5)) == 0.5 and clean(float("nan")) is None


def test_only_tested_markets_are_flagged():
    """DECISIONS 68: a market without fitted model + market weights is shown, never flagged."""
    rows, _ = _sample_rows()
    assert rows[rows.market == "player_points"].flagged.any()
    games = pd.DataFrame({"game_id": ["0022600001"], "home_team_id": [1], "away_team_id": [2]})
    lines = pd.DataFrame({
        "game_id": ["0022600001"] * 2, "market": ["player_points", "player_threes"],
        "player_id": [77, 77], "line": [20.5, 1.5], "bookmaker": ["novig", "novig"],
        "price_a": [2.10, 2.10], "price_b": [1.80, 1.80], "p_a": [0.56, 0.56], "p_push": [0.0, 0.0],
        "p_b": [0.44, 0.44], "model_only_a": [0.60, 0.60]})
    gm = pd.DataFrame({"game_id": ["0022600001"], "exp_home_pts": [112.0], "exp_away_pts": [108.0],
                       "margin_sd": [12.0], "total_sd": [17.0]})
    pm = pd.DataFrame({"game_id": ["0022600001"], "player_id": [77], "team_id": [1], "cond": [33.0],
                       "min_sd": [5.0], "p_play": [0.97], "pts_mean": [22.0], "reb_mean": [5.0],
                       "ast_mean": [4.0], "fg3m_mean": [2.0], "stl_mean": [1.0], "blk_mean": [0.5]})
    rows = publish.projection_rows(lines, gm, pm, games, {1: "H", 2: "A"}, tested={"player_points"})
    over = rows[rows.outcome == "Over"].set_index("market")
    assert over.loc["player_points", "flagged"] and not over.loc["player_threes", "flagged"]
    assert over.loc["player_threes", "ev"] == pytest.approx(0.176)        # still shown with its EV


def test_select_pages_in_key_order():
    """Paged reads must ask for a fixed order, or Postgres may skip or repeat rows between pages
    (a Dec 17 read of odds_snapshots missed closing prices)."""
    s = FakeSession([FakeResponse(200, [{"i": i} for i in range(1000)]), FakeResponse(200, [])])
    db.Supabase("https://x", "k", session=s).select("odds_snapshots", game_id="eq.1")
    assert all(c["params"]["order"] == "id" for c in s.calls)
    assert set(db.ORDER_BY) >= {"plays", "projections", "player_projections", "odds_snapshots", "games"}
    s2 = FakeSession([FakeResponse(200, [])])
    db.Supabase("https://x", "k", session=s2).select("model_runs", order="run_id.desc")
    assert s2.calls[0]["params"]["order"] == "run_id.desc"          # an explicit order wins


def test_flag_needs_a_price_as_good_as_the_other_books():
    """DECISIONS 75: same prop and line, judged per side against the best non-client price."""
    games = pd.DataFrame({"game_id": ["0022600001"], "home_team_id": [1], "away_team_id": [2]})
    _, pm = _sample_rows()
    pm = pd.concat([pm.assign(player_id=i) for i in (1, 2, 3, 4)], ignore_index=True)
    gm = pd.DataFrame({"game_id": ["0022600001"], "exp_home_pts": [112.0], "exp_away_pts": [108.0],
                       "margin_sd": [12.0], "total_sd": [17.0]})
    rows = [(1, 20.5, "novig", 2.00), (1, 20.5, "draftkings", 2.05), (1, 20.5, "fanduel", 1.95),   # worse than one book
            (2, 20.5, "novig", 2.05), (2, 20.5, "draftkings", 2.05),                               # equal: fine
            (3, 20.5, "novig", 2.00), (3, 21.5, "draftkings", 2.30),                               # other line: not compared
            (4, 20.5, "novig", 2.00), (4, 20.5, "kalshi", 2.10)]                                   # client's own book: not a reference
    lines = pd.DataFrame(rows, columns=["player_id", "line", "bookmaker", "price_a"]).assign(
        game_id="0022600001", market="player_points", price_b=1.80, p_a=0.56, p_push=0.0, p_b=0.44, model_only_a=0.6)
    lines.index = range(50, 50 + len(lines))                       # rows must line up whatever the index
    out = publish.projection_rows(lines, gm, pm, games, {1: "H", 2: "A"}, tested={"player_points"})
    over = out[(out.outcome == "Over")]
    flagged = set(zip(over[over.flagged].player_id, over[over.flagged].bookmaker))
    assert flagged == {(2, "novig"), (3, "novig"), (4, "novig"), (4, "kalshi")}
    assert over[(over.player_id == 1) & (over.bookmaker == "novig")].ev.iloc[0] > 0.03   # still shown with its EV
