"""www.nba.com parser: same rows as the stats.nba.com history (fixtures saved from real pages, Dec 16)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from nba_model import history, nba_web

FIX = Path(__file__).parent / "fixtures"
LOCAL = Path(__file__).resolve().parents[1] / "data" / "intermediate"


def game():
    return json.loads((FIX / "nba_web_game_0022600341.json").read_text())


def test_parse_day():
    cards = json.loads((FIX / "nba_web_day_2026-12-14.json").read_text())
    g = nba_web.parse_day(cards, "2026-12-14")
    assert list(g.columns) == history.GAME_COLUMNS
    assert len(g) == 11 and (g.status == "final").all() and g.season.eq("2026-27").all()
    assert g.tipoff_utc.notna().all() and str(g.tipoff_utc.dt.tz) == "UTC"


def test_parse_day_scheduled_has_no_score():
    cards = [{"gameId": "0022600368", "seasonYear": "2026-27", "gameStatus": 1, "gameStatusText": "7:00 pm ET",
              "gameTimeUtc": "2026-12-17T00:00:00Z", "homeTeam": {"teamId": 1, "score": 0},
              "awayTeam": {"teamId": 2, "score": 0}}]
    g = nba_web.parse_day(cards, "2026-12-16")
    assert g.status[0] == "scheduled" and pd.isna(g.home_score[0])


def test_parse_game_uses_total_turnovers():
    players, names, teams = nba_web.parse_game(game())
    assert len(players) == len(names) > 20
    assert list(teams.columns) == ["game_id", "team_id", "is_home", "minutes", "pts"] + history.BOX_STATS
    assert teams.tov.tolist() == [17, 14]               # box totals say 16 and 13; plus one team turnover each
    assert teams.pts.tolist() == [g["score"] for g in (game()["homeTeam"], game()["awayTeam"])]


@pytest.mark.skipif(not (LOCAL / "player_game_stats.parquet").exists(), reason="local history not built")
def test_matches_stats_nba_history():
    players, _, teams = nba_web.parse_game(game())
    teams = history.add_team_ratings(teams)
    players = history.add_usage(players, teams)
    old_t = pd.read_parquet(LOCAL / "team_game_stats.parquet").query("game_id == '0022600341'")
    old_p = pd.read_parquet(LOCAL / "player_game_stats.parquet").query("game_id == '0022600341'")
    key_t, key_p = ["game_id", "team_id"], ["game_id", "player_id"]
    pd.testing.assert_frame_equal(teams.set_index(key_t).sort_index()[old_t.columns.drop(key_t)],
                                  old_t.set_index(key_t).sort_index(), check_dtype=False, atol=0.011)
    cols = [c for c in old_p.columns if c not in key_p + ["dnp_reason"]]
    pd.testing.assert_frame_equal(players.set_index(key_p).sort_index()[cols],
                                  old_p.set_index(key_p).sort_index()[cols], check_dtype=False, atol=0.011)
