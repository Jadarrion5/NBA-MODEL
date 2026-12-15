"""Parsers and formulas in nba_model.history. Offline: small hand-made responses
shaped like the real ones. Expected numbers were worked out by hand."""

import pandas as pd
import pytest

from nba_model import history


# --- minutes -------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("45:15", 45.25), ("0:30", 0.5), ("PT36M06.00S", 36.1), ("", 0.0), (None, 0.0),
])
def test_parse_minutes(raw, expected):
    assert history.parse_minutes(raw) == expected


def test_parse_minutes_rejects_unknown_format():
    with pytest.raises(ValueError):
        history.parse_minutes("45 min")


# --- schedule --------------------------------------------------------------------

def _game(gid, status=3, text="Final", utc="2026-01-11T00:30:00Z", if_nec="false", hs=110, as_=100,
          est="2026-01-10T19:30:00Z"):
    return {"gameId": gid, "gameStatus": status, "gameStatusText": text,
            "gameDateEst": "2026-01-10T00:00:00Z", "gameDateTimeUTC": utc, "gameDateTimeEst": est,
            "ifNecessary": if_nec,
            "homeTeam": {"teamId": 1, "teamCity": "City A", "teamName": "Alphas", "teamTricode": "TSA", "score": hs},
            "awayTeam": {"teamId": 2, "teamCity": "City B", "teamName": "Betas", "teamTricode": "TSB", "score": as_}}


def test_parse_schedule():
    data = {"leagueSchedule": {"gameDates": [{"games": [
        _game("0012500001"),                                          # preseason: dropped
        _game("0022500001"),                                          # regular, final
        _game("0022500002", status=1, text="PPD", hs=0, as_=0),       # postponed
        _game("0022500003", status=1, text="TBD", utc="2026-01-10T05:00:00Z",
              est="2026-01-10T00:00:00Z"),                            # time not set yet
        _game("0022500004", utc="2026-01-11T00:00:00Z", est="2026-01-10T19:00:00Z"),  # 7 pm EST
        _game("0042500107", status=1, text="", if_nec="true"),        # unplayed if-necessary: dropped
        _game("0052500001"),                                          # play-in
        _game("0062500001"),                                          # NBA Cup final: dropped
    ]}]}}
    games, teams = history.parse_schedule(data, "2025-26")
    assert games.game_id.tolist() == ["0022500001", "0022500002", "0022500003", "0022500004", "0052500001"]
    g = games.set_index("game_id")
    assert g.loc["0022500001", "status"] == "final"
    assert g.loc["0022500001", "home_score"] == 110
    assert g.loc["0022500001", "tipoff_utc"] == pd.Timestamp("2026-01-11 00:30", tz="UTC")
    assert g.loc["0022500002", "status"] == "postponed"
    assert pd.isna(g.loc["0022500002", "home_score"])
    assert pd.isna(g.loc["0022500003", "tipoff_utc"])
    # Midnight UTC is a real 7:00 pm Eastern tip-off, not a missing time.
    assert g.loc["0022500004", "tipoff_utc"] == pd.Timestamp("2026-01-11 00:00", tz="UTC")
    assert g.loc["0052500001", "season_type"] == "PlayIn"
    assert sorted(teams.team_id) == [1, 2]
    assert teams.conference.isna().all()   # not in the schedule; never guessed


# --- team ratings --------------------------------------------------------------

def _team_rows():
    base = dict(game_id="G1", minutes=240.0, fg3m=10, fg3a=30, ftm=0, reb=0, ast=0, stl=0, blk=0, pf=0)
    a = dict(base, team_id=1, is_home=True, pts=113, fga=80, fgm=38, fta=30, oreb=6, dreb=39, tov=11)
    b = dict(base, team_id=2, is_home=False, pts=105, fga=85, fgm=40, fta=20, oreb=10, dreb=35, tov=14)
    return pd.DataFrame([a, b])


def test_team_ratings_match_hand_calculation():
    # Team estimate: 80 + 0.4*30 - 1.07 * 6/41 * 42 + 11 = 96.42341
    # Opp estimate:  85 + 0.4*20 - 1.07 * 10/49 * 45 + 14 = 97.17347
    # Possessions = 96.79844; pace = 96.80; ORtg A = 116.74; DRtg A = 108.47
    out = history.add_team_ratings(_team_rows()).set_index("team_id")
    assert out.loc[1, "possessions"] == 96.80
    assert out.loc[2, "possessions"] == 96.80
    assert out.loc[1, "pace"] == 96.80
    assert out.loc[1, "off_rating"] == 116.74
    assert out.loc[1, "def_rating"] == 108.47
    assert out.loc[2, "off_rating"] == 108.47


def test_team_ratings_fix_under_reported_team_minutes():
    # Real case 0022600231: the official log gave one team 168 minutes instead of 240.
    rows = _team_rows()
    rows.loc[rows.team_id == 2, "minutes"] = 168.0
    out = history.add_team_ratings(rows).set_index("team_id")
    assert (out.minutes == 240.0).all()
    assert out.loc[2, "pace"] == 96.80


def test_team_ratings_refuse_incomplete_games():
    with pytest.raises(ValueError, match="exactly two"):
        history.add_team_ratings(_team_rows().head(1))


# --- player box ----------------------------------------------------------------

def _player(pid, pos, minutes, comment="", **stats):
    s = {"minutes": minutes, "points": 0, "fieldGoalsMade": 0, "fieldGoalsAttempted": 0,
         "threePointersMade": 0, "threePointersAttempted": 0, "freeThrowsMade": 0,
         "freeThrowsAttempted": 0, "reboundsOffensive": 0, "reboundsDefensive": 0,
         "reboundsTotal": 0, "assists": 0, "steals": 0, "blocks": 0, "turnovers": 0,
         "foulsPersonal": 0, "plusMinusPoints": 0}
    s.update(stats)
    return {"personId": pid, "firstName": "First", "familyName": f"Last{pid}",
            "position": pos, "comment": comment, "statistics": s}


def test_parse_box_starters_and_dnp():
    data = {"boxScoreTraditional": {"gameId": "G1",
            "homeTeam": {"teamId": 1, "players": [
                _player(10, "F", "36:00", points=20),
                _player(11, "", "12:30", points=4),
                _player(12, "", "", comment="DNP - Coach's Decision")]},
            "awayTeam": {"teamId": 2, "players": [_player(20, "G", "40:00", points=30)]}}}
    rows, names = history.parse_box(data)
    r = rows.set_index("player_id")
    assert r.loc[10, "started"] and not r.loc[11, "started"]
    assert r.loc[11, "minutes"] == 12.5 and r.loc[11, "played"]
    assert not r.loc[12, "played"] and r.loc[12, "dnp_reason"] == "DNP - Coach's Decision"
    assert r.loc[20, "team_id"] == 2
    assert names.set_index("player_id").loc[10, "full_name"] == "First Last10"


def test_usage_matches_hand_calculation():
    # (16 + 0.44*6 + 4) * (240/5) / (36 * (80 + 0.44*30 + 11)) = 1086.72 / 3751.2 = 0.2897
    player = pd.DataFrame([
        dict(game_id="G1", player_id=10, team_id=1, started=True, played=True, dnp_reason=None,
             minutes=36.0, pts=20, fgm=7, fga=16, fg3m=2, fg3a=6, ftm=4, fta=6, oreb=1, dreb=5,
             reb=6, ast=3, stl=1, blk=0, tov=4, pf=2, plus_minus=5),
        dict(game_id="G1", player_id=12, team_id=1, started=False, played=False,
             dnp_reason="DNP", minutes=0.0, pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0,
             oreb=0, dreb=0, reb=0, ast=0, stl=0, blk=0, tov=0, pf=0, plus_minus=0),
    ])
    team = pd.DataFrame([dict(game_id="G1", team_id=1, minutes=240.0, fga=80, fta=30, tov=11)])
    out = history.add_usage(player, team).set_index("player_id")
    assert out.loc[10, "usage_pct"] == 0.2897
    assert pd.isna(out.loc[12, "usage_pct"])
