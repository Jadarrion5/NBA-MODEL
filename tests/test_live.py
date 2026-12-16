"""Live job pieces: roster rules, the leakage guard and the saved model + market weights."""

import json

import pandas as pd
import pytest

from nba_model import backtest as B, live


def _games(n, team=1, opp=2, start="2026-11-01", season="2026-27"):
    d = pd.date_range(start, periods=n, freq="2D")
    return pd.DataFrame({"game_id": [f"00226{i:05d}" for i in range(n)], "season": season,
                         "game_date": d.date, "home_team_id": team, "away_team_id": opp, "status": "final"})


def test_roster_keeps_recent_players_of_this_team_only():
    g = _games(14)
    rows = []
    for i, gid in enumerate(g.game_id[:12]):
        rows.append((gid, 10, 1))                      # regular: every game
        if i < 2:
            rows.append((gid, 11, 1))                  # only in the first 2 games: outside the last 10
        if i == 11:
            rows.append((gid, 12, 2))                  # traded to team 2 in game 11
    for i, gid in enumerate(g.game_id[:10]):
        rows.append((gid, 12, 1))
    ps = pd.DataFrame(rows, columns=["game_id", "player_id", "team_id"])
    today = g.iloc[[13]].assign(status="scheduled")
    r = live.roster_rows(g, ps, today)
    assert set(r[r.team_id == 1].player_id) == {10}
    assert set(r[r.team_id == 2].player_id) == {12}


def test_project_day_refuses_results_from_the_day():
    g = _games(3)
    day = g.game_date.iloc[-1]
    hist = {"games": g, "team_game_stats": pd.DataFrame({"game_id": [g.game_id.iloc[-1]]}),
            "player_game_stats": pd.DataFrame({"game_id": [g.game_id.iloc[0]]})}
    with pytest.raises(ValueError, match="box scores dated"):
        live.project_day(hist, day, pd.DataFrame())


def test_params_blender(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"blend": {"player_points": [0.25, 0.9, 0.0]}, "fitted_on": "test"}))
    params = live.Params.load(p)
    assert params.blender("player_points") == B.Blend(0.25, 0.9, 0.0)
    assert params.blender("player_rebounds") == B.Blend()          # no weights: the market alone
    assert live.Params.load(tmp_path / "missing.json").blend == {}


def test_shipped_params_cover_the_backtest_prop_markets():
    params = live.Params.load()
    assert {"player_points", "player_points_rebounds_assists"} <= set(params.blend)
