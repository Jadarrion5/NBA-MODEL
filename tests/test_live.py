"""Live job pieces: roster rules, the leakage guard and the saved model + market weights."""

import json

import numpy as np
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
    # player 11 is back from a long absence: kept off unless a prop or the report says he plays
    assert 11 in set(live.team_players(g, ps, today).player_id)
    r = live.roster_rows(g, ps, today, extra={(1, 11), (2, 99)})
    assert set(r[r.team_id == 1].player_id) == {10, 11}
    assert set(r[r.team_id == 2].player_id) == {12, 99}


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


def test_stored_odds_takes_the_last_pull_and_adds_home_team():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_live

    class FakeDb:
        def select(self, table, columns, **filters):
            assert table == "odds_snapshots" and filters["game_id"] == "in.(0022600013)"
            row = {"event_id": "e1", "game_id": "0022600013", "bookmaker": "fanduel", "book_updated_at": None,
                   "market": "spreads", "outcome": "Boston Celtics", "player_id": None, "player_name_raw": None,
                   "point": "-3.5", "price_decimal": "1.9091"}
            return [{**row, "snapshot_at": "2026-12-16T15:00:00+00:00"},
                    {**row, "snapshot_at": "2026-12-16T21:00:00+00:00", "point": "-4.5"}]

    g = _games(14, team=1, opp=2).assign(game_id=lambda d: [f"00226{i:05d}" for i in range(len(d))])
    teams = pd.DataFrame({"team_id": [1, 2], "city": ["Boston", "LA"], "name": ["Celtics", "Clippers"]})
    hist = {"games": g, "teams": teams}
    o = run_live.stored_odds(FakeDb(), hist, g.game_date.iloc[13])
    assert len(o) == 1 and o.point.iloc[0] == -4.5 and o.home_team.iloc[0] == "Boston Celtics"


def test_soon_events_and_stored_odds_per_game_and_market():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_live

    now = pd.Timestamp.now(tz="UTC")
    ev = pd.DataFrame({"id": ["a", "b", "c"], "commence_time": [now + pd.Timedelta(minutes=m) for m in (-5, 30, 90)]})
    assert run_live.soon_events(ev, 60).id.tolist() == ["b"]

    class FakeDb:
        def select(self, table, columns, **filters):
            base = {"event_id": "e1", "game_id": "0022600013", "bookmaker": "fanduel", "book_updated_at": None,
                    "outcome": "Over", "player_id": None, "player_name_raw": None, "price_decimal": "1.9"}
            return [{**base, "market": "totals", "point": "220.5", "snapshot_at": "2026-12-16T16:00:00Z"},
                    {**base, "market": "totals", "point": "222.5", "snapshot_at": "2026-12-16T23:45:00Z"},
                    {**base, "market": "player_points", "player_id": 7, "point": "20.5",
                     "snapshot_at": "2026-12-16T16:00:00Z"}]   # props not refreshed by the near-tip pull

    g = _games(14, team=1, opp=2)
    teams = pd.DataFrame({"team_id": [1, 2], "city": ["Boston", "LA"], "name": ["Celtics", "Clippers"]})
    o = run_live.stored_odds(FakeDb(), {"games": g, "teams": teams}, g.game_date.iloc[13])
    assert sorted(zip(o.market, o.point)) == [("player_points", 20.5), ("totals", 222.5)]


def test_full_run_today_ignores_close_runs_and_other_days():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_live

    class FakeDb:
        def __init__(self, runs):
            self.runs = runs

        def select(self, table, columns, **filters):
            return self.runs

    day = pd.Timestamp("2026-12-16")
    assert not run_live.full_run_today(FakeDb([{"params": {"date": "2026-12-16", "mode": "close"}},
                                               {"params": {"date": "2026-12-15", "mode": "full"}}]), day)
    assert run_live.full_run_today(FakeDb([{"params": {"date": "2026-12-16"}}]), day)   # before modes existed


def test_tracked_plays_one_per_player_market():
    """DECISIONS 68: the Tracker logs one play per game, market and player, the best EV across
    platforms and lines, and never pick'em rows."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_live

    f = pd.DataFrame({
        "game_id": ["g1"] * 5, "market": ["player_points"] * 4 + ["player_points_rebounds_assists"],
        "player_id": [7, 7, 7, 7, 7], "point": [20.5, 20.5, 21.5, 20.5, 30.5],
        "bookmaker": ["novig", "courtside", "novig", "prizepicks", "novig"],
        "ev": [0.04, 0.06, 0.05, np.nan, 0.035]})
    t = run_live.tracked_plays(f).set_index("market")
    assert len(t) == 2 and t.loc["player_points", "bookmaker"] == "courtside"
    assert "prizepicks" not in set(t.bookmaker)


def test_top_up_start_refetches_a_night_with_one_game_final():
    """Dec 16 bug: a near-tip run stored one game of the night as final, so the next day's run
    started from Dec 17 and never fetched the other box scores (nothing was graded)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_live

    g = pd.DataFrame({"game_date": ["2026-12-15", "2026-12-16", "2026-12-16", "2026-12-17", "2026-12-01"],
                      "status": ["final", "final", "live", "scheduled", "scheduled"]})
    assert run_live.top_up_start(g, "2026-12-17") == pd.Timestamp("2026-12-16")
    # all finished: the day after the last final; an old stuck game (Dec 1) is outside the lookback
    g2 = g.assign(status=["final", "final", "final", "scheduled", "scheduled"])
    assert run_live.top_up_start(g2, "2026-12-17") == pd.Timestamp("2026-12-17")


def test_settle_skips_final_games_without_box_scores():
    """Dec 16 bug: a near-tip run saw an early game go final before its box score was fetched
    and voided every play in it. Such games wait for the next run."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_live

    class FakeDb:
        def __init__(self):
            self.updates = []

        def select(self, table, columns="*", **filters):
            assert table == "plays"
            return [{"id": 1, "game_id": "g1", "market": "player_points", "outcome": "Over", "player_id": 7,
                     "point": 8.5, "price_taken_decimal": 1.9, "result": "pending"}]

        def update(self, *a, **k):
            self.updates.append((a, k))

        def delete(self, *a, **k):
            pass

    hist = {"games": pd.DataFrame({"game_id": ["g1"], "game_date": [pd.Timestamp.now().date()], "status": ["final"],
                                   "tipoff_utc": [pd.Timestamp.now(tz="UTC")]}),
            "player_game_stats": pd.DataFrame({"game_id": ["other"], "player_id": [7]})}
    sb = FakeDb()
    run_live.settle_pending(sb, hist)
    assert sb.updates == []


def test_report_availability_uses_only_earlier_box_scores():
    """DECISIONS 72: the backtest roster at decision time. Out on the report: left off.
    Questionable after a long absence: added back. A box score dated on or after the day
    (here a trade to team 2 on game 12) is never used."""
    g = _games(14)
    rows = [(gid, 10, 1) for gid in g.game_id[:13]] + [(gid, 13, 1) for gid in g.game_id[:12]]
    rows += [(gid, 11, 1) for gid in g.game_id[:2]]                   # long absence after game 1
    rows += [(g.game_id.iloc[12], 14, 1)] + [(g.game_id.iloc[13], 14, 2)]   # moves to team 2 on day 13
    rows += [(gid, 14, 1) for gid in g.game_id[:12]]
    ps = pd.DataFrame(rows, columns=["game_id", "player_id", "team_id"])
    day = g.iloc[[12]]
    inj = pd.DataFrame({"game_id": [day.game_id.iloc[0]] * 2, "player_id": [13, 11],
                        "status": ["Out", "Questionable"]})
    a = live.report_availability(g, ps, day, None, inj)
    assert set(a.player_id) == {10, 11, 14}                           # 13 out, 11 back, 14 still team 1
    assert set(a[a.player_id == 14].team_id) == {1}


def test_tracked_game_lines_use_the_model_alone():
    """DECISIONS 78: one side per game and market on the client's priced platforms, by the model's
    own probability at 3% EV or more; props, other books and pick'em apps are left out."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_live

    p = pd.DataFrame({
        "game_id": ["g1"] * 7, "player_id": [None] * 6 + [7],
        "market": ["spreads", "spreads", "spreads", "h2h", "h2h", "totals", "player_points"],
        "outcome": ["A", "A", "B", "A", "A", "Over", "Over"],
        "point": [4.5, 4.5, -4.5, np.nan, np.nan, 220.0, 20.5],
        "bookmaker": ["novig", "kalshi", "novig", "pinnacle", "courtside", "novig", "novig"],
        "model_prob": [0.5] * 7, "model_only_prob": [0.56, 0.56, 0.44, 0.60, 0.40, 0.48, 0.70],
        "push_prob": [0, 0, 0, 0, 0, 0.04, 0], "market_price_decimal": [1.95, 2.00, 1.95, 2.5, 2.6, 2.08, 2.0],
        "ev": [0.0] * 7, "flagged": [False] * 7})
    t = run_live.tracked_game_lines(p).set_index("market")
    assert set(t.index) == {"spreads", "h2h", "totals"}
    assert t.loc["spreads", "bookmaker"] == "kalshi" and t.loc["spreads", "ev"] == pytest.approx(0.12)
    assert t.loc["h2h", "bookmaker"] == "courtside" and t.loc["h2h", "ev"] == pytest.approx(0.04)
    assert t.loc["totals", "ev"] == pytest.approx(0.48 * 2.08 + 0.04 - 1)
    assert "g1" in set(run_live.play_rows(t.reset_index()).game_id)
