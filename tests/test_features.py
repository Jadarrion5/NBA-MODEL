"""Feature builder: hand-checked values and the leakage tests.

Uses a small made-up league (3 teams, 2 seasons) so every number can be checked.
"""

import numpy as np
import pandas as pd
import pytest

from nba_model import features as F
from nba_model import history

BOX = history.BOX_STATS


def make_league(seed=0):
    """3 teams, round-robin games every 2 days over two seasons, plus one future game."""
    rng = np.random.default_rng(seed)
    teams = [1, 2, 3]
    pairs = [(1, 2), (2, 3), (3, 1)]
    games, team_rows, player_rows = [], [], []
    dates = list(pd.date_range("2024-10-20", periods=12, freq="2D")) + \
        list(pd.date_range("2025-10-20", periods=6, freq="2D"))
    for i, d in enumerate(dates):
        home, away = pairs[i % 3]
        season = "2024-25" if d.year == 2024 or d.month < 9 else "2025-26"
        gid = f"G{i:03d}"
        team_box = {}
        for t in (home, away):
            players = []
            for k in range(3):   # 3 players per team, ids t*10 + k
                m = float(rng.integers(10, 40))
                s = {c: int(rng.integers(0, 10)) for c in BOX}
                s["fga"] = s["fgm"] + int(rng.integers(0, 8))
                s["reb"] = s["oreb"] + s["dreb"]
                pts = 2 * s["fgm"] + s["ftm"]
                players.append(dict(game_id=gid, player_id=t * 10 + k, team_id=t, started=k < 2,
                                    played=True, dnp_reason=None, minutes=m, pts=pts,
                                    plus_minus=0, **s))
            player_rows += players
            pdf = pd.DataFrame(players)
            team_box[t] = dict(game_id=gid, team_id=t, is_home=t == home,
                               minutes=pdf.minutes.sum(), pts=pdf.pts.sum(),
                               **{c: pdf[c].sum() for c in BOX})
        team_rows += team_box.values()
        games.append(dict(game_id=gid, season=season, season_type="Regular Season",
                          game_date=d.date(), home_team_id=home, away_team_id=away, status="final"))
    games.append(dict(game_id="FUTURE", season="2025-26", season_type="Regular Season",
                      game_date=pd.Timestamp("2025-11-15").date(), home_team_id=1,
                      away_team_id=2, status="scheduled"))
    games = pd.DataFrame(games)
    team_stats = history.add_team_ratings(pd.DataFrame(team_rows))
    player_stats = history.add_usage(pd.DataFrame(player_rows), team_stats)
    return games, team_stats, player_stats


@pytest.fixture(scope="module")
def league():
    return make_league()


# --- leakage -------------------------------------------------------------------

def test_features_only_use_earlier_dates(league):
    games, ts, ps = league
    for f in (F.team_features(games, ts), F.player_features(games, ps)):
        used = f.dropna(subset=["src_date"])
        assert len(used) > 0
        assert (pd.to_datetime(used.src_date) < pd.to_datetime(used.game_date)).all()


@pytest.mark.parametrize("cut", [3, 9, 14])
def test_changing_a_game_never_changes_earlier_or_same_day_features(league, cut):
    """Inflate every stat of game number `cut` and everything after it. Features of
    games up to and including that date must not move."""
    games, ts, ps = league
    cut_date = pd.Timestamp(games.game_date.iloc[cut])
    later = set(games.game_id[pd.to_datetime(games.game_date) >= cut_date])

    ts2, ps2 = ts.copy(), ps.copy()
    for df in (ts2, ps2):
        mask = df.game_id.isin(later)
        for c in ["pts", "minutes", "fga", "possessions"] if "possessions" in df else ["pts", "minutes", "fga", "reb"]:
            df.loc[mask, c] = df.loc[mask, c] * 3 + 7
    ps2.loc[ps2.game_id.isin(later), "usage_pct"] = 0.99

    for build, a, b in ((F.team_features, ts, ts2), (F.player_features, ps, ps2)):
        before = build(games, a)
        after = build(games, b)
        keep = pd.to_datetime(before.game_date) <= cut_date
        pd.testing.assert_frame_equal(before[keep].reset_index(drop=True),
                                      after[keep].reset_index(drop=True))
        # Sanity check that the change does reach later games.
        assert not before[~keep].equals(after[~keep])


# --- values ----------------------------------------------------------------------

def test_team_season_numbers_match_hand_sums(league):
    games, ts, _ = league
    f = F.team_features(games, ts)
    row = f[(f.game_id == "G006") & (f.team_id == 1)].iloc[0]
    prior_ids = games.game_id[(pd.to_datetime(games.game_date) < pd.Timestamp(row.game_date))
                              & (games.season == "2024-25")]
    mine = ts[ts.game_id.isin(prior_ids) & (ts.team_id == 1)]
    theirs = ts[ts.game_id.isin(mine.game_id) & (ts.team_id != 1)]
    assert row.season_games == len(mine) == 4
    assert row.season_off_rating == pytest.approx(100 * mine.pts.sum() / mine.possessions.sum())
    assert row.season_def_rating == pytest.approx(100 * theirs.pts.sum() / mine.possessions.sum())


def test_season_numbers_reset_but_recent_form_carries_over(league):
    games, ts, _ = league
    f = F.team_features(games, ts)
    first_new = f[(f.season == "2025-26")].groupby("team_id").head(1)
    assert (first_new.season_games == 0).all()
    assert first_new.season_off_rating.isna().all()
    assert first_new[f"l{F.TEAM_WINDOW}_off_rating"].notna().all()
    assert (first_new.rest_days == F.REST_CAP).all()


def test_rest_and_back_to_back(league):
    games, ts, _ = league
    f = F.team_features(games, ts)
    # Teams play every 4 or 6 days in this league; the future game follows a long gap.
    played = f[(f.season == "2024-25") & (f.game_date > pd.Timestamp("2024-10-25").date())]
    assert set(played.rest_days) <= {2.0, 4.0, 6.0}
    assert not played.back_to_back.any()
    fut = f[f.game_id == "FUTURE"]
    assert len(fut) == 2 and fut.src_date.notna().all()   # future games get features too


def test_missing_rotation_counts_absent_regulars(league):
    games, ts, ps = league
    # Player 10 (team 1) sits out team 1's 5th game.
    team1_games = ps[ps.team_id == 1].drop_duplicates("game_id").game_id.tolist()
    target = team1_games[4]
    ps2 = ps[~((ps.player_id == 10) & (ps.game_id == target))]
    m = F.missing_rotation(games, ps2).set_index(["game_id", "team_id"])
    assert m.loc[(target, 1), "missing_players"] == 1
    prior = ps2[(ps2.player_id == 10) & ps2.game_id.isin(team1_games[:4])].tail(10)
    assert m.loc[(target, 1), "missing_min"] == pytest.approx(prior.minutes.mean())
    assert m.loc[(target, 1), "missing_usage_min"] > 0
    # The other team in that game and team 1's previous game have nobody missing.
    other = games.set_index("game_id").loc[target]
    opp = other.away_team_id if other.home_team_id == 1 else other.home_team_id
    assert m.loc[(target, opp), "missing_players"] == 0
    assert m.loc[(team1_games[3], 1), "missing_players"] == 0


def test_missing_rotation_uses_only_earlier_games(league):
    games, ts, ps = league
    base = F.missing_rotation(games, ps)
    cut = pd.Timestamp(games.game_date.iloc[8])
    later = set(games.game_id[pd.to_datetime(games.game_date) >= cut])
    ps2 = ps.copy()
    ps2.loc[ps2.game_id.isin(later), "minutes"] *= 2
    again = F.missing_rotation(games, ps2)
    keep = base.game_id.map(games.set_index("game_id").game_date).pipe(pd.to_datetime) <= cut
    pd.testing.assert_frame_equal(base[keep].reset_index(drop=True), again[keep].reset_index(drop=True))


def test_missing_rotation_ignores_last_season_and_departed_players(league):
    games, ts, ps = league
    team1 = ps[ps.team_id == 1].drop_duplicates("game_id").game_id.tolist()
    season = games.set_index("game_id").season
    first_new = next(g for g in team1 if season[g] == "2025-26")
    # Player 12 is gone at the start of the new season: not "missing" from last season's rotation.
    ps2 = ps[~((ps.player_id == 12) & ps.game_id.map(season).eq("2025-26"))]
    m = F.missing_rotation(games, ps2).set_index(["game_id", "team_id"])
    assert m.loc[(first_new, 1), "missing_players"] == 0
    # Player 11 moves to team 2 mid-season: after his first game there, not missing for team 1.
    team2 = ps[ps.team_id == 2].drop_duplicates("game_id").game_id.tolist()
    move = team2[3]
    move_date = games.set_index("game_id").game_date[move]
    gd = ps.game_id.map(games.set_index("game_id").game_date)
    ps3 = ps[~((ps.player_id == 11) & (gd >= move_date))]
    moved = ps[(ps.player_id == 21) & (ps.game_id == move)].assign(player_id=11)
    ps3 = pd.concat([ps3, moved], ignore_index=True)
    m3 = F.missing_rotation(games, ps3).set_index(["game_id", "team_id"])
    after = [g for g in team1 if games.set_index("game_id").game_date[g] > move_date
             and season[g] == season[move]]
    assert after and all(m3.loc[(g, 1), "missing_players"] == 0 for g in after)


def test_player_rates_and_absence(league):
    games, ts, ps = league
    # Remove player 10 from one game: he "misses" it.
    missed = ps[(ps.player_id == 10)].game_id.iloc[3]
    ps2 = ps[~((ps.player_id == 10) & (ps.game_id == missed))]
    f = F.player_features(games, ps2)
    p = f[f.player_id == 10].reset_index(drop=True)
    i = p.index[p.game_id == ps2[ps2.player_id == 10].game_id.iloc[3]][0]
    assert p.loc[i, "team_games_missed"] == 1
    assert p.loc[i - 1, "team_games_missed"] == 0

    prior = ps2[(ps2.player_id == 10) & ps2.game_id.isin(p.game_id.iloc[:i])].tail(5)
    assert p.loc[i, "l5_min_avg"] == pytest.approx(prior.minutes.mean())
    assert p.loc[i, "l5_pts_per36"] == pytest.approx(36 * prior.pts.sum() / prior.minutes.sum())


def test_travel_from_previous_venue():
    games = pd.DataFrame({
        "game_id": ["A", "B", "C", "D"], "season": ["2024-25"] * 3 + ["2025-26"],
        "game_date": pd.to_datetime(["2024-11-01", "2024-11-03", "2024-11-05", "2025-10-25"]).date,
        "home_team_id": [1, 2, 1, 2], "away_team_id": [2, 1, 2, 1]})
    arenas = pd.DataFrame({"team_id": [1, 2], "latitude": [40.7506, 34.0431],
                           "longitude": [-73.9936, -118.2672]})          # New York, Los Angeles
    t = F._travel(games, arenas).set_index(["game_id", "team_id"])
    assert t.loc[("A", 1), "travel_km"] == 0 and t.loc[("A", 2), "travel_km"] == 0   # first game
    assert t.loc[("B", 1), "travel_km"] == pytest.approx(3936, abs=15)               # NY to LA
    assert t.loc[("B", 2), "travel_km"] == pytest.approx(3936, abs=15)               # flew home from NY
    assert t.loc[("C", 1), "travel_km"] == pytest.approx(3936, abs=15)               # back to NY
    assert t.loc[("B", 1), "tz_shift"] == pytest.approx(-2.95, abs=0.01)              # flew west
    assert t.loc[("D", 1), "travel_km"] == 0                                         # new season resets
