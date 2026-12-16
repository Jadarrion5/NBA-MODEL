"""Daily lineups feed parser, on the real Dec 15, 2026 file (2 games, both confirmed)."""

import json
from pathlib import Path

import pandas as pd

from nba_model import lineups

FEED = json.loads((Path(__file__).parent / "fixtures" / "daily_lineups_20261215.json").read_text(encoding="utf-8"))


def test_parse_real_feed():
    d = lineups.parse(FEED)
    assert d.game_id.nunique() == 2 and d.team_id.nunique() == 4 and len(d) == 68
    assert d.groupby("team_id").starter.sum().tolist() == [5, 5, 5, 5]
    assert sorted(d[d.starter].slot.unique().tolist()) == [1, 2, 3, 4, 5]
    assert int((~d.active).sum()) == 17 and d.confirmed.all()
    mitchell = d.set_index("player_name").loc["Donovan Mitchell"]
    assert mitchell.starter and mitchell.team_id == 1610612739
    assert mitchell.as_of == pd.Timestamp("2026-12-15 22:09", tz="America/New_York")


def test_confirmed_starts_and_inactive():
    d = lineups.parse(FEED)
    starts = lineups.confirmed_starts(d)
    assert len(starts) == 68 and sum(starts.values()) == 20
    assert len(lineups.inactive(d)) == 17
    # a team still "Expected" gives no starter information
    exp = d.assign(confirmed=d.team_id != 1610612739)
    assert all(t != 1610612739 for t, _ in lineups.confirmed_starts(exp))


def test_table_rows_only_known_starters():
    d = lineups.parse(FEED)
    known = set(d.player_id) - {1628378}                  # Donovan Mitchell not in players yet
    rows = lineups.table_rows(d, known)
    assert len(rows) == 19 and set(rows.kind) == {"confirmed"} and rows.slot.between(1, 5).all()


def test_missing_feed_is_empty():
    assert lineups.parse(None).empty
