"""Tracker settlement: results, profit and CLV, scored like the backtest."""

import pandas as pd
import pytest

from nba_model import settle

TIP = pd.Timestamp("2026-12-16T00:00Z")


def test_settle_results_and_clv():
    plays = pd.DataFrame({
        "id": [1, 2, 3], "game_id": "G1", "market": ["player_points", "player_points", "player_points"],
        "outcome": ["Over", "Under", "Over"], "player_id": [10, 11, 12], "point": [20.5, 15.5, 9.5],
        "price_taken_decimal": [2.10, 1.95, 1.90]})
    box = pd.DataFrame({"game_id": "G1", "player_id": [10, 11, 12], "minutes": [34.0, 30.0, 0.0],
                        "pts": [24, 18, 0], "reb": 0, "ast": 0, "fg3m": 0, "stl": 0, "blk": 0})
    snaps = pd.DataFrame({
        "game_id": "G1", "bookmaker": "pinnacle", "market": "player_points",
        "player_id": [10, 10, 10, 10], "point": [20.5] * 4, "outcome": ["Over", "Under", "Over", "Under"],
        "price_decimal": [1.80, 2.00, 1.50, 2.60],
        "snapshot_at": [TIP - pd.Timedelta(minutes=20)] * 2 + [TIP - pd.Timedelta(hours=3)] * 2})
    out = settle.settle(plays, box, snaps, pd.Series({"G1": TIP})).set_index("id")
    assert out.result.to_dict() == {1: "hit", 2: "miss", 3: "void"}
    assert out.profit_units.to_dict() == {1: pytest.approx(1.10), 2: -1.0, 3: 0.0}
    fair_over = (1 / 1.80) / (1 / 1.80 + 1 / 2.00)            # the 20-minute snapshot, not the 3-hour one
    assert out.closing_novig_prob[1] == pytest.approx(fair_over, abs=1e-5)
    assert out.clv[1] == pytest.approx(2.10 * fair_over - 1, abs=1e-5)
    assert out.clv[2:].isna().all()                            # no close stored for those lines


def test_settle_game_lines_both_sides():
    """Spreads are stored from the picked team's side, moneylines without a line. Away 100, home 106."""
    plays = pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6], "game_id": "G1",
        "market": ["spreads", "spreads", "h2h", "h2h", "totals", "player_points"],
        "outcome": ["Away Team", "Home Team", "Away Team", "Home Team", "Under", "Over"],
        "player_id": [None] * 5 + [10], "point": [6.5, -6.0, None, None, 210.5, 20.5],
        "price_taken_decimal": [1.95, 1.90, 2.80, 1.50, 1.90, 2.00]})
    box = pd.DataFrame({"game_id": "G1", "player_id": [10], "minutes": [34.0],
                        "pts": [24], "reb": 0, "ast": 0, "fg3m": 0, "stl": 0, "blk": 0})
    games = pd.DataFrame({"game_id": ["G1"], "home_team": ["Home Team"], "home_score": [106], "away_score": [100]})
    snaps = pd.DataFrame({
        "game_id": "G1", "bookmaker": "pinnacle", "player_id": None,
        "market": ["spreads", "spreads", "h2h", "h2h"],
        "outcome": ["Home Team", "Away Team", "Home Team", "Away Team"], "point": [-6.5, 6.5, None, None],
        "price_decimal": [2.00, 1.80, 1.45, 2.90], "snapshot_at": TIP - pd.Timedelta(minutes=14)})
    out = settle.settle(plays, box, snaps, pd.Series({"G1": TIP}), games=games).set_index("id")
    assert out.result.to_dict() == {1: "hit", 2: "push", 3: "miss", 4: "hit", 5: "hit", 6: "hit"}
    away = (1 / 1.80) / (1 / 1.80 + 1 / 2.00)
    assert out.clv[1] == pytest.approx(1.95 * away - 1, abs=1e-5)
    home_ml = (1 / 1.45) / (1 / 1.45 + 1 / 2.90)
    assert out.clv[4] == pytest.approx(1.50 * home_ml - 1, abs=1e-5)
    assert out.clv[[2, 5, 6]].isna().all()                      # nobody closed those lines
    assert out.closing_point[1] == 6.5 and pd.isna(out.closing_point[3])
    with pytest.raises(ValueError):
        settle.settle(plays, box, snaps, pd.Series({"G1": TIP}))
