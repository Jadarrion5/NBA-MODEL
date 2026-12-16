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
