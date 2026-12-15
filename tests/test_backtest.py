"""Backtest blocks: line pairing, main line, picks, grading and CLV, checked by hand."""

import numpy as np
import pandas as pd
import pytest

from nba_model import backtest as B

T = pd.Timestamp("2026-01-15 16:00", tz="UTC")


def _odds(rows):
    base = dict(snapshot_at=T, game_id="G1", home_team="Home", away_team="Away", player_id=np.nan)
    return pd.DataFrame([{**base, **r} for r in rows])


def test_two_sided_pairs_sides_and_lines():
    o = _odds([
        dict(bookmaker="novig", market="h2h", outcome="Home", point=np.nan, price_decimal=1.8),
        dict(bookmaker="novig", market="h2h", outcome="Away", point=np.nan, price_decimal=2.1),
        dict(bookmaker="novig", market="spreads", outcome="Home", point=-3.5, price_decimal=1.9),
        dict(bookmaker="novig", market="spreads", outcome="Away", point=3.5, price_decimal=1.95),
        dict(bookmaker="novig", market="totals", outcome="Over", point=225.5, price_decimal=1.91),
        dict(bookmaker="novig", market="totals", outcome="Under", point=225.5, price_decimal=1.93),
        dict(bookmaker="novig", market="player_points", outcome="Over", point=20.5, price_decimal=1.87, player_id=7),
        dict(bookmaker="novig", market="player_points", outcome="Under", point=20.5, price_decimal=1.95, player_id=7),
        dict(bookmaker="novig", market="player_points", outcome="Over", point=24.5, price_decimal=2.5, player_id=7),
    ])
    w = B.two_sided(o).set_index(["market", "line"])
    assert w.loc[("h2h", 0.0), ["price_a", "price_b"]].tolist() == [1.8, 2.1]
    assert w.loc[("spreads", -3.5), ["price_a", "price_b"]].tolist() == [1.9, 1.95]   # home -3.5
    assert w.loc[("totals", 225.5), "price_a"] == 1.91
    assert ("player_points", 24.5) not in w.index          # one-sided lines are dropped
    assert w.loc[("player_points", 20.5), "player_id"] == 7


def test_main_line_is_closest_to_even():
    w = pd.DataFrame({"snapshot_at": T, "bookmaker": "novig", "game_id": "G1", "market": "player_points",
                      "player_id": 7, "line": [18.5, 20.5, 22.5],
                      "price_a": [1.5, 1.92, 2.4], "price_b": [2.6, 1.9, 1.6]})
    assert B.main_lines(w).line.tolist() == [20.5]


def test_ev_and_fair_prob():
    assert B.ev(0.55, 0.0, 2.0) == pytest.approx(0.10)
    assert B.ev(0.5, 0.1, 2.0) == pytest.approx(0.10)       # push returns the stake
    assert B.fair_prob_a(1.9, 1.9) == pytest.approx(0.5)
    assert B.fair_prob_a(1.5, 2.6) == pytest.approx((1 / 1.5) / (1 / 1.5 + 1 / 2.6))


def test_pick_grade_and_clv():
    cand = pd.DataFrame({
        "bookmaker": ["novig", "kalshi", "draftkings"], "game_id": "G1", "market": "spreads",
        "player_id": -1, "line": -3.5, "price_a": [1.9, 2.0, 2.2], "price_b": [1.95, 1.85, 1.7],
        "p_a": 0.55, "p_push": 0.0, "p_b": 0.45})
    plays = B.pick_plays(cand, B.CLIENT_PRICED)
    assert len(plays) == 1 and plays.bookmaker[0] == "kalshi" and plays.side[0] == "a"
    assert plays.ev[0] == pytest.approx(0.10)
    # home wins by 5: covers -3.5
    g = B.grade(plays, pd.Series([5.0]))
    assert g.result[0] == "win" and g.profit[0] == pytest.approx(1.0)
    assert B.grade(plays, pd.Series([3.0])).result[0] == "loss"
    assert B.grade(plays, pd.Series([np.nan])).result[0] == "void"
    close = pd.DataFrame({"bookmaker": ["pinnacle", "fanduel"], "game_id": "G1", "market": "spreads",
                          "player_id": -1, "line": -3.5, "price_a": [1.8, 1.7], "price_b": [2.05, 2.2]})
    c = B.add_clv(plays, close)
    fair = (1 / 1.8) / (1 / 1.8 + 1 / 2.05)                  # Pinnacle wins over the average
    assert c.close_fair[0] == pytest.approx(fair)
    assert c.clv[0] == pytest.approx(2.0 * fair - 1)


def test_grade_under_and_push():
    plays = pd.DataFrame({"market": ["totals", "player_points", "h2h"], "line": [220.0, 20.5, 0.0],
                          "side": ["b", "b", "b"], "price": [1.9, 1.9, 2.5]})
    g = B.grade(plays, pd.Series([220.0, 19.0, -4.0]))
    assert g.result.tolist() == ["push", "win", "win"]        # away wins the moneyline
    assert g.profit.tolist() == pytest.approx([0.0, 0.9, 1.5])


def test_blend_defaults_to_market_and_learns_weights():
    rng = np.random.default_rng(4)
    n = 30000
    truth = rng.uniform(0.25, 0.75, n)
    y = (rng.uniform(size=n) < truth).astype(float)
    lg = lambda p: np.log(p / (1 - p))
    sg = lambda z: 1 / (1 + np.exp(-z))
    market = sg(lg(truth) + rng.normal(0, 0.3, n))      # noisy view
    model = sg(lg(truth) + rng.normal(0, 0.3, n))       # independent, equally noisy view
    assert np.allclose(B.Blend()(model, market), market)
    b = B.Blend().fit(model, market, y)
    assert 0.3 < b.w_model < 0.7 and 0.3 < b.w_market < 0.7   # two equal views share the weight
    useless = rng.uniform(0.25, 0.75, n)
    b2 = B.Blend().fit(useless, market, y)
    assert abs(b2.w_model) < 0.1                          # a model with no information gets no weight


def test_market_fair_prefers_pinnacle():
    lines = pd.DataFrame({"bookmaker": ["pinnacle", "fanduel", "fanduel"], "game_id": "G1",
                          "market": "totals", "player_id": -1, "line": [220.5, 220.5, 221.5],
                          "price_a": [1.9, 2.0, 2.1], "price_b": [1.9, 1.8, 1.75]})
    f = B.market_fair(lines).set_index("line").mkt_a
    assert f[220.5] == pytest.approx(0.5)
    assert f[221.5] == pytest.approx(B.fair_prob_a(2.1, 1.75))
