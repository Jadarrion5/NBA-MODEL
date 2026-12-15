"""Team ratings recover known strengths from simulated games, and never use same-day games."""

import numpy as np
import pandas as pd
import pytest

from nba_model import ratings


def simulate(n_days=150, seed=1):
    """6 teams with known offense/defense/pace; scores generated from the model's own formula."""
    rng = np.random.default_rng(seed)
    true_off = np.array([6, 3, 0, 0, -3, -6], float)
    true_def = np.array([-5, 0, 2, -2, 0, 5], float)      # lower is better
    true_pace = np.array([3, 1, 0, 0, -1, -3], float)
    avg_ppp, avg_pace, hca = 112.0, 99.0, 2.0
    rows = []
    start = pd.Timestamp("2024-11-01")
    gid = 0
    for d in range(n_days):
        order = rng.permutation(6)
        for h, a in zip(order[:3], order[3:]):
            poss = avg_pace + true_pace[h] + true_pace[a] + rng.normal(0, 2)
            hp = poss / 100 * (avg_ppp + true_off[h] + true_def[a] + hca) + rng.normal(0, 8)
            ap = poss / 100 * (avg_ppp + true_off[a] + true_def[h]) + rng.normal(0, 8)
            rows.append({"game_id": f"g{gid}", "game_date": (start + pd.Timedelta(days=d)).date(),
                         "home_team_id": h, "away_team_id": a, "home_score": hp, "away_score": ap,
                         "possessions": poss, "status": "final"})
            gid += 1
    return pd.DataFrame(rows), true_off, true_def, true_pace


def test_recovers_true_ratings():
    games, off, de, pace = simulate(n_days=400)
    r = ratings.fit_day(games, pd.Timestamp("2026-01-01"), half_life=1000, alpha_ppp=1, alpha_pace=1)
    t = r.teams.set_index("team_id").sort_index()
    # Ratings are deviations from average, so compare after centring the true values.
    assert np.corrcoef(t.off_rating, off)[0, 1] > 0.95
    assert np.corrcoef(t.def_rating, de)[0, 1] > 0.95
    assert np.corrcoef(t.pace, pace)[0, 1] > 0.9
    assert r.home_edge == pytest.approx(2.0, abs=0.8)


def test_fit_ignores_games_on_or_after_the_date():
    games, *_ = simulate(n_days=60)
    day = pd.Timestamp(games.game_date.iloc[150])
    base = ratings.fit_day(games, day)
    changed = games.copy()
    later = pd.to_datetime(changed.game_date) >= day
    changed.loc[later, "home_score"] += 50
    again = ratings.fit_day(changed, day)
    pd.testing.assert_frame_equal(base.teams, again.teams)


def test_walk_forward_predictions_beat_a_coin_flip():
    games, *_ = simulate()
    ts = pd.concat([
        games[["game_id", "possessions"]].assign(team_id=games.home_team_id),
        games[["game_id", "possessions"]].assign(team_id=games.away_team_id)])
    _, preds = ratings.walk_forward(games.drop(columns="possessions"), ts)
    ev = ratings.evaluate(preds, games)
    assert ev["games"] > 300
    assert ev["winner_acc"] > 0.6
    assert abs(ev["margin_bias"]) < 1.5
