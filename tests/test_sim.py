"""Simulation: probabilities from draws, pushes, and the recalibration."""

import numpy as np
import pandas as pd

from nba_model import sim


def test_line_probs_with_push():
    x = np.array([[1, 2, 2, 3], [5, 5, 5, 5]], float)
    p = sim.line_probs(x, np.array([2, 4.5]))
    assert np.allclose(p, [[0.25, 0.5, 0.25], [1, 0, 0]])


def test_home_win_splits_ties():
    h = np.array([[100, 100, 90, 110]], float)
    a = np.array([[100, 90, 100, 100]], float)
    assert sim.home_win_prob(h, a)[0] == 0.625


def test_game_model_recovers_spread_and_means():
    rng = np.random.default_rng(1)
    n = 4000
    g = pd.DataFrame({"exp_margin": rng.normal(0, 6, n), "exp_total": rng.normal(225, 8, n)})
    for c in sim.ADJ_INPUTS:
        g[c] = 0.0
    g["b2b_home"] = rng.integers(0, 2, n).astype(float)
    true_h = (g.exp_total + g.exp_margin) / 2 - 2.0 * g.b2b_home
    true_a = (g.exp_total - g.exp_margin) / 2
    g["home_score"] = true_h + rng.normal(0, 11, n)
    g["away_score"] = true_a + rng.normal(0, 11, n)
    m = sim.GameModel(alpha=1.0).fit(g)
    b2b = sim.ADJ_INPUTS.index("b2b_home") + 1
    assert abs(m.coef_margin[b2b] - (-2.0)) < 0.6          # home b2b costs about 2 points of margin
    assert abs(np.sqrt(m.cov[0, 0]) - 11) < 0.5
    h, a = m.simulate(g.head(5), n=20000)
    assert np.allclose(h.mean(1), m.means(g.head(5))[0], atol=0.3)


def test_props_share_minutes_and_have_right_means():
    rates = pd.DataFrame({"pts": [0.5, 0.25], "reb": [0.2, 0.1], "ast": [0.1, 0.05]})
    d = sim.simulate_props(rates, np.array([30.0, 20.0]), np.array([0.01, 0.01]),
                           {"pts": 15.0, "reb": 1e6, "ast": 1e6}, n=40000, seed=2)
    assert abs(d["pts"][0].mean() - 15) < 0.15 and abs(d["reb"][1].mean() - 2) < 0.05
    # points: negative binomial is wider than Poisson (variance = mean + mean^2 / k)
    assert abs(d["pts"][0].var() - (15 + 15 ** 2 / 15)) < 1.5
    p = sim.prop_probs(d, np.array([0, 1]), "player_points_rebounds_assists", np.array([24.5, 7.5]))
    assert np.allclose(p.sum(1), 1) and p[0, 0] > 0.4


def test_calibrator_shrinks_overconfidence_and_keeps_push():
    rng = np.random.default_rng(3)
    p_true = rng.uniform(0.2, 0.8, 20000)
    y = (rng.uniform(size=p_true.size) < p_true).astype(float)
    p_model = sim._sigmoid(2.0 * sim._logit(p_true))             # twice as confident as it should be
    cal = sim.Calibrator().fit(p_model, y)
    assert abs(cal.a - 0.5) < 0.05 and abs(cal.b) < 0.05
    p3 = np.array([[0.6, 0.1, 0.3]])
    out = sim.calibrate_lines(p3, cal)
    assert np.isclose(out.sum(), 1) and np.isclose(out[0, 1], 0.1)
