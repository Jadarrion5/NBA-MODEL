"""Minutes model: trains, keeps team totals, and shifts minutes to teammates when a regular is out."""

import numpy as np
import pandas as pd
import pytest

from nba_model import minutes as M
from test_features import make_league


@pytest.fixture(scope="module")
def data():
    games, ts, ps = make_league(seed=3)
    return games, ts, ps, M.build_dataset(games, ts, ps)


def test_dataset_has_inputs_and_target(data):
    *_, d = data
    for c in M.INPUTS + ["minutes"]:
        assert c in d.columns, c
    assert d.minutes.notna().all()


def test_normalised_predictions_sum_to_team_total(data):
    *_, d = data
    model = M.MinutesModel(dict(n_estimators=30, min_child_samples=5)).fit(d)
    pred = model.predict(d)
    sums = pred.groupby([d.game_id, d.team_id]).sum()
    assert np.allclose(sums, model.team_minutes, atol=1e-6)
    assert (pred >= 0).all() and (pred <= 48).all()


def test_absence_moves_minutes_to_teammates(data):
    games, ts, ps, d = data
    model = M.MinutesModel(dict(n_estimators=30, min_child_samples=5)).fit(d)
    # Take one team-game and remove its biggest-minutes player from the available list.
    gid, tid = d.groupby(["game_id", "team_id"]).size().index[-1]
    rows = d[(d.game_id == gid) & (d.team_id == tid)]
    star = rows.loc[rows.l10_min_avg.idxmax(), "player_id"]
    before = model.predict(rows).sum()
    without = rows[rows.player_id != star].copy()
    after = model.predict(without)
    # The remaining players still fill the team's minutes: the star's share was redistributed.
    assert after.sum() == pytest.approx(before)
    assert (after.values > model.predict(rows)[rows.player_id != star].values - 1e-9).all()


def test_minutes_if_played_is_consistent(data):
    *_, d = data
    model = M.MinutesModel(dict(n_estimators=30, min_child_samples=5)).fit(d)
    exp, cond, p = model.predict(d), model.predict_if_played(d), model.p_play(d)
    assert ((p >= 0) & (p <= 1)).all()
    # expected = P(plays) x minutes-if-played, wherever the 48-minute cap is not hit
    ok = cond < 48
    assert np.allclose(exp[ok], (p * cond)[ok], atol=1e-6)
    assert (cond >= exp - 1e-9).all()
    assert model.sd(cond).notna().all()
