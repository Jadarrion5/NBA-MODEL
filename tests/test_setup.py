"""Checks that the environment has everything the pipeline needs."""

import importlib

import pytest

from nba_model import config


@pytest.mark.parametrize(
    "module",
    ["pandas", "numpy", "pyarrow", "lightgbm", "sklearn", "nba_api", "requests", "dotenv"],
)
def test_dependency_imports(module):
    importlib.import_module(module)


def test_seasons_do_not_overlap():
    assert config.BACKTEST_SEASON not in config.TRAIN_SEASONS
    assert config.LIVE_SEASON not in config.TRAIN_SEASONS
    assert max(config.TRAIN_SEASONS) < config.BACKTEST_SEASON < config.LIVE_SEASON


def test_missing_secret_fails_loudly(monkeypatch):
    monkeypatch.delenv("NBA_MODEL_TEST_MISSING", raising=False)
    with pytest.raises(config.MissingSecret):
        config.secret("NBA_MODEL_TEST_MISSING")
