"""Player stat models: per-minute rates (LightGBM) times projected minutes.

For each stat (points, rebounds, assists, threes, steals, blocks) a model predicts
the player's rate per minute tonight from pre-game inputs: his recent and season
per-36 rates, usage, role, the pace and defense of both teams, and the usage his
missing teammates carry. Rows are weighted by minutes played, so a two-minute
cameo barely counts.

Expected stat = predicted rate x projected minutes.

Spread for the simulation: counts are drawn from a negative binomial with mean
rate x minutes and a dispersion `k` per stat, fitted on the training rows
(variance = mean + mean^2 / k). Combined props (PRA and the others) are summed
from the per-stat draws in the simulation, so they keep the link through minutes.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd


STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk"]
WINDOWS = ["l5", "l10", "l30", "season"]

BASE_INPUTS = (
    ["l10_min_avg", "season_min_avg", "l10_start_rate", "season_games", "days_since_last",
     "changed_team", "l10_usage", "l30_usage", "season_usage"]
    + [f"{w}_{c}_per36" for w in WINDOWS for c in ["fga", "fta", "tov"]]
    + ["is_home", "rest_days", "back_to_back", "l10_pace", "opp_l10_pace",
       "opp_l10_def_rating", "opp_season_def_rating", "missing_players", "missing_min",
       "missing_usage_min", "is_playoffs"]
)


def inputs_for(stat: str) -> list[str]:
    return BASE_INPUTS + [f"{w}_{stat}_per36" for w in WINDOWS]


PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              verbose=-1)
MIN_MINUTES = 1.0          # rows with fewer minutes are left out of rate training


def add_stat_targets(d: pd.DataFrame, player_stats: pd.DataFrame) -> pd.DataFrame:
    """Attach the actual stats (targets) to model rows from minutes.build_dataset."""
    return d.merge(player_stats[["game_id", "player_id"] + STATS], on=["game_id", "player_id"], how="left")


class StatModel:
    def __init__(self, params: dict | None = None):
        self.params = {**PARAMS, **(params or {})}
        self.models: dict[str, lgb.LGBMRegressor] = {}
        self.k: dict[str, float] = {}

    def fit(self, d: pd.DataFrame) -> "StatModel":
        rows = d[d.minutes >= MIN_MINUTES]
        for s in STATS:
            m = lgb.LGBMRegressor(**self.params)
            m.fit(rows[inputs_for(s)], rows[s] / rows.minutes, sample_weight=rows.minutes)
            self.models[s] = m
            mean = self.rate(rows, s) * rows.minutes
            self.k[s] = _fit_dispersion(rows[s].values, mean.values)
        return self

    def rate(self, d: pd.DataFrame, stat: str) -> pd.Series:
        return pd.Series(np.clip(self.models[stat].predict(d[inputs_for(stat)]), 0, None), index=d.index)

    def expected(self, d: pd.DataFrame, minutes: pd.Series) -> pd.DataFrame:
        """Expected stats given minutes (projected, or actual for checking rates alone)."""
        return pd.DataFrame({s: self.rate(d, s) * minutes for s in STATS}, index=d.index)


def _fit_dispersion(y: np.ndarray, mu: np.ndarray) -> float:
    """Negative binomial k by method of moments: sum((y-mu)^2 - mu) = sum(mu^2) / k."""
    mu = np.clip(mu, 1e-6, None)
    excess = float(((y - mu) ** 2 - mu).sum())
    if excess <= 0:
        return 1e6            # no extra spread over Poisson
    return float((mu ** 2).sum() / excess)


def evaluate(d: pd.DataFrame, exp: pd.DataFrame) -> pd.DataFrame:
    """MAE per stat against a baseline of last-10 per-36 rate x last-10 minutes."""
    out = []
    for s in STATS:
        base = (d[f"l10_{s}_per36"].fillna(d[f"season_{s}_per36"]).fillna(0) / 36
                * d.l10_min_avg.fillna(0))
        out.append({"stat": s, "mae": float((d[s] - exp[s]).abs().mean()),
                    "baseline_mae": float((d[s] - base).abs().mean()),
                    "bias": float((exp[s] - d[s]).mean())})
    return pd.DataFrame(out)

