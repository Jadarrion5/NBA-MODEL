"""Player minutes model (LightGBM) with injury redistribution.

One row per player per game (box score rows, DNPs as 0 minutes). Inputs are
pre-game only: the player's recent and season minutes, start rate and absence
signals, team context (rest, back-to-back, home, opponent pace and defense) and
the team's missing rotation tonight (players out and the minutes they carry).

Redistribution: the model learns who absorbs a missing teammate's minutes from
the missing_* inputs. Then each team's predictions are scaled so the active
players' minutes add up to the team's expected total (240, plus overtime on
average), so the minutes freed by an absence always land on teammates.

Not used as an input: whether the player starts tonight. It is only known from
lineups shortly before tip-off, after the backtest's decision time.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from nba_model import features as F

TEAM_MINUTES = 241.0       # 240 regulation + average overtime share; replaced by the training mean

PLAYER_INPUTS = [
    "l5_min_avg", "l10_min_avg", "season_min_avg", "l5_start_rate", "l10_start_rate",
    "season_start_rate", "l10_usage", "season_usage", "season_games", "days_since_last",
    "team_games_missed", "changed_team",
]
TEAM_INPUTS = ["is_home", "rest_days", "back_to_back", "games_last_7d",
               "l10_pace", "opp_l10_pace", "opp_l10_def_rating", "opp_season_def_rating"]
GAME_INPUTS = ["is_playoffs", "missing_players", "missing_min", "missing_usage_min",
               "min_share_of_missing"]
INPUTS = PLAYER_INPUTS + TEAM_INPUTS + GAME_INPUTS

PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              verbose=-1)


def build_dataset(games: pd.DataFrame, team_stats: pd.DataFrame, player_stats: pd.DataFrame,
                  team_feats: pd.DataFrame | None = None,
                  player_feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Model rows for every box score row, with the target `minutes` attached."""
    tf = team_feats if team_feats is not None else F.team_features(games, team_stats)
    pf = player_feats if player_feats is not None else F.player_features(games, player_stats)
    miss = F.missing_rotation(games, player_stats)

    d = pf.merge(tf[["game_id", "team_id"] + [c for c in TEAM_INPUTS if c in tf]],
                 on=["game_id", "team_id"], how="left")
    d = d.merge(miss, on=["game_id", "team_id"], how="left")
    d = d.merge(games[["game_id", "season_type"]], on="game_id", how="left")
    d["is_playoffs"] = d.season_type == "Playoffs"
    d["min_share_of_missing"] = d.l10_min_avg / (d.missing_min + d.l10_min_avg).where(
        (d.missing_min + d.l10_min_avg) > 0)
    for c in ["missing_players", "missing_min", "missing_usage_min"]:
        d[c] = d[c].fillna(0)
    d = d.merge(player_stats[["game_id", "player_id", "minutes", "started"]],
                on=["game_id", "player_id"], how="left")
    for c in ["changed_team", "is_home", "back_to_back", "is_playoffs"]:
        d[c] = d[c].astype(float)
    return d


class MinutesModel:
    def __init__(self, params: dict | None = None):
        self.params = {**PARAMS, **(params or {})}
        self.model: lgb.LGBMRegressor | None = None
        self.team_minutes = TEAM_MINUTES
        self.resid_sd: pd.Series | None = None    # by predicted-minutes bucket

    def fit(self, d: pd.DataFrame) -> "MinutesModel":
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(d[INPUTS], d.minutes)
        self.team_minutes = float(d.groupby(["game_id", "team_id"]).minutes.sum().mean())
        pred = self.predict(d, normalise=False)
        buckets = _bucket(pred)
        self.resid_sd = (d.minutes - pred).groupby(buckets).std()
        return self

    def predict(self, d: pd.DataFrame, normalise: bool = True) -> pd.Series:
        raw = pd.Series(np.clip(self.model.predict(d[INPUTS]), 0, 48), index=d.index)
        if not normalise:
            return raw
        team_sum = raw.groupby([d.game_id, d.team_id]).transform("sum")
        scaled = raw * (self.team_minutes / team_sum.where(team_sum > 0))
        return scaled.clip(0, 48).fillna(0)

    def sd(self, pred: pd.Series) -> pd.Series:
        return _bucket(pred).map(self.resid_sd).astype(float).fillna(float(self.resid_sd.mean()))


def _bucket(pred: pd.Series) -> pd.Series:
    return pd.cut(pred, bins=[-1, 5, 10, 15, 20, 25, 30, 35, 49], labels=False)


def evaluate(d: pd.DataFrame, pred: pd.Series) -> dict:
    played = d.minutes > 0
    base = d.l10_min_avg.fillna(d.season_min_avg).fillna(0)
    return {
        "rows": int(len(d)),
        "mae": float((d.minutes - pred).abs().mean()),
        "mae_played": float((d.minutes - pred)[played].abs().mean()),
        "baseline_mae_last10": float((d.minutes - base).abs().mean()),
        "bias": float((pred - d.minutes).mean()),
    }
