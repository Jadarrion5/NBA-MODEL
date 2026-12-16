"""Player minutes model (LightGBM) with injury redistribution.

One row per player per game (box score rows, DNPs as 0 minutes). Inputs are
pre-game only: the player's recent and season minutes, start rate and absence
signals, team context (rest, back-to-back, home, opponent pace and defense) and
the team's missing rotation tonight (players out and the minutes they carry).

Redistribution: the model learns who absorbs a missing teammate's minutes from
the missing_* inputs. Then each team's predictions are scaled so the active
players' minutes add up to the team's expected total (240, plus overtime on
average), so the minutes freed by an absence always land on teammates.

Whether the player starts tonight is not in INPUTS: it is only known from lineups
shortly before tip-off, after the backtest's decision time. LineupMinutes adds it for
the teams whose lineup is out (DECISIONS 58) and keeps the base model for the others.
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
    "l5_min_played", "l10_min_played", "season_min_played", "l10_played_rate",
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
                  player_feats: pd.DataFrame | None = None,
                  missing: pd.DataFrame | None = None) -> pd.DataFrame:
    """Model rows for every box score row (or the rows in player_feats), with the target
    `minutes` attached where known. `missing` overrides the missing-rotation counts (live:
    from the injury report instead of the box score)."""
    tf = team_feats if team_feats is not None else F.team_features(games, team_stats)
    pf = player_feats if player_feats is not None else F.player_features(games, player_stats)
    miss = missing if missing is not None else F.missing_rotation(games, player_stats)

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
    """Minutes in two parts: the chance he plays tonight, and his minutes if he plays.

    Expected minutes = P(plays) x minutes-if-played. Each team's expected minutes are
    scaled to the team total, and the same scale is applied to minutes-if-played, so
    the two stay consistent. Props are void when a player does not play, so props
    use minutes-if-played; team totals and redistribution use expected minutes.
    """

    def __init__(self, params: dict | None = None, inputs: list[str] | None = None):
        self.params = {**PARAMS, **(params or {})}
        self.inputs = inputs or INPUTS
        self.play_model: lgb.LGBMClassifier | None = None
        self.cond_model: lgb.LGBMRegressor | None = None
        self.team_minutes = TEAM_MINUTES
        self.resid_sd: pd.Series | None = None    # minutes-if-played spread, by predicted bucket

    def fit(self, d: pd.DataFrame) -> "MinutesModel":
        played = d.minutes > 0
        self.play_model = lgb.LGBMClassifier(**self.params).fit(d[self.inputs], played.astype(int))
        self.cond_model = lgb.LGBMRegressor(**self.params).fit(d.loc[played, self.inputs], d.minutes[played])
        self.team_minutes = float(d.groupby(["game_id", "team_id"]).minutes.sum().mean())
        cond = self.predict_if_played(d[played])
        self.resid_sd = (d.minutes[played] - cond).groupby(_bucket(cond)).std()
        return self

    def p_play(self, d: pd.DataFrame) -> pd.Series:
        return pd.Series(self.play_model.predict_proba(d[self.inputs])[:, 1], index=d.index)

    def _raw(self, d: pd.DataFrame):
        cond = pd.Series(np.clip(self.cond_model.predict(d[self.inputs]), 0, 48), index=d.index)
        return cond, self.p_play(d)

    def _parts(self, d: pd.DataFrame):
        cond, p = self._raw(d)
        raw = p * cond
        team_sum = raw.groupby([d.game_id, d.team_id]).transform("sum")
        scale = (self.team_minutes / team_sum.where(team_sum > 0)).fillna(1.0)
        return raw, cond, scale

    def predict(self, d: pd.DataFrame, normalise: bool = True) -> pd.Series:
        """Expected minutes (including the chance he does not play)."""
        raw, _, scale = self._parts(d)
        if not normalise:
            return raw
        return (raw * scale).clip(0, 48)

    def predict_if_played(self, d: pd.DataFrame) -> pd.Series:
        """Minutes if he plays, on the same team scale as predict()."""
        _, cond, scale = self._parts(d)
        return (cond * scale).clip(0, 48)

    def sd(self, pred: pd.Series) -> pd.Series:
        """Spread of minutes-if-played around `pred` (from predict_if_played)."""
        return _bucket(pred).map(self.resid_sd).astype(float).fillna(float(self.resid_sd.mean()))


STARTS = "starts_tonight"


class LineupMinutes(MinutesModel):
    """The base model plus one that also knows whether the player starts tonight (1 or 0).
    Rows with starts_tonight set (a team whose lineup is out) use the second model, other
    rows the base model; the team total scaling is the same. Spreads come from the base
    model (a little wider, the safe side)."""

    def fit(self, d: pd.DataFrame) -> "LineupMinutes":
        super().fit(d)
        self.start = MinutesModel(self.params, self.inputs + [STARTS]).fit(d.assign(**{STARTS: d.started.astype(float)}))
        return self

    def _known(self, d: pd.DataFrame) -> pd.Series:
        return d[STARTS].notna() if STARTS in d else pd.Series(False, index=d.index)

    def p_play(self, d: pd.DataFrame) -> pd.Series:
        p, k = super().p_play(d), self._known(d)
        if k.any():
            p[k] = self.start.p_play(d[k])
        return p

    def _raw(self, d: pd.DataFrame):
        cond, p = super()._raw(d)
        k = self._known(d)
        if k.any():
            c2, p2 = self.start._raw(d[k])
            cond[k], p[k] = c2, p2
        return cond, p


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
