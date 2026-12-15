"""Daily team ratings by weighted ridge regression, walk-forward.

For each date D the ratings are fitted on finished games strictly before D:

  points per 100 possessions (one row per team per game)
      = league average + offense[team] + defense[opponent] + home_edge * is_home
  possessions per game (one row per game)
      = league average + pace[home] + pace[away]

Older games count less: weight = 0.5 ** (age_days / half_life). Ridge
regression (penalty `alpha`) pulls teams with few games towards average.
Defense is points allowed above average, so lower is better.

Expected score for a game on D:
  possessions = avg_pace + pace[home] + pace[away]
  home points = possessions / 100 * (avg_ppp + off[home] + def[away] + home_edge)
  away points = possessions / 100 * (avg_ppp + off[away] + def[home])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HALF_LIFE_DAYS = 90.0         # tuned on 2023-24 and 2024-25 only (scripts/tune_ratings.py)
ALPHA_PPP = 3.0
ALPHA_PACE = 3.0
LOOKBACK_DAYS = 400          # games older than this are ignored (weight about 5% at a 90-day half-life)


@dataclass
class DayRatings:
    as_of: pd.Timestamp
    teams: pd.DataFrame          # team_id, off_rating, def_rating, pace (deviations), games_used
    avg_ppp: float
    avg_pace: float
    home_edge: float


def _ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float, unpenalized: int) -> np.ndarray:
    """Weighted ridge. The first `unpenalized` columns (intercept, home) are not shrunk."""
    W = w[:, None]
    A = X.T @ (X * W)
    pen = np.full(X.shape[1], alpha)
    pen[:unpenalized] = 0.0
    A[np.diag_indices_from(A)] += pen
    return np.linalg.solve(A, X.T @ (w * y))


def fit_day(games: pd.DataFrame, as_of, half_life=HALF_LIFE_DAYS,
            alpha_ppp=ALPHA_PPP, alpha_pace=ALPHA_PACE) -> DayRatings | None:
    """games: one row per finished game with game_date, home/away team ids, scores and possessions."""
    as_of = pd.Timestamp(as_of)
    d = pd.to_datetime(games.game_date)
    past = games[(d < as_of) & (d >= as_of - pd.Timedelta(days=LOOKBACK_DAYS))]
    if len(past) < 30:
        return None
    teams = np.sort(pd.unique(past[["home_team_id", "away_team_id"]].values.ravel()))
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(past), len(teams)
    age = (as_of - pd.to_datetime(past.game_date)).dt.days.values
    w = 0.5 ** (age / half_life)
    h = past.home_team_id.map(idx).values
    a = past.away_team_id.map(idx).values
    poss = past.possessions.values

    # Points per 100 possessions: columns [intercept, home, off_0..off_k, def_0..def_k]
    X = np.zeros((2 * n, 2 + 2 * k))
    X[:, 0] = 1
    X[:n, 1] = 1
    rows = np.arange(n)
    X[rows, 2 + h] = 1; X[rows, 2 + k + a] = 1               # home offense vs away defense
    X[n + rows, 2 + a] = 1; X[n + rows, 2 + k + h] = 1       # away offense vs home defense
    y = np.concatenate([100 * past.home_score.values / poss, 100 * past.away_score.values / poss])
    b = _ridge(X, y, np.concatenate([w, w]), alpha_ppp, unpenalized=2)

    # Pace: columns [intercept, pace_0..pace_k]
    P = np.zeros((n, 1 + k))
    P[:, 0] = 1
    P[rows, 1 + h] = 1; P[rows, 1 + a] = 1
    c = _ridge(P, poss, w, alpha_pace, unpenalized=1)

    counts = pd.concat([past.home_team_id, past.away_team_id]).value_counts()
    out = pd.DataFrame({"team_id": teams, "off_rating": b[2:2 + k], "def_rating": b[2 + k:],
                        "pace": c[1:]})
    out["games_used"] = out.team_id.map(counts).astype(int)
    return DayRatings(as_of, out, float(b[0]), float(c[0]), float(b[1]))


def game_table(games: pd.DataFrame, team_stats: pd.DataFrame) -> pd.DataFrame:
    """One row per game with scores and possessions (finished games) for fitting."""
    poss = team_stats.groupby("game_id").possessions.mean().rename("possessions")
    g = games.merge(poss, on="game_id", how="left")
    return g


def walk_forward(games: pd.DataFrame, team_stats: pd.DataFrame, dates=None, **params) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ratings for every game date, each fitted only on earlier games.

    Returns (ratings, predictions): ratings has one row per (as_of, team);
    predictions one row per game with expected home/away points, margin and total.
    """
    g = game_table(games, team_stats)
    fit_rows = g[(g.status == "final") & g.possessions.notna()]
    if dates is None:
        dates = sorted(pd.to_datetime(g.game_date).unique())
    ratings, preds = [], []
    for day in dates:
        r = fit_day(fit_rows, day, **params)
        if r is None:
            continue
        t = r.teams.set_index("team_id")
        ratings.append(r.teams.assign(as_of=pd.Timestamp(day).date(), avg_ppp=r.avg_ppp,
                                      avg_pace=r.avg_pace, home_edge=r.home_edge))
        todays = g[pd.to_datetime(g.game_date) == pd.Timestamp(day)]
        for row in todays.itertuples():
            if row.home_team_id not in t.index or row.away_team_id not in t.index:
                continue
            H, A = t.loc[row.home_team_id], t.loc[row.away_team_id]
            pace = r.avg_pace + H.pace + A.pace
            hp = pace / 100 * (r.avg_ppp + H.off_rating + A.def_rating + r.home_edge)
            ap = pace / 100 * (r.avg_ppp + A.off_rating + H.def_rating)
            preds.append({"game_id": row.game_id, "game_date": row.game_date,
                          "exp_possessions": pace, "exp_home_pts": hp, "exp_away_pts": ap,
                          "exp_margin": hp - ap, "exp_total": hp + ap})
    return pd.concat(ratings, ignore_index=True), pd.DataFrame(preds)


def evaluate(preds: pd.DataFrame, games: pd.DataFrame) -> dict:
    m = preds.merge(games[["game_id", "home_score", "away_score"]], on="game_id").dropna(
        subset=["home_score"])
    margin = m.home_score - m.away_score
    total = m.home_score + m.away_score
    return {"games": len(m),
            "margin_mae": float((margin - m.exp_margin).abs().mean()),
            "total_mae": float((total - m.exp_total).abs().mean()),
            "margin_bias": float((margin - m.exp_margin).mean()),
            "total_bias": float((total - m.exp_total).mean()),
            "winner_acc": float(((m.exp_margin > 0) == (margin > 0)).mean())}
