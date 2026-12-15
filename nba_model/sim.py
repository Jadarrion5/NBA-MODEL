"""Monte Carlo simulation for game lines and player props (10,000 runs by default).

Games
  1. Expected points come from the team ratings (ratings.walk_forward).
  2. A second stage adjusts the expected margin and total for what the ratings do
     not see: rest, back-to-backs, games in the last week and missing rotation
     players. It is a small ridge regression on the ratings' errors in training
     seasons, so it only moves the numbers as far as history supports.
  3. Home and away points are drawn from a bivariate normal with the spread and
     correlation of the training errors, then rounded to whole points. A tied
     margin goes to overtime and is split evenly.

Props
  Minutes are drawn from a normal around minutes-if-played (sd from the minutes
  model), kept between 1 and 48. Each stat is drawn from a negative binomial
  (Poisson where the data show no extra spread) with mean rate x minutes.
  Combined props (PRA and the others) are summed inside each draw, so they share
  the same minutes.

Lines: probabilities are returned as (over/cover, push, under/miss), so whole-number
lines with a push are priced correctly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

N_SIMS = 10_000

ADJ_INPUTS = ["rest_diff", "b2b_home", "b2b_away", "g7_home", "g7_away",
              "miss_usage_home", "miss_usage_away", "miss_min_home", "miss_min_away",
              "travel_home", "travel_away", "tz_home", "tz_away"]

COMBOS = {
    "player_points": ["pts"], "player_rebounds": ["reb"], "player_assists": ["ast"],
    "player_threes": ["fg3m"], "player_steals": ["stl"], "player_blocks": ["blk"],
    "player_blocks_steals": ["blk", "stl"],
    "player_points_rebounds_assists": ["pts", "reb", "ast"],
    "player_points_rebounds": ["pts", "reb"], "player_points_assists": ["pts", "ast"],
    "player_rebounds_assists": ["reb", "ast"],
}


# --- games ----------------------------------------------------------------------

def game_inputs(preds: pd.DataFrame, games: pd.DataFrame, team_feats: pd.DataFrame,
                missing: pd.DataFrame) -> pd.DataFrame:
    """One row per game: rating expectations plus second-stage inputs (home minus away where paired)."""
    g = preds.merge(games[["game_id", "home_team_id", "away_team_id", "home_score", "away_score"]],
                    on="game_id")
    tf = team_feats.reindex(columns=["game_id", "team_id", "rest_days", "back_to_back", "games_last_7d",
                                     "travel_km", "tz_shift"])
    ms = missing[["game_id", "team_id", "missing_min", "missing_usage_min"]]
    for side in ["home", "away"]:
        part = tf.merge(ms, on=["game_id", "team_id"], how="left").rename(columns={
            "team_id": f"{side}_team_id", "rest_days": f"rest_{side}", "back_to_back": f"b2b_{side}",
            "games_last_7d": f"g7_{side}", "missing_min": f"miss_min_{side}",
            "travel_km": f"travel_{side}", "tz_shift": f"tz_{side}",
            "missing_usage_min": f"miss_usage_{side}"})
        g = g.merge(part, on=["game_id", f"{side}_team_id"], how="left")
    g["rest_diff"] = g.rest_home.fillna(3).clip(upper=4) - g.rest_away.fillna(3).clip(upper=4)
    g["travel_home"], g["travel_away"] = g.travel_home / 1000, g.travel_away / 1000   # thousands of km
    g["tz_home"], g["tz_away"] = g.tz_home.abs(), g.tz_away.abs()                     # hours shifted
    for c in ADJ_INPUTS:
        g[c] = g[c].astype(float).fillna(0.0)
    return g


@dataclass
class GameModel:
    alpha: float = 50.0
    coef_margin: np.ndarray = field(default_factory=lambda: np.zeros(len(ADJ_INPUTS) + 1))
    coef_total: np.ndarray = field(default_factory=lambda: np.zeros(len(ADJ_INPUTS) + 1))
    cov: np.ndarray = field(default_factory=lambda: np.array([[144.0, 40.0], [40.0, 144.0]]))

    def fit(self, g: pd.DataFrame) -> "GameModel":
        d = g.dropna(subset=["home_score", "away_score", "exp_margin", "exp_total"])
        X = np.column_stack([np.ones(len(d)), d[ADJ_INPUTS].values])
        pen = np.full(X.shape[1], self.alpha)
        pen[0] = 0.0
        A = X.T @ X + np.diag(pen)
        rm = (d.home_score - d.away_score - d.exp_margin).values
        rt = (d.home_score + d.away_score - d.exp_total).values
        self.coef_margin = np.linalg.solve(A, X.T @ rm)
        self.coef_total = np.linalg.solve(A, X.T @ rt)
        mu_h, mu_a = self.means(d)
        res = np.column_stack([d.home_score.values - mu_h, d.away_score.values - mu_a])
        self.cov = np.cov(res.T)
        return self

    def means(self, g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = np.column_stack([np.ones(len(g)), g[ADJ_INPUTS].values])
        margin = g.exp_margin.values + X @ self.coef_margin
        total = g.exp_total.values + X @ self.coef_total
        return (total + margin) / 2, (total - margin) / 2

    def simulate(self, g: pd.DataFrame, n: int = N_SIMS, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Integer home and away points, shape (games, n)."""
        mu_h, mu_a = self.means(g)
        rng = np.random.default_rng(seed)
        z = rng.multivariate_normal([0.0, 0.0], self.cov, size=(len(g), n))
        return np.rint(mu_h[:, None] + z[..., 0]), np.rint(mu_a[:, None] + z[..., 1])


def line_probs(x: np.ndarray, line: np.ndarray) -> np.ndarray:
    """P(x > line), P(x == line), P(x < line) per row; x is (rows, n), line is (rows,)."""
    line = np.asarray(line, float)[:, None]
    return np.column_stack([(x > line).mean(1), (x == line).mean(1), (x < line).mean(1)])


def home_win_prob(home: np.ndarray, away: np.ndarray) -> np.ndarray:
    m = home - away
    return (m > 0).mean(1) + 0.5 * (m == 0).mean(1)


# --- props ----------------------------------------------------------------------

def simulate_props(rates: pd.DataFrame, minutes: np.ndarray, minutes_sd: np.ndarray,
                   k: dict[str, float], n: int = N_SIMS, seed: int = 0) -> dict[str, np.ndarray]:
    """Draws per stat, shape (players, n). `rates` has one column per stat (per minute)."""
    rng = np.random.default_rng(seed)
    mins = np.clip(minutes[:, None] + rng.standard_normal((len(minutes), n)) * minutes_sd[:, None], 1, 48)
    out = {}
    for s in rates.columns:
        mean = rates[s].values[:, None] * mins
        if k.get(s, 1e6) >= 1e5:
            out[s] = rng.poisson(mean)
        else:
            kk = k[s]
            out[s] = rng.poisson(rng.gamma(kk, mean / kk))
    return out


def prop_probs(draws: dict[str, np.ndarray], rows: np.ndarray, market: str, line: np.ndarray) -> np.ndarray:
    """(over, push, under) for each prop: `rows` indexes the player in `draws`."""
    x = sum(draws[s][rows] for s in COMBOS[market])
    return line_probs(x, line)


# --- calibration ------------------------------------------------------------------

@dataclass
class Calibrator:
    """Logistic recalibration: p' = sigmoid(a * logit(p) + b), fitted on a season the
    model did not train on. a < 1 pulls overconfident probabilities toward the middle."""
    a: float = 1.0
    b: float = 0.0

    def fit(self, p: np.ndarray, y: np.ndarray, iters: int = 50) -> "Calibrator":
        x = _logit(np.asarray(p, float))
        y = np.asarray(y, float)
        a, b = 1.0, 0.0
        for _ in range(iters):                      # Newton steps on the log loss
            q = _sigmoid(a * x + b)
            w = np.clip(q * (1 - q), 1e-9, None)
            g = np.array([((q - y) * x).sum(), (q - y).sum()])
            H = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]]) + 1e-9 * np.eye(2)
            step = np.linalg.solve(H, g)
            a, b = a - step[0], b - step[1]
            if np.abs(step).max() < 1e-8:
                break
        self.a, self.b = float(a), float(b)
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a * _logit(np.asarray(p, float)) + self.b)


def calibrate_lines(p3: np.ndarray, cal: Calibrator) -> np.ndarray:
    """Apply a calibrator to (over, push, under) probabilities, keeping the push share."""
    push = p3[:, 1]
    rest = 1 - push
    over_share = np.divide(p3[:, 0], rest, out=np.full(len(p3), 0.5), where=rest > 0)
    over = cal(np.clip(over_share, 1e-6, 1 - 1e-6)) * rest
    return np.column_stack([over, push, rest - over])


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))
