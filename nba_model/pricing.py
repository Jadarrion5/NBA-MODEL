"""Turn simulations into probabilities at market lines. Shared by the backtest and the live job,
so both price every line with the same code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_model import minutes, sim, stats

GAME_MARKETS = ["h2h", "spreads", "totals"]
CHUNK = 1500                      # player-games simulated at once (memory)


def price_game_lines(gl: pd.DataFrame, h: np.ndarray, a: np.ndarray, pos: pd.Series) -> pd.DataFrame:
    """gl: two-sided game lines (game_id, market, line). h, a: simulated home and away points per
    game (rows in the order of pos). Adds p_a (home or over), p_push and p_b."""
    gl = gl[gl.game_id.isin(pos.index)].copy()
    i = pos[gl.game_id].values
    margin, total = h[i] - a[i], h[i] + a[i]
    line = gl.line.values[:, None]
    x = np.where((gl.market == "totals").values[:, None], total - line, margin + line)
    p_a = (x > 0).mean(1)
    p_push = (x == 0).mean(1)
    is_ml = (gl.market == "h2h").values
    p_a = np.where(is_ml, p_a + 0.5 * p_push, p_a)              # overtime decides a tied margin
    p_push = np.where(is_ml, 0.0, p_push)
    gl["p_a"], gl["p_push"], gl["p_b"] = p_a, p_push, 1 - p_a - p_push
    return gl


def prop_calibrators(d: pd.DataFrame, season_of: pd.Series, fit_seasons: list[str], check_season: str,
                     markets: list[str], n: int) -> dict:
    """Per market: models trained on fit_seasons, recalibrated on check_season results at a
    typical line (the player's recent average, rounded to .5)."""
    seas = d.game_id.map(season_of)
    mm = minutes.MinutesModel().fit(d[seas.isin(fit_seasons)])
    sm = stats.StatModel().fit(d[seas.isin(fit_seasons)])
    full = d[seas == check_season].copy()
    full["cond"] = mm.predict_if_played(full)
    c = full[(full.minutes > 0) & (full.l10_min_avg >= 15)].reset_index(drop=True)
    rates = pd.DataFrame({s: sm.rate(c, s) for s in stats.STATS})
    draws = sim.simulate_props(rates, c.cond.values, mm.sd(c.cond).values, sm.k, n=n, seed=11)
    cals = {}
    for m in markets:
        parts = sim.COMBOS[m]
        base = sum(c[f"l10_{s}_per36"].fillna(c[f"season_{s}_per36"]).fillna(0) for s in parts) / 36 * c.l10_min_avg
        line = np.floor(base.values) + 0.5
        p = sim.prop_probs(draws, np.arange(len(c)), m, line)[:, 0]
        cals[m] = sim.Calibrator().fit(p, (sum(c[s] for s in parts).values > line).astype(float))
    return cals


def player_means(full: pd.DataFrame, mm, sm) -> pd.DataFrame:
    """Per player-game: minutes if he plays, its spread, chance he plays, and mean of each stat.
    `full` must already have cond (minutes if played, scaled on the full roster)."""
    out = full[["game_id", "player_id", "team_id", "cond"]].copy()
    out["min_sd"] = mm.sd(full.cond).values
    out["p_play"] = mm.p_play(full)
    for s in stats.STATS:
        out[f"{s}_mean"] = sm.rate(full, s) * full.cond
    return out


def price_prop_lines(pl: pd.DataFrame, full: pd.DataFrame, mm, sm, cals: dict, n: int,
                     seed: int = 100) -> pd.DataFrame:
    """pl: two-sided prop lines with player_id. Lines for players not in `full` are dropped
    (not on the roster: void). Adds calibrated p_a (over), p_push and p_b."""
    full = full.reset_index(drop=True)
    pl = pl.merge(full[["game_id", "player_id"]].assign(_row=np.arange(len(full))),
                  on=["game_id", "player_id"], how="left")
    pl = pl[pl._row.notna()].reset_index(drop=True)
    need = np.sort(pl._row.unique().astype(int))
    rows = full.iloc[need]
    p3 = np.zeros((len(pl), 3))
    markets = pl.market.unique()
    for start in range(0, len(need), CHUNK):
        part = rows.iloc[start:start + CHUNK]
        rates = pd.DataFrame({s: sm.rate(part, s) for s in stats.STATS})
        draws = sim.simulate_props(rates, part.cond.values, mm.sd(part.cond).values, sm.k,
                                   n=n, seed=seed + start)
        local = pd.Series(np.arange(len(part)), index=need[start:start + CHUNK])
        sel = pl._row.astype(int).isin(local.index).values
        for m in markets:
            s2 = sel & (pl.market == m).values
            if s2.any():
                raw = sim.prop_probs(draws, local[pl._row[s2].astype(int)].values, m, pl.line.values[s2])
                p3[s2] = sim.calibrate_lines(raw, cals[m]) if m in cals else raw
    pl["p_a"], pl["p_push"], pl["p_b"] = p3[:, 0], p3[:, 1], p3[:, 2]
    return pl.drop(columns="_row")
