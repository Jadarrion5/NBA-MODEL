"""Settle logged plays once their games are final: result, profit, closing line value.

Grading and CLV reuse the backtest functions (backtest.grade, backtest.add_clv), so the
tracker is scored exactly like the backtest: the closing price is the last stored snapshot
before tip-off, at most 60 minutes old; the closing fair probability is Pinnacle's no-vig
price at that line, else the average of the priced books.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_model import backtest as B
from nba_model import sim

GAME_MARKETS = ["h2h", "spreads", "totals"]
RESULT = {"win": "hit", "loss": "miss", "push": "push", "void": "void"}
CLOSE_MAX_AGE = pd.Timedelta(minutes=60)


def as_lines(plays: pd.DataFrame, home: pd.Series | None = None) -> pd.DataFrame:
    """Tracker rows in the backtest's play shape (side a = over / home; spreads as the home
    team's handicap, moneylines at 0). home: home team name by game_id, for spreads and moneylines."""
    team = plays.market.isin(["h2h", "spreads"])
    if team.any() and (home is None or plays.game_id[team].map(home).isna().any()):
        raise ValueError("game lines need the home team's name")
    over = plays.outcome.eq("Over") if home is None else plays.outcome.eq("Over") | (
        team & plays.outcome.eq(plays.game_id.map(home)))
    point = plays.point.astype(float)
    point = point.mask(plays.market.eq("h2h"), 0.0).mask(plays.market.eq("spreads") & ~over, -point)
    return pd.DataFrame({"id": plays.id.values, "game_id": plays.game_id.values, "market": plays.market.values,
                         "player_id": plays.player_id.fillna(-1).astype(int).values,
                         "line": point.values,
                         "side": np.where(over, "a", "b"),
                         "price": plays.price_taken_decimal.astype(float).values})


def stat_values(lines: pd.DataFrame, box: pd.DataFrame) -> pd.Series:
    """The player's stat for each prop line; NaN (void) if he did not play."""
    b = box.set_index(["game_id", "player_id"])
    key = list(zip(lines.game_id, lines.player_id))
    rows = b.reindex(key)
    played = rows.minutes.fillna(0).values > 0
    out = np.full(len(lines), np.nan)
    for m in lines.market.unique():
        k = (lines.market == m).values
        val = sum(rows[s].values for s in sim.COMBOS[m]).astype(float)
        out[k] = np.where(played, val, np.nan)[k]
    return pd.Series(out, index=lines.index)


def game_values(lines: pd.DataFrame, games: pd.DataFrame) -> np.ndarray:
    """Home margin (total points for totals) for each game line."""
    g = games.set_index("game_id")
    h, a = (g[c].astype(float).reindex(lines.game_id).values for c in ("home_score", "away_score"))
    return np.where(lines.market == "totals", h + a, h - a)


def settle(plays: pd.DataFrame, box: pd.DataFrame, snapshots: pd.DataFrame, tips: pd.Series,
           now: pd.Timestamp | None = None, games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Updates for the plays table, one row per play id. plays: pending plays of final games.
    box: their box score rows. snapshots: odds_snapshots rows (with player_id) for those games.
    tips: tip-off time (UTC) by game_id. games: game_id, home_team (name in the odds feed),
    home_score and away_score, needed when plays holds game lines."""
    home = None if games is None else games.set_index("game_id").home_team
    lines = as_lines(plays, home)
    gl = lines.market.isin(GAME_MARKETS)
    value = pd.Series(np.nan, index=lines.index)
    if gl.any():
        value[gl] = game_values(lines[gl], games)
    if (~gl).any():
        value[~gl] = stat_values(lines[~gl], box)
    g = B.grade(lines, value)
    if len(snapshots):
        snaps = snapshots.assign(home_team=None if home is None else snapshots.game_id.map(home))
        snaps = snaps.assign(snapshot_at=pd.to_datetime(snaps.snapshot_at, utc=True))
        two = B.two_sided(snaps)
        tip = pd.Series(pd.to_datetime(tips.values, utc=True), index=pd.Index(tips.index, name="game_id"))
        close = B.at_snapshot(two, tip, max_before=CLOSE_MAX_AGE)
        g = B.add_clv(g, close)
    else:
        g["close_fair"], g["clv"] = np.nan, np.nan
    now = now or pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({"id": g.id, "result": g.result.map(RESULT), "profit_units": g.profit.round(4),
                         "closing_point": plays.point.astype(float).values, "closing_novig_prob": g.close_fair.round(5),
                         "clv": g.clv.round(5), "settled_at": now})
