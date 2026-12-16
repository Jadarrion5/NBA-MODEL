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

RESULT = {"win": "hit", "loss": "miss", "push": "push", "void": "void"}
CLOSE_MAX_AGE = pd.Timedelta(minutes=60)


def as_lines(plays: pd.DataFrame) -> pd.DataFrame:
    """Tracker rows in the backtest's play shape (side a = over / home)."""
    over = plays.outcome.eq("Over")
    return pd.DataFrame({"id": plays.id.values, "game_id": plays.game_id.values, "market": plays.market.values,
                         "player_id": plays.player_id.fillna(-1).astype(int).values,
                         "line": plays.point.astype(float).values,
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


def settle(plays: pd.DataFrame, box: pd.DataFrame, snapshots: pd.DataFrame, tips: pd.Series,
           now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Updates for the plays table, one row per play id. plays: pending prop plays of final games.
    box: their box score rows. snapshots: odds_snapshots rows (with player_id) for those games.
    tips: tip-off time (UTC) by game_id."""
    lines = as_lines(plays)
    g = B.grade(lines, stat_values(lines, box))
    if len(snapshots):
        snaps = snapshots if "home_team" in snapshots else snapshots.assign(home_team=None)   # props only
        snaps = snaps.assign(snapshot_at=pd.to_datetime(snaps.snapshot_at, utc=True))
        two = B.two_sided(snaps)
        tip = pd.Series(pd.to_datetime(tips.values, utc=True), index=pd.Index(tips.index, name="game_id"))
        close = B.at_snapshot(two, tip, max_before=CLOSE_MAX_AGE)
        g = B.add_clv(g, close)
    else:
        g["close_fair"], g["clv"] = np.nan, np.nan
    now = now or pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({"id": g.id, "result": g.result.map(RESULT), "profit_units": g.profit.round(4),
                         "closing_point": g.line, "closing_novig_prob": g.close_fair.round(5),
                         "clv": g.clv.round(5), "settled_at": now})
