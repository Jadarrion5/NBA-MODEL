"""Turn priced lines into rows for the dashboard tables (projections, player_projections).

Used by the live job (written to Supabase) and by the local preview (written to a
JSON file). One row per side of each line, per book.

Flagging (DECISIONS 43, 68): a play is flagged when the combined probability gives
EV >= 3% at one of the client's priced platforms, on player props only, and only in
markets the backtest tested (those with fitted model + market weights: points and PRA).
Untested markets are shown with their numbers but never flagged: there the combined
probability is the market alone, so a flag would only mean one platform's price is off
the other books' average, which was never tested. Game lines are shown as information
and never flagged until the model beats the market there. The platform's price must also
be at least as good as the best price at the other priced books for the same line
(DECISIONS 75); a line no other book has is judged on EV alone. PrizePicks and Underdog picks
are flagged when the combined probability of the side is at least 55%, in the same
tested markets; they carry no EV because those apps do not price each pick.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_model import backtest as B
from nba_model import sim

GAME_MARKETS = ["h2h", "spreads", "totals"]
DFS_MIN_PROB = 0.55


def projection_rows(lines: pd.DataFrame, game_means: pd.DataFrame, player_means: pd.DataFrame,
                    games: pd.DataFrame, team_names: dict[int, str],
                    tested: set[str] | None = None) -> pd.DataFrame:
    """lines: priced two-sided lines (game_id, market, player_id, line, bookmaker, price_a,
    price_b, p_a, p_push, p_b combined, model_only_a). Returns projections-table rows.
    tested: markets that may be flagged (None: every prop market, as in the backtest files)."""
    g = games.set_index("game_id")
    gm = game_means.set_index("game_id")
    pm = player_means.set_index(["game_id", "player_id"])
    rows = []
    for side, other in (("a", "b"), ("b", "a")):
        x = lines.copy()
        gl = x.market.isin(GAME_MARKETS)
        home = x.game_id.map(g.home_team_id).map(team_names)
        away = x.game_id.map(g.away_team_id).map(team_names)
        if side == "a":
            x["outcome"] = np.where(gl & (x.market != "totals"), home, "Over")
        else:
            x["outcome"] = np.where(gl & (x.market != "totals"), away, "Under")
        # the line from this side's point of view (spreads: each team's own handicap)
        x["point"] = np.where(x.market == "h2h", np.nan,
                              np.where((x.market == "spreads") & (side == "b"), -x.line, x.line))
        x["model_prob"] = x[f"p_{side}"]
        x["push_prob"] = x.p_push
        x["model_only_prob"] = x.model_only_a if side == "a" else 1 - x.model_only_a
        x["model_only_prob"] = x.model_only_prob * (1 - x.p_push)
        x["market_price_decimal"] = x[f"price_{side}"]
        fair_a = B.fair_prob_a(x.price_a, x.price_b)
        x["novig_prob"] = fair_a if side == "a" else 1 - fair_a
        is_dfs = x.bookmaker.isin(B.DFS_BOOKS)
        x["ev"] = np.where(is_dfs, np.nan, B.ev(x.model_prob, x.push_prob, x.market_price_decimal))
        x["fair_price_decimal"] = 1 / x.model_prob.clip(lower=1e-6)
        # projected value: the margin for this side's team, the total, or the player's stat
        margin = x.game_id.map(gm.exp_home_pts - gm.exp_away_pts)
        total = x.game_id.map(gm.exp_home_pts + gm.exp_away_pts)
        x["model_mean"] = np.where(x.market == "totals", total,
                                   np.where(side == "a", margin, -margin))
        x["model_sd"] = np.where(x.market == "totals", x.game_id.map(gm.total_sd), x.game_id.map(gm.margin_sd))
        props = ~gl
        if props.any():
            key = list(zip(x.game_id[props], x.player_id[props].astype(int)))
            means = pm.reindex(key)
            for m in x.market[props].unique():
                k = (x.market[props] == m).values
                stat_mean = sum(means[f"{s}_mean"].values for s in sim.COMBOS[m])
                x.loc[x.index[props][k], "model_mean"] = stat_mean[k]
            x.loc[props, "model_sd"] = np.nan
        ok = props & (x.market.isin(tested) if tested is not None else True)
        ref = B.best_reference_price(x, side)
        good_price = ref.isna() | (x.market_price_decimal >= ref - 1e-9)
        x["flagged"] = ok & np.where(
            is_dfs, x.model_prob >= DFS_MIN_PROB,
            x.bookmaker.isin(B.CLIENT_PRICED) & (x.ev >= B.EV_THRESHOLD) & good_price)
        rows.append(x)
    out = pd.concat(rows, ignore_index=True)
    out["player_id"] = out.player_id.where(out.player_id >= 0).astype("Int64")   # integer column, null for game lines
    cols = ["game_id", "market", "outcome", "player_id", "point", "bookmaker", "model_mean", "model_sd",
            "model_prob", "model_only_prob", "push_prob", "fair_price_decimal", "market_price_decimal",
            "novig_prob", "ev", "flagged"]
    return out[cols]


def player_projection_rows(player_means: pd.DataFrame) -> pd.DataFrame:
    p = player_means.copy()
    out = pd.DataFrame({"game_id": p.game_id, "player_id": p.player_id.astype(int), "team_id": p.team_id.astype(int),
                        "status_assumed": "active", "minutes": p.cond.round(2), "play_prob": p.p_play.round(4)})
    for s in ["pts", "reb", "ast", "fg3m", "stl", "blk"]:
        out[f"{s}_mean"] = p[f"{s}_mean"].round(2)
    return out
