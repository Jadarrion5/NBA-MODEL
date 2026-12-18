"""Backtest building blocks: two-sided lines, picks, grading and closing line value.

Rules are in DECISIONS 41. Every price is a two-sided line: side "a" is the home
team (moneyline, spread) or the over (total, props); side "b" is the other side.
`line` is the home team's handicap for spreads, the total for totals and props,
and 0 for the moneyline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


PRICED_BOOKS = ["novig", "kalshi", "courtside", "pinnacle", "draftkings", "fanduel",
                "williamhill_us", "circasports"]
CLIENT_PRICED = ["novig", "kalshi", "courtside"]
DFS_BOOKS = ["prizepicks", "underdog"]
SHARP = "pinnacle"
EV_THRESHOLD = 0.03
KEY = ["game_id", "market", "player_id", "line"]


def two_sided(odds: pd.DataFrame) -> pd.DataFrame:
    """One row per (snapshot, book, game, market, player, line) with price_a and price_b."""
    o = odds.copy()
    o["player_id"] = o["player_id"].fillna(-1).astype(int) if "player_id" in o else -1
    is_home = o.outcome == o.home_team
    gl = o.market.isin(["h2h", "spreads"])
    o["side"] = np.where(gl, np.where(is_home, "a", "b"),
                         np.where(o.outcome.str.lower() == "over", "a", "b"))
    pt = o.point.astype(float)
    o["line"] = np.where(o.market == "h2h", 0.0,
                         np.where(o.market == "spreads", np.where(is_home, pt, -pt), pt))
    idx = ["snapshot_at", "bookmaker"] + KEY
    w = o.pivot_table(index=idx, columns="side", values="price_decimal", aggfunc="first").reset_index()
    w = w.rename(columns={"a": "price_a", "b": "price_b"})
    if "price_a" not in w or "price_b" not in w:
        return pd.DataFrame(columns=idx + ["price_a", "price_b"])
    return w.dropna(subset=["price_a", "price_b"])


def main_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """Per snapshot, book, game, market and player: the line with prices closest to even."""
    d = lines.assign(_gap=(1 / lines.price_a - 1 / lines.price_b).abs())
    d = d.sort_values("_gap").drop_duplicates(["snapshot_at", "bookmaker", "game_id", "market", "player_id"])
    return d.drop(columns="_gap")


def at_snapshot(lines: pd.DataFrame, tips: pd.Series, kind_times: pd.DataFrame | None = None,
                last: bool = True, max_before: pd.Timedelta | None = None) -> pd.DataFrame:
    """Keep, per game, book and market, the latest snapshot strictly before tip-off.
    `kind_times` (game_id, snapshot_at) restricts the snapshots considered first."""
    d = lines.merge(tips.rename("tip").reset_index(), on="game_id")
    d = d[d.snapshot_at < d.tip]
    if max_before is not None:                 # e.g. a close must be near tip-off, not a pulled line
        d = d[d.snapshot_at >= d.tip - max_before]
    if kind_times is not None:
        d = d.merge(kind_times, on=["game_id", "snapshot_at"])
    d = d.sort_values("snapshot_at")
    keep = d.groupby(["game_id", "bookmaker", "market"]).snapshot_at.transform("max" if last else "min")
    return d[d.snapshot_at == keep].drop(columns="tip")


def fair_prob_a(price_a, price_b):
    """No-vig probability of side a (multiplicative, DECISIONS 28)."""
    ia, ib = 1 / np.asarray(price_a, float), 1 / np.asarray(price_b, float)
    return ia / (ia + ib)


def ev(p_win, p_push, price):
    """Expected profit per unit: win pays price - 1, push returns the stake."""
    return p_win * (price - 1) - (1 - p_win - p_push)


def pick_plays(cand: pd.DataFrame, books: list[str], threshold: float = EV_THRESHOLD) -> pd.DataFrame:
    """Best side and price per (game, market, player) among `books`, kept if EV >= threshold.

    cand needs bookmaker, KEY, price_a, price_b and model p_a, p_push, p_b."""
    c = cand[cand.bookmaker.isin(books)]
    sides = []
    for s, other in (("a", "b"), ("b", "a")):
        x = c.assign(side=s, price=c[f"price_{s}"], p_win=c[f"p_{s}"], p_lose=c[f"p_{other}"])
        sides.append(x)
    x = pd.concat(sides, ignore_index=True)
    x["ev"] = ev(x.p_win, x.p_push, x.price)
    x = x.sort_values("ev", ascending=False).drop_duplicates(["game_id", "market", "player_id"])
    return x[x.ev >= threshold].reset_index(drop=True)


def best_reference_price(lines: pd.DataFrame, side: str) -> pd.Series:
    """Best price on `side` ("a" or "b") among the priced books that are not the client's
    (Pinnacle, DraftKings, FanDuel, Caesars, Circa) for the same game, market, player and
    line, aligned to `lines`. NaN when none of them has that line."""
    ref = lines[lines.bookmaker.isin([b for b in PRICED_BOOKS if b not in CLIENT_PRICED])]
    best = ref.groupby(KEY)[f"price_{side}"].max().rename("_ref").reset_index()
    return pd.Series(lines[KEY].merge(best, on=KEY, how="left")._ref.values, index=lines.index)


def grade(plays: pd.DataFrame, value: pd.Series) -> pd.DataFrame:
    """Result per play from `value` (aligned to plays): home margin for moneyline and
    spreads, total points for totals, the stat for props; NaN means void."""
    p = plays.copy()
    v = value.values
    # side a wins when value + line > 0 for spreads and moneyline, value > line for the rest
    score = np.where(p.market.isin(["h2h", "spreads"]), v + p.line.values, v - p.line.values)
    a_result = np.sign(score)
    res = np.where(p.side == "a", a_result, -a_result)
    p["result"] = np.select([np.isnan(v), res > 0, res == 0], ["void", "win", "push"], "loss")
    p["profit"] = np.select([p.result == "win", p.result == "loss"], [p.price - 1, -1.0], 0.0)
    return p


def add_clv(plays: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Closing no-vig probability of the side taken, and CLV = price x p_close - 1.

    Pinnacle at close if it has the same line, else the average no-vig of the priced
    books at close with that line. NaN when nobody closed that line."""
    c = close[close.bookmaker.isin(PRICED_BOOKS)].copy()
    c["fair_a"] = fair_prob_a(c.price_a, c.price_b)
    sharp = c[c.bookmaker == SHARP].groupby(KEY).fair_a.mean().rename("sharp")
    cons = c.groupby(KEY).fair_a.mean().rename("cons")
    f = pd.concat([sharp, cons], axis=1).reset_index()
    f["close_fair_a"] = f.sharp.fillna(f.cons)
    p = plays.merge(f[KEY + ["close_fair_a"]], on=KEY, how="left")
    p["close_fair"] = np.where(p.side == "a", p.close_fair_a, 1 - p.close_fair_a)
    p["clv"] = p.price * p.close_fair - 1
    return p.drop(columns="close_fair_a")


def summarize(graded: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = graded[graded.result != "void"]
    out = g.groupby(by).agg(
        plays=("result", "size"), wins=("result", lambda r: (r == "win").sum()),
        losses=("result", lambda r: (r == "loss").sum()), pushes=("result", lambda r: (r == "push").sum()),
        profit=("profit", "sum"), avg_ev=("ev", "mean"), avg_price=("price", "mean"),
        avg_clv=("clv", "mean"), beat_close=("clv", lambda c: (c.dropna() > 0).mean()),
        clv_known=("clv", lambda c: c.notna().mean()))
    out["hit_rate"] = out.wins / (out.wins + out.losses)
    out["roi"] = out.profit / out.plays
    return out.reset_index()



# --- model and market combined -------------------------------------------------------

def market_fair(lines: pd.DataFrame) -> pd.DataFrame:
    """No-vig probability of side a per line: Pinnacle when it has the line, else the
    average of the priced books with that line."""
    c = lines[lines.bookmaker.isin(PRICED_BOOKS)].copy()
    c["fair_a"] = fair_prob_a(c.price_a, c.price_b)
    sharp = c[c.bookmaker == SHARP].groupby(KEY).fair_a.mean().rename("sharp")
    cons = c.groupby(KEY).fair_a.mean().rename("cons")
    f = pd.concat([sharp, cons], axis=1).reset_index()
    f["mkt_a"] = f.sharp.fillna(f.cons)
    return f[KEY + ["mkt_a"]]


def _lg(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


@dataclass
class Blend:
    """P(a) = sigmoid(w_model * logit(model) + w_market * logit(market) + bias).
    Default: the market alone (used until there is history to fit on)."""
    w_model: float = 0.0
    w_market: float = 1.0
    bias: float = 0.0

    def fit(self, p_model, p_market, y, ridge: float = 1.0) -> "Blend":
        X = np.column_stack([_lg(p_model), _lg(p_market), np.ones(len(y))])
        y = np.asarray(y, float)
        w = np.array([0.0, 1.0, 0.0])
        prior = np.array([0.0, 1.0, 0.0])                 # shrink toward "market alone"
        for _ in range(50):
            q = 1 / (1 + np.exp(-X @ w))
            g = X.T @ (q - y) + ridge * (w - prior)
            H = (X * (q * (1 - q))[:, None]).T @ X + ridge * np.eye(3)
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w_model, self.w_market, self.bias = map(float, w)
        return self

    def __call__(self, p_model, p_market):
        z = self.w_model * _lg(p_model) + self.w_market * _lg(p_market) + self.bias
        return 1 / (1 + np.exp(-z))
