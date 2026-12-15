"""Write the backtest report (markdown) from the files scripts/backtest.py saved.

    python scripts/backtest_report.py            # writes reports/backtest_2025-26.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import backtest as B, config  # noqa: E402

BT = config.BACKTEST_DIR
NAMES = {"h2h": "Moneyline", "spreads": "Spread", "totals": "Total",
         "props:player_points": "Points", "props:player_points_rebounds_assists": "PRA",
         "player_points": "Points", "player_points_rebounds_assists": "PRA"}
BOOK_NAMES = {"novig": "Novig", "kalshi": "Kalshi", "courtside": "Courtside", "pinnacle": "Pinnacle",
              "draftkings": "DraftKings", "fanduel": "FanDuel", "williamhill_us": "Caesars",
              "circasports": "Circa", "prizepicks": "PrizePicks", "underdog": "Underdog"}


def pct(x, d=1):
    return "" if pd.isna(x) else f"{100 * x:+.{d}f}%"


def plain_pct(x, d=1):
    return "" if pd.isna(x) else f"{100 * x:.{d}f}%"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


def play_table(plays: pd.DataFrame) -> pd.DataFrame:
    p = plays[(plays.ev >= B.EV_THRESHOLD) & (plays.result != "void")]
    rows = []
    for g, d in list(p.groupby("group")) + [("ALL", p)]:
        n = len(d)
        roi = d.profit.mean() if n else np.nan
        half = 1.96 * d.profit.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        dec = d[d.result.isin(["win", "loss"])]
        rows.append({"Market": NAMES.get(g, "All markets" if g == "ALL" else g), "Plays": n,
                     "Hit rate": plain_pct((dec.result == "win").mean()),
                     "Avg price": f"{d.price.mean():.2f}",
                     "Units won": f"{d.profit.sum():+.1f}", "ROI": pct(roi),
                     "ROI 95% range": f"{pct(roi - half)} to {pct(roi + half)}",
                     "Avg CLV": pct(d.clv.mean()), "Beat close": plain_pct((d.clv.dropna() > 0).mean(), 0)})
    return pd.DataFrame(rows)


def by_month(plays: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    p = plays[(plays.ev >= B.EV_THRESHOLD) & (plays.result != "void") & plays.group.str.startswith("props")]
    month = p.game_id.map(pd.to_datetime(games.set_index("game_id").game_date)).dt.strftime("%Y-%m")
    t = p.groupby(month).agg(plays=("profit", "size"), units=("profit", "sum"), roi=("profit", "mean"),
                             clv=("clv", "mean")).reset_index()
    return pd.DataFrame({"Month": t.iloc[:, 0], "Prop plays": t.plays, "Units won": t.units.map(lambda v: f"{v:+.1f}"),
                         "ROI": t.roi.map(pct), "Avg CLV": t.clv.map(pct)})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--season", default=config.BACKTEST_SEASON)
    args = ap.parse_args()
    s = args.season
    meta = json.loads((BT / f"meta_{s}.json").read_text())
    games = pd.read_parquet(config.DATA_DIR / "intermediate" / "games.parquet")
    v1 = {n: pd.read_parquet(BT / f"plays_{n}_{s}.parquet") for n in ["client_platforms", "all_priced_books"]}
    v2 = {n: pd.read_parquet(BT / f"plays_v2_{n}_{s}.parquet") for n in ["client_platforms", "all_priced_books"]}
    ll = pd.read_csv(BT / f"log_loss_v2_{s}.csv")
    cal = pd.read_csv(BT / f"calibration_{s}.csv")
    dfs2 = pd.read_csv(BT / f"dfs_picks_v2_{s}.csv")

    ll_t = pd.DataFrame({"Market": ll.market.map(NAMES), "Lines": ll.lines,
                         "Model alone": ll.model.map("{:.4f}".format),
                         "Market price (no-vig)": ll.market_price.map("{:.4f}".format),
                         "Model + market": ll.model_plus_market.map("{:.4f}".format)})
    vm = pd.read_csv(BT / f"model_vs_market_{s}.csv")
    brier_t = pd.DataFrame({"Market": vm.market.map(NAMES), "Lines": vm.lines,
                            "Model alone": vm.model_brier.map("{:.4f}".format),
                            "Market price (no-vig)": vm.market_brier.map("{:.4f}".format)})
    ml = cal[cal.market == "h2h"]
    cal_t = pd.DataFrame({"Model said home wins": ml.bucket.map(lambda b: b.replace("(-0.001", "(0")), "Games": ml.n,
                          "Model average": ml.model_p.map(plain_pct), "Home actually won": ml.actual.map(plain_pct)})
    d2 = dfs2.copy()
    label = {"(0.499, 0.55]": "50 to 55%", "(0.55, 0.577]": "55 to 57.7%", "(0.577, 0.6]": "57.7 to 60%",
             "(0.6, 0.65]": "60 to 65%", "(0.65, 1.0]": "65% and up"}
    dfs_t = pd.DataFrame({"Platform": d2.bookmaker.map(BOOK_NAMES), "Market": d2.market.map(NAMES),
                          "Model probability": d2.bucket.map(label).fillna(d2.bucket), "Picks": d2.picks,
                          "Hit rate": d2.hit_rate.map(plain_pct)})
    hi = d2[d2.bucket != "(0.499, 0.55]"].assign(hits=lambda x: x.hit_rate * x.picks)
    hi = hi.groupby(["bookmaker", "market"]).agg(picks=("picks", "sum"), hits=("hits", "sum")).reset_index()
    dfs_hi = pd.DataFrame({"Platform": hi.bookmaker.map(BOOK_NAMES), "Market": hi.market.map(NAMES),
                           "Picks at 55%+": hi.picks, "Hit rate": (hi.hits / hi.picks).map(plain_pct),
                           "95% range": [f"{plain_pct(r - 1.96 * np.sqrt(r * (1 - r) / n))} to "
                                         f"{plain_pct(r + 1.96 * np.sqrt(r * (1 - r) / n))}"
                                         for r, n in zip(hi.hits / hi.picks, hi.picks)]})

    # summary numbers, computed so the text always matches the tables
    pb = v2["all_priced_books"]
    pb = pb[(pb.ev >= B.EV_THRESHOLD) & (pb.result != "void") & pb.group.str.startswith("props")]
    prop_roi = {g: d.profit.mean() for g, d in pb.groupby("group")}
    all_roi, all_half = pb.profit.mean(), 1.96 * pb.profit.std(ddof=1) / np.sqrt(len(pb))
    hi_rate = hi.hits / hi.picks

    out = f"""# Backtest report: NBA {s} season

Every number below comes from a walk-forward test on the {s} season, which the
models never trained on. Each game was predicted using only information available
before it, priced against real odds captured about 8.6 hours before tip-off, and
graded against the final box score. {meta['games']:,} games, {meta['sims']:,}
simulations per game.

## Summary

- **Player props show a small edge when the model is combined with the market.**
  The combined probability was more accurate than the market price alone for
  points and PRA, and its prop plays made {pct(all_roi)} per play together
  ({len(pb):,} plays at the best price across the priced books; points
  {pct(prop_roi.get("props:player_points"))}, PRA {pct(prop_roi.get("props:player_points_rebounds_assists"))} on their own, a split that moves a lot
  with small model changes). One season is not enough to rule out luck (95%
  range {pct(all_roi - all_half)} to {pct(all_roi + all_half)}), so start with small stakes and track it.
- **PrizePicks and Underdog are the clearest result.** When the combined
  probability was 55% or more, the model's side hit {plain_pct(hi_rate.min())} to {plain_pct(hi_rate.max())}, above the
  54.2% break-even of flex entries. Much of this comes from catching their fixed
  line after the sharp books have moved, so it depends on fresh odds data.
- **Game lines (moneyline, spread, total) show no edge.** The market price is
  more accurate than the model, combined or not, and those plays lost money. The
  dashboard will show game-line numbers as information, not as plays.
- **Closing line value** (whether the price moved your way before tip-off) is
  shown for every group. It is the fastest early check of whether an edge is real.

## How the test was run

- Training: 2021-22 to 2024-25. Tested on {s}, held out.
- Team ratings were refitted every day using only earlier games. Player models
  were trained once on the training seasons and not updated during {s}
  (the live system retrains weekly, so live accuracy should be slightly better).
- Model changes are chosen and checked on 2024-25 only, never on {s}. The last
  one: minutes for players back from an absence (missed games had been counted
  as zero minutes, which projected them about 3 minutes low on 2024-25).
- Prices: the snapshot around 11:00 ET (or 3 hours before the first tip-off)
  is the price taken. Closing price: the last snapshot before tip-off.
- A play: expected value of at least {B.EV_THRESHOLD:.0%} at the best price on the
  chosen platforms, 1 unit each. Pushes return the stake. Props for players who
  did not play are void.
- Injuries: the official injury report archive was not used. Players who were
  inactive for a game (not in the box score) are treated as out, which assumes
  the late injury news was known at decision time.
- Two versions are shown. Version 1 was the rule set fixed before the test.
  After it showed the model alone overstated its edge, version 2 combined the
  model with the market price, with the weights learned month by month from
  earlier months only. Both are reported so nothing is hidden.

## Accuracy: model, market and combined

Log loss at the market's main line (lower is better). The market price is the
no-vig probability, from Pinnacle where available.

{md(ll_t)}

The model alone is less accurate than the market everywhere. Combined with the
market, it improves on the market for both prop markets, and does not for game lines.

Brier score, model alone against the market (lower is better):

{md(brier_t)}

Moneyline calibration (model alone): when the model gave the home team a given
chance, how often the home team won.

{md(cal_t)}

## Results: version 2 (model + market), your platforms

Novig and Kalshi (Courtside is not in the historical odds data; Kalshi has no
player props in it).

{md(play_table(v2['client_platforms']))}

Moneyline note: these plays are mostly underdogs (average price about 4.8). Their
closing line value looks positive, but the standard way of removing the margin
overstates underdogs' chances, so it flatters these plays. The loss is the
better guide here.

## Results: version 2, best price across all priced books

Novig, Kalshi, Pinnacle, DraftKings, FanDuel, Caesars.

{md(play_table(v2['all_priced_books']))}

Prop results by month (all priced books; prop odds were downloaded for the
regular season only):

{md(by_month(v2['all_priced_books'], games))}

## Results: version 1 (model alone, rules fixed before the test)

Best price across all priced books.

{md(play_table(v1['all_priced_books']))}

The model alone made a small profit (+1.2% per play) on many more plays, but
its closing line value was negative and it claimed edges of 14% and more on
average, far above what it delivered. That gap is why version 2 combines it with
the market: fewer plays, each with a realistic edge estimate.

## PrizePicks and Underdog

These apps do not price each pick, so the test shows how often the model's side
hit at their standard line, by how confident the model was (version 2). Typical
break-even rates: about 54.2% for 5 and 6-pick flex entries and 57.7% for a
2-pick power entry (check the current payouts in each app).

Picks where the model gave its side 55% or more:

{md(dfs_hi)}

All picks by model probability:

{md(dfs_t)}

## What this means for using the model

1. Focus on player props, and on PrizePicks and Underdog picks at 55% or more.
   Use the combined probability, not the model alone.
2. Treat game-line numbers as information only for now.
3. Track closing line value from day one. If props keep beating the close, the
   edge is real; if not, the dashboard will show it quickly.
4. Points and PRA were tested here. The other prop markets use the same model,
   but have not been backtested against real prices.

ROI ranges are approximate 95% ranges from the spread of results. A range that
includes zero means the season alone cannot rule out luck.
"""
    path = config.ROOT / "reports" / f"backtest_{s}.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(out, encoding="utf-8")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
