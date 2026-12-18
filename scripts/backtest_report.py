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
NAMES = {"h2h": "Moneyline", "spreads": "Spread", "totals": "Total", "home_win": "Home win",
         "player_rebounds": "Rebounds", "player_assists": "Assists", "player_threes": "Threes",
         "player_steals": "Steals", "player_blocks": "Blocks", "player_blocks_steals": "Blocks + steals",
         "player_points_rebounds": "Pts + reb", "player_points_assists": "Pts + ast",
         "player_rebounds_assists": "Reb + ast",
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


def bucket_label(b: str) -> str:
    lo, hi = b.strip("([]").split(",")
    return f"{100 * max(float(lo), 0):.0f} to {100 * float(hi):.0f}%"


def calibration_tables(cal2: pd.DataFrame) -> str:
    """Per market: the combined probability (what the dashboard shows) and the no-vig market
    price, by predicted bucket, against how often that side actually won."""
    parts = []
    for m in [m for m in NAMES if m in set(cal2.market)]:
        c = cal2[cal2.market == m]
        a, b = c[c.probability == "model_plus_market"], c[c.probability == "market_price"]
        t = a.merge(b, on="bucket", how="outer", suffixes=("", "_m")).sort_values("bucket")
        tab = pd.DataFrame({"Predicted": t.bucket.map(bucket_label), "Lines": t.n.fillna(0).astype(int),
                            "Combined said": t.predicted.map(plain_pct), "Actually won": t.actual.map(plain_pct),
                            "Market lines": t.n_m.fillna(0).astype(int), "Market said": t.predicted_m.map(plain_pct),
                            "Won (market buckets)": t.actual_m.map(plain_pct)})
        parts.append(f"**{NAMES[m]}**\n\n{md(tab)}")
    return "\n\n".join(parts)


def before_after(before: dict, after: dict) -> pd.DataFrame:
    rows = []
    for name, label in [("client_platforms", "Your platforms"), ("all_priced_books", "All priced books")]:
        for when, plays in (("Box score (hindsight)", before[name]), ("Injury report at decision time", after[name])):
            p = plays[(plays.ev >= B.EV_THRESHOLD) & (plays.result != "void") & plays.group.str.startswith("props")]
            rows.append({"Prices": label, "Who plays": when, "Prop plays": len(p),
                         "Units won": f"{p.profit.sum():+.1f}", "ROI": pct(p.profit.mean()),
                         "Avg CLV": pct(p.clv.mean()), "Beat close": plain_pct((p.clv.dropna() > 0).mean(), 0)})
    return pd.DataFrame(rows)


def holdout_section(h: dict, cal: pd.DataFrame) -> str:
    hw = h["home_win"]
    props = pd.DataFrame([{"Market": NAMES.get(m, m), "Lines": v["lines"], "Over hit": plain_pct(v["over_hit"]),
                           "Model P(over)": plain_pct(v["mean_p_over"]), "Log loss": f"{v['log_loss']:.4f}",
                           "Hit-rate only": f"{v['hit_rate_log_loss']:.4f}"} for m, v in h["props"].items()])
    mae = pd.DataFrame([{"Stat": {"pts": "Points", "reb": "Rebounds", "ast": "Assists"}[k],
                         "Model error": f"{v['model']:.2f}", "Last-10 average error": f"{v['last10_average']:.2f}"}
                        for k, v in h["stat_mae"].items()] +
                       [{"Stat": "Minutes", "Model error": f"{h['minutes_mae']['model']:.2f}",
                         "Last-10 average error": f"{h['minutes_mae']['last10_average']:.2f}"}])
    cal_parts = []
    for m in ["home_win", "player_points", "player_points_rebounds_assists", "player_rebounds", "player_assists",
              "player_threes"]:
        c = cal[cal.market == m]
        cal_parts.append(f"**{NAMES.get(m, m)}**\n\n" + md(pd.DataFrame({
            "Predicted": c.bucket.map(bucket_label), "Lines": c.n, "Model said": c.predicted.map(plain_pct),
            "Actually hit": c.actual.map(plain_pct)})))
    return f"""## Untouched check: the {h['season']} season so far

The model the dashboard uses, frozen on {h['fit_seasons'][0]} to {h['fit_seasons'][-1]}, checked on
{h['games']} {h['season']} games ({h['first']} to {h['last']}) that no training, tuning or weight fit
has seen. Who plays comes from the official injury report at 10:55 AM ET. No odds are stored for
this season (they would cost about 24,000 Odds API credits), so this checks accuracy and
calibration only; ROI and CLV against the market on {h['season']} come from the live Tracker.

Home win: log loss {hw['log_loss']:.4f} (baseline {hw['baseline_log_loss']:.4f}, the home team at its
usual win rate), Brier {hw['brier']:.4f} (baseline {hw['baseline_brier']:.4f}), winner picked
{plain_pct(hw['accuracy'])}. Average miss: margin {h['margin_mae']:.1f} points, total {h['total_mae']:.1f} points.

Props: each rotation player who played gets a line at his recent average, priced by the live
code with the per-market calibration (model alone, no market).

{md(props)}

Average error per player-game, against simply using his last-10 average:

{md(mae)}

Calibration (when the model said a given chance, how often it hit):

{chr(10).join(p + chr(10) for p in cal_parts)}"""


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
    cal2 = pd.read_csv(BT / f"calibration_v2_{s}.csv")
    old = BT / "box_injuries"
    before = {n: pd.read_parquet(old / f"plays_v2_{n}_{s}.parquet") for n in ["client_platforms", "all_priced_books"]}
    hfile = BT / f"holdout_{config.LIVE_SEASON}.json"
    holdout = (holdout_section(json.loads(hfile.read_text()), pd.read_csv(BT / f"holdout_{config.LIVE_SEASON}_calibration.csv"))
               if hfile.exists() else "")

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
    v1p = v1["all_priced_books"]
    v1p = v1p[(v1p.ev >= B.EV_THRESHOLD) & (v1p.result != "void")]
    v1_roi, v1_ev = v1p.profit.mean(), v1p.ev.mean()
    mlp = v2["client_platforms"]
    ml_price = mlp[(mlp.ev >= B.EV_THRESHOLD) & (mlp.group == "h2h")].price.mean()
    ob = before["all_priced_books"]
    old_roi = ob[(ob.ev >= B.EV_THRESHOLD) & (ob.result != "void") & ob.group.str.startswith("props")].profit.mean()

    out = f"""# Backtest report: NBA {s} season

Every number below comes from a walk-forward test on the {s} season, which the
models never trained on. Each game was predicted using only information available
before it, including who was ruled out on the official injury report at that time,
priced against real odds captured about 8.6 hours before tip-off, and graded
against the final box score. {meta['games']:,} games, {meta['sims']:,}
simulations per game.

## Summary

- **With the injury report as it stood at decision time, player props show no
  clear edge.** Prop plays made {pct(all_roi)} per play ({len(pb):,} plays at the
  best price across the priced books; points {pct(prop_roi.get("props:player_points"))}, PRA
  {pct(prop_roi.get("props:player_points_rebounds_assists"))}), 95% range {pct(all_roi - all_half)} to {pct(all_roi + all_half)}. Average closing line value
  {pct(pb.clv.mean(), 2)}, beat the close {plain_pct((pb.clv.dropna() > 0).mean(), 0)}. The combined probability is about as accurate
  as the market price, not clearly better.
- **The first version of this report was too optimistic.** It treated players
  missing from the box score as known to be out, which includes late scratches
  nobody knew about at the morning price. That hindsight made props look like
  {pct(old_roi)} per play and PrizePicks and Underdog picks at 55%+ hit 57 to 59%.
  The table below shows both side by side.
- **PrizePicks and Underdog picks at 55% or more hit {plain_pct(hi_rate.min())} to {plain_pct(hi_rate.max())},**
  close to the 54.2% break-even of flex entries: no clear edge either.
- **Game lines (moneyline, spread, total) show no edge,** as before. The market
  price is more accurate than the model, combined or not.
- **The {config.LIVE_SEASON} check** (below) tests the model the dashboard uses on games
  it has never seen, for accuracy and calibration. Results against live prices on
  {config.LIVE_SEASON} come from the Tracker, with closing line value as the early signal.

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
- Injuries: the official NBA injury report published just before each decision
  price (at least 10 minutes earlier; reports came out hourly until late December
  2025 and every 15 minutes since). Players
  listed Out or Doubtful are left out and their minutes go to teammates; everyone
  else on the roster plays. Rosters come from box scores dated before the day only.
  A late scratch after that report is not known, exactly as it would not be live,
  and his props are void. Games priced a day or more before tip-off (mostly
  playoffs and games added late) have nobody ruled out, since no report covered
  them yet. The first version of this report used who appeared in
  the box score instead, which knew late scratches in hindsight; both are compared
  below.
- Two versions are shown. Version 1 was the rule set fixed before the test.
  After it showed the model alone overstated its edge, version 2 combined the
  model with the market price, with the weights learned month by month from
  earlier months only. Both are reported so nothing is hidden.

## Injuries at decision time against hindsight

Prop plays at EV {B.EV_THRESHOLD:.0%} or more, version 2. The first row of each pair is the
first version of this report (who plays from the box score, which knows late scratches),
the second is this one (the official report at decision time).

{md(before_after(before, v2))}

## Accuracy: model, market and combined

Log loss at the market's main line (lower is better). The market price is the
no-vig probability, from Pinnacle where available.

{md(ll_t)}

The model alone is less accurate than the market everywhere. Combined with the
market, it matches the market on points and PRA (differences in the fourth
decimal) and is worse on game lines.

Brier score, model alone against the market (lower is better):

{md(brier_t)}

Moneyline calibration (model alone): when the model gave the home team a given
chance, how often the home team won.

{md(cal_t)}

## Calibration by market

When the combined probability (the number on the dashboard) gave a side a given chance,
how often that side won, next to the same check for the no-vig market price. Each line
counts twice, once for each side. Game lines and props, version 2, walk-forward.

{calibration_tables(cal2)}

## Results: version 2 (model + market), your platforms

Novig and Kalshi (Courtside is not in the historical odds data; Kalshi has no
player props in it).

{md(play_table(v2['client_platforms']))}

Moneyline note: these plays are mostly underdogs (average price about {ml_price:.1f}). Their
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

The model alone made {pct(v1_roi)} per play on many more plays, its closing line
value was negative, and it claimed edges of {plain_pct(v1_ev, 0)} on average, far above what it
delivered. That gap is why version 2 combines it with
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

{holdout}

## What this means for using the model

1. Treat the projections and fair odds as a strong reference, not as a proven
   edge over the market. On {s}, the model plus market matched the market
   price; it did not beat it once late injury news was taken out.
2. The flagged plays on the dashboard are where the combined number differs most
   from the price. Track them with small or paper stakes, and judge them by
   closing line value on the Tracker: consistently beating the close is the
   sign of a real edge.
3. Game-line numbers are information only.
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
