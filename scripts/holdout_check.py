"""Untouched-season check (DECISIONS 73): the model frozen on the live training seasons,
checked on the current season's finished games, which no training, tuning or weight fit
has used.

No odds are stored for this season, so this checks accuracy and calibration, not ROI or
CLV against the market:
  games  home-win probability (log loss, Brier, calibration) and the spread of margins and
         totals (PIT), against a "home team wins at the training rate" baseline;
  props  each rotation player who played gets a line at his recent average (last-10 per-36
         rate x last-10 minutes, rounded to .5), priced by the live pricing code with the
         per-market calibration; P(over) is checked against how often the over hit.
Who plays comes from the official injury report at 10:55 AM ET (scripts/pull_injury_reports.py
--season <season>), as the live job sees it, not from the box score.

    python scripts/holdout_check.py                       # 2026-27, 10,000 sims
    python scripts/holdout_check.py --sims 2000
Writes data/backtest/holdout_<season>.json and holdout_<season>_calibration.csv.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import config, features, live, minutes, pricing, ratings, sim, stats  # noqa: E402

IN_DIR = config.DATA_DIR / "intermediate"
OUT_DIR = config.BACKTEST_DIR
BUCKETS = [0, .3, .4, .45, .5, .55, .6, .7, 1]
log = logging.getLogger("holdout")


def log_loss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def calib(p, y, label: str) -> pd.DataFrame:
    b = pd.cut(pd.Series(p), BUCKETS, include_lowest=True)
    t = pd.DataFrame({"p": p, "y": y, "bucket": b}).groupby("bucket", observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()
    return t.assign(market=label)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default=config.LIVE_SEASON)
    ap.add_argument("--sims", type=int, default=sim.N_SIMS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    t0 = time.time()
    fit_seasons = list(config.LIVE_TRAIN_SEASONS)
    if args.season in fit_seasons:
        print(f"refusing: {args.season} is a training season")
        return 1

    games = pd.read_parquet(IN_DIR / "games.parquet")
    games = games[games.season.isin(fit_seasons + [args.season])]
    ids = set(games.game_id)
    team = pd.read_parquet(IN_DIR / "team_game_stats.parquet").query("game_id in @ids")
    players = pd.read_parquet(IN_DIR / "player_game_stats.parquet").query("game_id in @ids")
    tf = pd.read_parquet(IN_DIR / "team_features.parquet").query("game_id in @ids")
    pf = pd.read_parquet(IN_DIR / "player_features.parquet").query("game_id in @ids")
    season_of = games.set_index("game_id").season
    chk_games = games[(games.season == args.season) & (games.status == "final")
                      & games.game_id.isin(team.game_id)]
    inj = pd.read_parquet(IN_DIR / f"injury_reports_{args.season}.parquet")
    log.info("check %s: %d games (%s to %s), report rows for %d of them", args.season, len(chk_games),
             chk_games.game_date.min(), chk_games.game_date.max(), inj.game_id.nunique())

    # ---- availability at 10:55 AM ET from the official report
    avail = live.report_availability(games, players, chk_games, None, inj)
    miss = features.missing_rotation(games, players)
    miss_chk = features.missing_rotation(games, players, available=avail[["game_id", "player_id"]])
    miss_chk = miss_chk[miss_chk.game_id.isin(chk_games.game_id)]
    miss = pd.concat([miss[~miss.game_id.isin(chk_games.game_id)], miss_chk], ignore_index=True)

    # ---- games
    _, preds = ratings.walk_forward(games, team)               # each day from earlier games only
    gi = sim.game_inputs(preds, games, tf, miss)
    gi["season"] = gi.game_id.map(season_of)
    fit_g = gi[gi.season.isin(fit_seasons[1:])]
    gm = sim.GameModel().fit(fit_g)
    chk = gi[gi.game_id.isin(chk_games.game_id) & gi.home_score.notna()].reset_index(drop=True)
    h, a = gm.simulate(chk, n=args.sims, seed=1)
    p_home = sim.home_win_prob(h, a)
    y = (chk.home_score > chk.away_score).values.astype(float)
    base = float((fit_g.home_score > fit_g.away_score).mean())
    am = (chk.home_score - chk.away_score).values[:, None]
    at = (chk.home_score + chk.away_score).values[:, None]
    pit = lambda sim_, act: (sim_ < act).mean(1) + 0.5 * (sim_ == act).mean(1)   # noqa: E731
    tenths = lambda x: (np.histogram(x, bins=np.linspace(0, 1, 11))[0] / len(x)).round(3).tolist()  # noqa: E731
    mu_h, mu_a = gm.means(chk)
    res = {"season": args.season, "fit_seasons": fit_seasons, "sims": args.sims,
           "games": int(len(chk)), "first": str(chk_games.game_date.min()), "last": str(chk_games.game_date.max()),
           "home_win": {"log_loss": log_loss(p_home, y), "baseline_log_loss": log_loss(np.full(len(y), base), y),
                        "brier": float(np.mean((p_home - y) ** 2)), "baseline_brier": float(np.mean((base - y) ** 2)),
                        "accuracy": float(((p_home > .5) == (y == 1)).mean())},
           "margin_mae": float(np.abs(am[:, 0] - (mu_h - mu_a)).mean()),
           "total_mae": float(np.abs(at[:, 0] - (mu_h + mu_a)).mean()),
           "pit_margin_tenths": tenths(pit(h - a, am)), "pit_total_tenths": tenths(pit(h + a, at))}
    del h, a
    tabs = [calib(p_home, y, "home_win")]

    # ---- props: models trained on the fit seasons, frozen
    d = stats.add_stat_targets(minutes.build_dataset(games, team, players, tf, pf), players)
    seas = d.game_id.map(season_of)
    train = d[seas.isin(fit_seasons)]
    mm, sm = minutes.MinutesModel().fit(train), stats.StatModel().fit(train)
    markets = list(sim.COMBOS)
    cals = pricing.prop_calibrators(d, season_of, fit_seasons[:-1], fit_seasons[-1], markets, n=min(args.sims, 4000))
    full = minutes.build_dataset(games, team, players, tf, features.player_features(games, players, rows=avail),
                                 missing=miss_chk)
    full["cond"] = mm.predict_if_played(full)                  # team scaling on the report roster
    full = stats.add_stat_targets(full, players)
    # props are void when the player does not play, so check players who played; rotation only
    c = full[(full.minutes > 0) & (full.l10_min_avg >= 15)].reset_index(drop=True)
    lines = []
    for m, parts in sim.COMBOS.items():
        exp = sum(c[f"l10_{s}_per36"].fillna(c[f"season_{s}_per36"]).fillna(0) for s in parts) / 36 * c.l10_min_avg
        lines.append(pd.DataFrame({"game_id": c.game_id, "player_id": c.player_id, "market": m,
                                   "line": np.floor(exp.values) + 0.5,
                                   "actual": sum(c[s] for s in parts).values.astype(float)}))
    lines = pd.concat(lines, ignore_index=True)
    priced = pricing.price_prop_lines(lines, c, mm, sm, cals, n=args.sims)
    res["props"] = {}
    for m in markets:
        x = priced[priced.market == m]
        yo = (x.actual > x.line).astype(float).values
        res["props"][m] = {"lines": int(len(x)), "over_hit": float(yo.mean()), "mean_p_over": float(x.p_a.mean()),
                           "log_loss": log_loss(x.p_a.values, yo),
                           "hit_rate_log_loss": log_loss(np.full(len(yo), yo.mean()), yo)}
        tabs.append(calib(x.p_a.values, yo, m))
        # both sides: the under is 1 - over here (half-point lines, no push)
    pm = pricing.player_means(c, mm, sm)
    for s in ["pts", "reb", "ast"]:
        naive = (c[f"l10_{s}_per36"].fillna(c[f"season_{s}_per36"]).fillna(0) / 36 * c.l10_min_avg).values
        res.setdefault("stat_mae", {})[s] = {"model": float(np.abs(pm[f"{s}_mean"].values - c[s].values).mean()),
                                             "last10_average": float(np.abs(naive - c[s].values).mean())}
    res["minutes_mae"] = {"model": float(np.abs(c.cond - c.minutes).mean()),
                          "last10_average": float(np.abs(c.l10_min_avg - c.minutes).mean())}
    res["runtime_s"] = round(time.time() - t0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"holdout_{args.season}.json").write_text(json.dumps(res, indent=2))
    cal = pd.concat(tabs, ignore_index=True)
    cal.to_csv(OUT_DIR / f"holdout_{args.season}_calibration.csv", index=False)
    print(json.dumps(res, indent=2))
    print(cal.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
