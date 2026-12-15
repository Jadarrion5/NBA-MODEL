"""Calibration check of the simulation on a training season (default 2024-25).

Everything is fitted on earlier training seasons and checked on the chosen one.
Games from the backtest season onwards are never loaded.

Games: home-win probability by bucket against how often the home team won, log
loss and Brier score against a "home team wins 55%" baseline, and the spread
check (PIT): where each actual margin and total falls in its own simulated
distribution. Well calibrated means each tenth holds about 10% of games.

Props: no odds exist for this season, so each player gets a line at his recent
average (last-10 per-36 rate x last-10 minutes, rounded to .5). The simulated
P(over) is compared, by bucket, with how often the over hit.

    python scripts/check_calibration.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import config, features, minutes, ratings, sim, stats  # noqa: E402

IN_DIR = config.DATA_DIR / "intermediate"
PROP_CHECK = {"player_points": ["pts"], "player_rebounds": ["reb"], "player_assists": ["ast"],
              "player_threes": ["fg3m"], "player_blocks_steals": ["blk", "stl"],
              "player_points_rebounds_assists": ["pts", "reb", "ast"]}


def calib_table(p: np.ndarray, y: np.ndarray, bins=(0, .2, .35, .45, .55, .65, .8, 1)) -> pd.DataFrame:
    b = pd.cut(p, bins, include_lowest=True)
    return pd.DataFrame({"n": pd.Series(y).groupby(b, observed=True).size(),
                         "model_p": pd.Series(p).groupby(b, observed=True).mean(),
                         "actual": pd.Series(y).groupby(b, observed=True).mean()}).round(3)


def log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default=config.TRAIN_SEASONS[-1])
    ap.add_argument("--sims", type=int, default=sim.N_SIMS)
    args = ap.parse_args()
    if args.season not in config.TRAIN_SEASONS:
        print(f"refusing: {args.season} is not a training season")
        return 1
    fit_seasons = [s for s in config.TRAIN_SEASONS if s < args.season]

    games = pd.read_parquet(IN_DIR / "games.parquet")
    games = games[games.season.isin(config.TRAIN_SEASONS)]          # backtest season never loaded
    ids = set(games.game_id)
    team = pd.read_parquet(IN_DIR / "team_game_stats.parquet").query("game_id in @ids")
    players = pd.read_parquet(IN_DIR / "player_game_stats.parquet").query("game_id in @ids")
    tf = pd.read_parquet(IN_DIR / "team_features.parquet").query("game_id in @ids")
    pf = pd.read_parquet(IN_DIR / "player_features.parquet").query("game_id in @ids")
    season_of = games.set_index("game_id").season

    # ---- games
    _, preds = ratings.walk_forward(games, team)
    miss = features.missing_rotation(games, players)
    g = sim.game_inputs(preds, games, tf, miss)
    g["season"] = g.game_id.map(season_of)
    # the first season has no ratings history for its first weeks; fit from the second on
    fit_g = g[g.season.isin(fit_seasons[1:] if len(fit_seasons) > 1 else fit_seasons)]
    chk = g[(g.season == args.season) & g.home_score.notna()].reset_index(drop=True)
    gm = sim.GameModel().fit(fit_g)
    print(f"GAMES: fit on {sorted(fit_g.season.unique())} ({len(fit_g)} games), check {args.season} ({len(chk)})")
    print("Second stage, margin points per unit:",
          dict(zip(["const"] + sim.ADJ_INPUTS, np.round(gm.coef_margin, 3))))
    print("Score spread sd home/away:", np.round(np.sqrt(np.diag(gm.cov)), 2),
          "correlation:", round(gm.cov[0, 1] / np.sqrt(gm.cov[0, 0] * gm.cov[1, 1]), 3))

    h, a = gm.simulate(chk, n=args.sims)
    p_home = sim.home_win_prob(h, a)
    y = (chk.home_score > chk.away_score).values.astype(float)
    base = np.full(len(y), (fit_g.home_score > fit_g.away_score).mean())
    print(f"Home win: log loss {log_loss(p_home, y):.4f} (baseline {log_loss(base, y):.4f}), "
          f"Brier {np.mean((p_home - y) ** 2):.4f} (baseline {np.mean((base - y) ** 2):.4f}), "
          f"accuracy {((p_home > .5) == (y == 1)).mean():.3f}")
    print(calib_table(p_home, y).to_string())
    margin, total = h - a, h + a
    am = (chk.home_score - chk.away_score).values[:, None]
    at = (chk.home_score + chk.away_score).values[:, None]
    pit_m = (margin < am).mean(1) + 0.5 * (margin == am).mean(1)
    pit_t = (total < at).mean(1) + 0.5 * (total == at).mean(1)
    tenths = lambda x: np.histogram(x, bins=np.linspace(0, 1, 11))[0] / len(x)   # noqa: E731
    print("PIT margin by tenth (ideal 0.10 each):", np.round(tenths(pit_m), 3))
    print("PIT total  by tenth (ideal 0.10 each):", np.round(tenths(pit_t), 3))
    # The model's own spread and total lines: the actual result should beat them about half the time.
    adj_h, adj_a = gm.means(chk)
    print(f"Home covers model margin: {(am[:, 0] > (adj_h - adj_a)).mean():.3f}; "
          f"over model total: {(at[:, 0] > (adj_h + adj_a)).mean():.3f}")

    # ---- props
    d = stats.add_stat_targets(minutes.build_dataset(games, team, players, tf, pf), players)
    seas = d.game_id.map(season_of)
    train, full = d[seas.isin(fit_seasons)], d[seas == args.season].copy()
    mm = minutes.MinutesModel().fit(train)
    sm = stats.StatModel().fit(train)
    # Minutes are scaled per team, so predict on every player of the team first, then filter.
    full["cond"] = mm.predict_if_played(full)
    c = full[(full.minutes > 0) & (full.l10_min_avg >= 15)].reset_index(drop=True)   # rotation players
    cond = c.cond
    rates = pd.DataFrame({s: sm.rate(c, s) for s in stats.STATS})
    draws = sim.simulate_props(rates, cond.values, mm.sd(cond).values, sm.k, n=args.sims)
    print(f"\nPROPS: fit on {fit_seasons}, check {args.season}: {len(c):,} rotation player-games")
    rows = np.arange(len(c))
    for market, parts in PROP_CHECK.items():
        base_exp = sum(c[f"l10_{s}_per36"].fillna(c[f"season_{s}_per36"]).fillna(0) for s in parts) / 36 * c.l10_min_avg
        line = np.floor(base_exp.values) + 0.5
        actual = sum(c[s] for s in parts).values
        p = sim.prop_probs(draws, rows, market, line)
        p_over = p[:, 0]
        yo = (actual > line).astype(float)
        print(f"\n{market}: over hit {yo.mean():.3f}, model mean P(over) {p_over.mean():.3f}, "
              f"log loss {log_loss(p_over, yo):.4f} (coin flip at the hit rate {log_loss(np.full(len(yo), yo.mean()), yo):.4f})")
        print(calib_table(p_over, yo).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
