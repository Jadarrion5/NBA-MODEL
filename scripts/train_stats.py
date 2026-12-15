"""Train the player stat models on training seasons and check them on a later one.

    python scripts/train_stats.py                  # fit 2021-22 to 2023-24, check on 2024-25

Games from the backtest season onwards are dropped before anything runs.
Two checks, each against "last-10 per-36 rate x last-10 minutes":
  rates alone:  predicted rate x the minutes he actually played
  full:         predicted rate x projected minutes if he plays (props are void otherwise)
Players who did not play are left out of both, as they are of props.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import config, minutes, stats  # noqa: E402

IN_DIR = config.DATA_DIR / "intermediate"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-season", default=config.TRAIN_SEASONS[-1])
    args = ap.parse_args()
    if args.check_season not in config.TRAIN_SEASONS:
        print(f"refusing to check on {args.check_season}: only training seasons {config.TRAIN_SEASONS}")
        return 1
    fit_seasons = [s for s in config.TRAIN_SEASONS if s < args.check_season]

    games = pd.read_parquet(IN_DIR / "games.parquet")
    games = games[games.season.isin(config.TRAIN_SEASONS)]          # backtest season never loaded
    ids = set(games.game_id)
    team = pd.read_parquet(IN_DIR / "team_game_stats.parquet").query("game_id in @ids")
    players = pd.read_parquet(IN_DIR / "player_game_stats.parquet").query("game_id in @ids")
    tf = pd.read_parquet(IN_DIR / "team_features.parquet").query("game_id in @ids")
    pf = pd.read_parquet(IN_DIR / "player_features.parquet").query("game_id in @ids")

    d = stats.add_stat_targets(minutes.build_dataset(games, team, players, tf, pf), players)
    season = d.game_id.map(games.set_index("game_id").season)
    train, check = d[season.isin(fit_seasons)], d[season == args.check_season].copy()

    mins = minutes.MinutesModel().fit(train)
    check["pred_min"] = mins.predict_if_played(check)
    model = stats.StatModel().fit(train)
    print(f"Fit on {fit_seasons}: {int((train.minutes >= stats.MIN_MINUTES).sum()):,} rows with minutes. "
          f"Check on {args.check_season}.")
    print("Dispersion k (higher = closer to Poisson):", {s: round(k, 1) for s, k in model.k.items()})

    played = check[check.minutes > 0]
    for label, m in [("Rates alone (actual minutes)", played.minutes),
                     ("Full projection (projected minutes)", played.pred_min)]:
        res = stats.evaluate(played, model.expected(played, m))
        res["gain_pct"] = 100 * (1 - res.mae / res.baseline_mae)
        print(f"\n{label}, {len(played):,} player-games:")
        print(res.round(3).to_string(index=False))

    # Points and PRA for regular rotation players (the backtest's prop markets).
    reg = played[played.l10_min_avg >= 20]
    exp = model.expected(reg, reg.pred_min)
    pra, pra_exp = reg.pts + reg.reb + reg.ast, exp.pts + exp.reb + exp.ast
    base = sum(reg[f"l10_{s}_per36"].fillna(0) for s in ["pts", "reb", "ast"]) / 36 * reg.l10_min_avg
    print(f"\nRotation players (20+ min), {len(reg):,} games: points MAE {(reg.pts - exp.pts).abs().mean():.2f} "
          f"(baseline {(reg.pts - reg.l10_pts_per36.fillna(0) / 36 * reg.l10_min_avg).abs().mean():.2f}); "
          f"PRA MAE {(pra - pra_exp).abs().mean():.2f} (baseline {(pra - base).abs().mean():.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
