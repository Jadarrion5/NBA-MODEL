"""Train the minutes model on training seasons and check it on a later training season.

    python scripts/train_minutes.py                 # fit 2021-22 to 2023-24, check on 2024-25

Games from the backtest season onwards are dropped before anything runs.
Prints overall accuracy against a "last 10 games average" baseline, accuracy
by minutes bucket, and one real game where a high-minute player was missing,
to show the freed minutes landing on teammates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import config, minutes  # noqa: E402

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

    d = minutes.build_dataset(games, team, players, tf, pf)
    season = d.game_id.map(games.set_index("game_id").season)
    train, check = d[season.isin(fit_seasons)], d[season == args.check_season].copy()
    print(f"Fit on {fit_seasons}: {len(train):,} rows. Check on {args.check_season}: {len(check):,} rows.")

    model = minutes.MinutesModel().fit(train)
    check["pred"] = model.predict(check)
    res = minutes.evaluate(check, check.pred)
    print(f"Team minutes target: {model.team_minutes:.1f}")
    print(f"MAE {res['mae']:.2f} (players who played {res['mae_played']:.2f}); "
          f"last-10 average baseline {res['baseline_mae_last10']:.2f}; bias {res['bias']:+.2f}")

    base = check.l10_min_avg.fillna(check.season_min_avg).fillna(0)
    b = pd.cut(base, [-1, 10, 20, 30, 49], labels=["0-10", "10-20", "20-30", "30+"])
    by = pd.DataFrame({"rows": check.groupby(b, observed=True).size(),
                       "model_mae": (check.minutes - check.pred).abs().groupby(b, observed=True).mean(),
                       "baseline_mae": (check.minutes - base).abs().groupby(b, observed=True).mean()})
    print("\nBy recent minutes (last-10 average):")
    print(by.round(2).to_string())

    # A real absence: the team-game with the most missing minutes among regular-season games.
    rs = check[check.game_id.map(games.set_index("game_id").season_type) == "Regular Season"]
    g = rs.groupby(["game_id", "team_id"]).missing_min.first().idxmax()
    ex = rs[(rs.game_id == g[0]) & (rs.team_id == g[1])]
    print(f"\nLargest absence in {args.check_season}: game {g[0]}, team {g[1]}, "
          f"{int(ex.missing_players.iloc[0])} rotation players out, {ex.missing_min.iloc[0]:.0f} usual minutes missing")
    show = ex[["player_id", "l10_min_avg", "pred", "minutes"]].sort_values("pred", ascending=False)
    print(show.round(1).to_string(index=False))
    print(f"Sum: last-10 averages {ex.l10_min_avg.sum():.0f}, predicted {ex.pred.sum():.0f}, actual {ex.minutes.sum():.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
