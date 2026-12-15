"""Tune the team-rating settings (half-life and ridge penalties) on training seasons only.

Walk-forward: every game in the tuning season is predicted from ratings fitted
only on earlier games. Games from the backtest season onwards are dropped before
anything runs, so they can never influence the chosen settings.

    python scripts/tune_ratings.py                    # tune on 2024-25
    python scripts/tune_ratings.py --season 2023-24   # check another season
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import config, ratings  # noqa: E402

IN_DIR = config.DATA_DIR / "intermediate"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default=config.TRAIN_SEASONS[-1])
    ap.add_argument("--half-life", type=float, nargs="*", default=[30, 45, 60, 90, 120])
    ap.add_argument("--alpha-ppp", type=float, nargs="*", default=[10, 30, 60, 120])
    ap.add_argument("--alpha-pace", type=float, nargs="*", default=[10, 30, 60, 120])
    args = ap.parse_args()
    if args.season not in config.TRAIN_SEASONS:
        print(f"refusing to tune on {args.season}: only training seasons {config.TRAIN_SEASONS}")
        return 1

    games = pd.read_parquet(IN_DIR / "games.parquet")
    team = pd.read_parquet(IN_DIR / "team_game_stats.parquet")
    games = games[games.season.isin(config.TRAIN_SEASONS)]          # backtest season never loaded
    team = team[team.game_id.isin(games.game_id)]
    target = games[(games.season == args.season) & (games.status == "final")]
    dates = sorted(pd.to_datetime(target.game_date).unique())
    print(f"Tuning on {args.season}: {len(target)} games, {len(dates)} dates; "
          f"latest game loaded {games.game_date.max()}")

    rows = []
    for hl, ap_, apace in itertools.product(args.half_life, args.alpha_ppp, args.alpha_pace):
        t0 = time.time()
        _, preds = ratings.walk_forward(games, team, dates=dates, half_life=hl,
                                        alpha_ppp=ap_, alpha_pace=apace)
        res = ratings.evaluate(preds[preds.game_id.isin(target.game_id)], games)
        rows.append({"half_life": hl, "alpha_ppp": ap_, "alpha_pace": apace, **res})
        print(f"hl={hl:>5} a_ppp={ap_:>5} a_pace={apace:>5}  margin MAE {res['margin_mae']:.3f}  "
              f"total MAE {res['total_mae']:.3f}  winners {res['winner_acc']:.3f}  ({time.time() - t0:.0f}s)",
              flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(config.DATA_DIR / "intermediate" / f"ratings_tuning_{args.season}.csv", index=False)
    best_m = out.loc[out.margin_mae.idxmin()]
    best_t = out.loc[out.total_mae.idxmin()]
    print("\nBest for margin:", best_m[["half_life", "alpha_ppp", "alpha_pace", "margin_mae", "total_mae"]].to_dict())
    print("Best for total: ", best_t[["half_life", "alpha_ppp", "alpha_pace", "margin_mae", "total_mae"]].to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
