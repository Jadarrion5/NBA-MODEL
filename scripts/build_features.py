"""Build pre-game team and player features from the history tables.

    python scripts/build_features.py

Reads data/intermediate/*.parquet (from build_history.py) and writes
data/intermediate/team_features.parquet and player_features.parquet.
Fails if any feature row uses data dated on or after its own game.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nba_model import config, features  # noqa: E402

IN_DIR = config.DATA_DIR / "intermediate"


def main() -> int:
    t0 = time.monotonic()
    games = pd.read_parquet(IN_DIR / "games.parquet")
    team_stats = pd.read_parquet(IN_DIR / "team_game_stats.parquet")
    player_stats = pd.read_parquet(IN_DIR / "player_game_stats.parquet")

    arenas = features.arena_table(pd.read_parquet(IN_DIR / "teams.parquet"))
    tf = features.team_features(games, team_stats, arenas)
    pf = features.player_features(games, player_stats)

    for name, f in (("team", tf), ("player", pf)):
        used = f.dropna(subset=["src_date"])
        leaks = (pd.to_datetime(used.src_date) >= pd.to_datetime(used.game_date)).sum()
        if leaks:
            print(f"LEAKAGE: {leaks} {name} feature rows use same-day or later data. Not written.")
            return 1

    tf.to_parquet(IN_DIR / "team_features.parquet", index=False)
    pf.to_parquet(IN_DIR / "player_features.parquet", index=False)

    print(f"team_features:   {len(tf):>7} rows, {tf.shape[1]} columns, "
          f"{tf.src_date.isna().sum()} rows with no earlier games")
    print(f"player_features: {len(pf):>7} rows, {pf.shape[1]} columns, "
          f"{pf.src_date.isna().sum()} rows with no earlier games")
    print("Leakage check passed: every row uses only games before its own date.")
    print(f"Done in {time.monotonic() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
