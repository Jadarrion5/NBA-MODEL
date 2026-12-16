"""Copy the local game history (data/intermediate/*.parquet) into Supabase (DECISIONS 47).

    python scripts/sync_history.py                    # dry run: counts only, nothing sent
    python scripts/sync_history.py --apply            # upsert everything (first load)
    python scripts/sync_history.py --apply --since 2026-12-01

Upserts in foreign-key order (teams, players, games, team and player box scores), so a
rerun updates rows instead of duplicating them. Uses SUPABASE_URL and SUPABASE_SERVICE_KEY.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import config, db, store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="send to Supabase (default: dry run)")
    ap.add_argument("--since", help="only games on or after this date (YYYY-MM-DD)")
    ap.add_argument("--seasons", nargs="*", default=config.LIVE_TRAIN_SEASONS + [config.LIVE_SEASON])
    args = ap.parse_args()
    tables = {n: store.local_table(n) for n in store.TABLES}
    g = tables["games"]
    tables["games"] = g[g.season.isin(args.seasons)]
    keep = set(tables["games"].game_id)
    for n in ["team_game_stats", "player_game_stats"]:
        tables[n] = tables[n][tables[n].game_id.isin(keep)]
    for n, df in tables.items():
        print(f"{n:18s} {len(df):>8,} rows")
    if not args.apply:
        print("Dry run: nothing sent. Add --apply to upload.")
        return 0
    t0 = time.time()
    sent = store.upload(db.Supabase.from_env(), tables, since=args.since)
    print(f"Sent {sent} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
