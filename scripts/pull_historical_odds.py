"""Download a season's historical odds from The Odds API (paid plans only).

    python scripts/pull_historical_odds.py --season 2025-26 --dry-run
    python scripts/pull_historical_odds.py --season 2025-26
    python scripts/pull_historical_odds.py --season 2025-26 --props player_points player_rebounds

Game lines: one decision snapshot per game day (16:00 UTC) and one closing
snapshot just before each tip-off time. Props (optional): the same two
snapshots per game through the event endpoint.

--dry-run prints the plan and the credit cost without calling the API.
Responses are cached, so an interrupted run resumes for free. The run stops
before the credits left would drop under --reserve.

Output: data/intermediate/odds_snapshots_<season>.parquet with the columns of
the odds_snapshots table plus game_id.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nba_model import config, odds_api  # noqa: E402

log = logging.getLogger("pull_historical_odds")
IN_DIR = config.DATA_DIR / "intermediate"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default=config.BACKTEST_SEASON)
    ap.add_argument("--props", nargs="*", default=[], help="prop market keys, e.g. player_points")
    ap.add_argument("--props-regular-season-only", action="store_true", default=True)
    ap.add_argument("--bookmakers", nargs="*", default=odds_api.DEFAULT_BOOKMAKERS,
                    help="bookmaker keys (default: reference books plus the client's platforms, "
                         "10 books, billed as one region)")
    ap.add_argument("--reserve", type=int, default=1_000, help="stop before credits left drop below this")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    games = pd.read_parquet(IN_DIR / "games.parquet")
    teams = pd.read_parquet(IN_DIR / "teams.parquet")
    season_games = games[games.season == args.season]
    plan = odds_api.plan_game_line_snapshots(season_games)
    n_props_games = int(((season_games.status == "final") &
                         ((season_games.season_type == "Regular Season") | (not args.props_regular_season_only))).sum())

    units = odds_api.region_units(bookmakers=args.bookmakers)
    line_cost = odds_api.estimate_credits(len(plan), len(odds_api.GAME_MARKETS), units)
    prop_cost = odds_api.estimate_credits(2 * n_props_games, len(args.props), units)
    print(f"Bookmakers ({len(args.bookmakers)}, billed as {units} region): {', '.join(args.bookmakers)}")
    print(f"Season {args.season}: {plan.game_date.nunique()} game days, {len(plan)} snapshots "
          f"({(plan.kind == 'decision').sum()} decision, {(plan.kind == 'close').sum()} closing)")
    print(f"Game lines: about {line_cost:,} credits")
    if args.props:
        print(f"Props {args.props}: {n_props_games} games x 2 snapshots, about {prop_cost:,} credits")
    print(f"Total: about {line_cost + prop_cost:,} credits")
    if args.dry_run:
        return 0

    client = odds_api.OddsApiClient(reserve=args.reserve)
    frames = []
    try:
        for i, s in enumerate(plan.itertuples(), 1):
            data = client.historical_odds(s.snapshot_at, bookmakers=args.bookmakers)
            df = odds_api.parse_odds_response(data)
            if len(df):
                frames.append(df.assign(snapshot_kind=s.kind))
            if i % 25 == 0 or i == len(plan):
                log.info("game lines %d/%d snapshots, %s credits left, %d used this run",
                         i, len(plan), client.remaining, client.used_this_run)

        if args.props:
            lines = odds_api.match_events(pd.concat(frames, ignore_index=True), season_games, teams)
            events = (lines.dropna(subset=["game_id"])
                      .drop_duplicates("game_id")[["event_id", "game_id"]]
                      .merge(season_games[["game_id", "game_date", "tipoff_utc", "season_type"]], on="game_id"))
            if args.props_regular_season_only:
                events = events[events.season_type == "Regular Season"]
            for i, e in enumerate(events.itertuples(), 1):
                tip = pd.Timestamp(e.tipoff_utc)
                decision = min(pd.Timestamp(e.game_date).tz_localize("UTC")
                               + pd.Timedelta(hours=odds_api.DECISION_HOUR_UTC),
                               tip - pd.Timedelta(hours=3))
                for kind, when in (("decision", decision), ("close", tip - odds_api.CLOSE_OFFSET)):
                    data = client.historical_event_odds(e.event_id, when, args.props,
                                                        bookmakers=args.bookmakers)
                    df = odds_api.parse_odds_response(data)
                    if len(df):
                        frames.append(df.assign(snapshot_kind=kind))
                if i % 50 == 0 or i == len(events):
                    log.info("props %d/%d games, %s credits left", i, len(events), client.remaining)
    except odds_api.CreditLimit as e:
        log.error("%s Saving what was downloaded so far.", e)
    except odds_api.OddsApiError as e:
        log.error("Stopped: %s", e)
        return 2

    if not frames:
        print("No odds downloaded.")
        return 1
    odds = odds_api.match_events(pd.concat(frames, ignore_index=True), season_games, teams)
    odds = odds.drop_duplicates(["event_id", "snapshot_at", "bookmaker", "market", "outcome",
                                 "player_name_raw", "point"])
    out = IN_DIR / f"odds_snapshots_{args.season}.parquet"
    odds.to_parquet(out, index=False)
    unmatched = odds[odds.game_id.isna()].event_id.nunique()
    print(f"Wrote {len(odds):,} rows to {out.name}: {odds.game_id.nunique()} games, "
          f"{odds.bookmaker.nunique()} bookmakers, {unmatched} events not matched to a game "
          f"(other dates in the snapshot are expected). Credits used this run: {client.used_this_run}, "
          f"left: {client.remaining}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
