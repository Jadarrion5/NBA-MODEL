"""Rebuild the historical stats tables from stats.nba.com.

    python scripts/build_history.py                 # all seasons in config
    python scripts/build_history.py --seasons 2025-26 --max-games 20   # quick sample

Steps per season: schedule (tip-off times, scores), team game logs (team box
scores), then one box score per finished game (player box scores, starters,
DNPs). Raw responses are cached in data/raw, so an interrupted run resumes and a
rerun makes no new requests except for the live season's schedule and logs.

Output: Parquet files in data/intermediate/ with the same columns as the
database tables. The run checks the data and exits with code 1 if any check
fails. It never fills missing data.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nba_model import config, fetch, history  # noqa: E402

log = logging.getLogger("build_history")
OUT_DIR = config.DATA_DIR / "intermediate"


def collect(seasons: list[str], max_games: int | None) -> dict[str, pd.DataFrame]:
    f = fetch.NbaFetcher()
    all_games, all_teams, all_team_stats, all_player_stats, all_players = [], [], [], [], []

    for season in seasons:
        live = season == config.LIVE_SEASON
        games, teams = history.parse_schedule(fetch.schedule(f, season, refresh=live), season)
        logs = [history.parse_team_log(fetch.team_game_log(f, season, st, refresh=live))
                for st in history.LOG_SEASON_TYPES]
        team_stats = pd.concat(logs, ignore_index=True)

        final = games[games.status == "final"].sort_values(["game_date", "game_id"])
        if max_games:
            final = final.head(max_games)
            games = games[games.game_id.isin(final.game_id)]
        team_stats = team_stats[team_stats.game_id.isin(final.game_id)]

        log.info("%s: %d games in schedule, %d final, fetching %d box scores",
                 season, len(games), (games.status == "final").sum(), len(final))
        start = time.monotonic()
        for i, gid in enumerate(final.game_id, 1):
            rows, names = history.parse_box(fetch.box_score(f, gid))
            all_player_stats.append(rows)
            all_players.append(names)
            if i % 100 == 0 or i == len(final):
                log.info("  %s box scores %d/%d (%d requests, %d cached, %.0fs)",
                         season, i, len(final), f.requests_made, f.cache_hits,
                         time.monotonic() - start)

        all_games.append(games)
        all_teams.append(teams)
        all_team_stats.append(team_stats)

    team_stats = history.add_team_ratings(pd.concat(all_team_stats, ignore_index=True))
    player_stats = pd.concat(all_player_stats, ignore_index=True)
    player_stats = history.add_usage(player_stats, team_stats)
    players = (pd.concat(all_players, ignore_index=True)
               .drop_duplicates("player_id", keep="last")
               .sort_values("player_id").reset_index(drop=True))
    for col in ["position", "height_in", "birth_date"]:
        players[col] = None
    teams = (pd.concat(all_teams, ignore_index=True)
             .drop_duplicates("team_id", keep="last")
             .sort_values("team_id").reset_index(drop=True))
    games = pd.concat(all_games, ignore_index=True).sort_values(["game_date", "game_id"])

    return {"teams": teams, "players": players, "games": games.reset_index(drop=True),
            "team_game_stats": team_stats, "player_game_stats": player_stats}


def check(t: dict[str, pd.DataFrame]) -> list[str]:
    """Consistency checks. Returns a list of problems (empty = all good)."""
    problems = []
    games, team, player = t["games"], t["team_game_stats"], t["player_game_stats"]
    final_ids = set(games.loc[games.status == "final", "game_id"])

    if games.game_id.duplicated().any():
        problems.append("duplicate game ids in games")
    missing_team = final_ids - set(team.game_id)
    if missing_team:
        problems.append(f"{len(missing_team)} final games have no team box score, e.g. {sorted(missing_team)[:5]}")
    extra_team = set(team.game_id) - final_ids
    if extra_team:
        problems.append(f"{len(extra_team)} team box scores for games not final in the schedule, e.g. {sorted(extra_team)[:5]}")
    missing_box = final_ids - set(player.game_id)
    if missing_box:
        problems.append(f"{len(missing_box)} final games have no player box score, e.g. {sorted(missing_box)[:5]}")

    # Home flag in the team log must agree with the schedule.
    home = team[team.is_home].merge(games[["game_id", "home_team_id"]], on="game_id")
    wrong_home = home[home.team_id != home.home_team_id]
    if len(wrong_home):
        problems.append(f"{len(wrong_home)} games where team log and schedule disagree on home team")

    # Final score in the schedule must match the team log.
    sc = team.merge(games[["game_id", "home_team_id", "home_score", "away_score"]], on="game_id")
    expected = sc.home_score.where(sc.team_id == sc.home_team_id, sc.away_score)
    bad_score = sc[expected != sc.pts]
    if len(bad_score):
        problems.append(f"{len(bad_score)} team-games where schedule score != team log points, e.g. {bad_score.game_id.head(3).tolist()}")

    # Player points add up to team points.
    sums = player.groupby(["game_id", "team_id"])[["pts", "fga", "reb", "ast"]].sum().reset_index()
    cmp_ = sums.merge(team, on=["game_id", "team_id"], suffixes=("_players", ""))
    for col in ["pts", "fga", "reb", "ast"]:
        bad = cmp_[cmp_[f"{col}_players"] != cmp_[col]]
        if len(bad):
            problems.append(f"{len(bad)} team-games where player {col} do not add up to team {col}, e.g. {bad.game_id.head(3).tolist()}")

    starters = player[player.started].groupby(["game_id", "team_id"]).size()
    not_five = starters[starters != 5]
    if len(not_five):
        problems.append(f"{len(not_five)} team-games without exactly 5 starters, e.g. {not_five.head(3).to_dict()}")

    minutes = player.groupby(["game_id", "team_id"]).minutes.sum().reset_index().merge(
        team[["game_id", "team_id", "minutes"]], on=["game_id", "team_id"], suffixes=("_players", ""))
    off = minutes[(minutes.minutes_players - minutes.minutes).abs() > 1.0]
    if len(off):
        problems.append(f"{len(off)} team-games where player minutes differ from team minutes by more than 1, e.g. {off.game_id.head(3).tolist()}")
    return problems


def summary(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    g = t["games"]
    final = g[g.status == "final"]
    out = final.groupby(["season", "season_type"]).agg(
        games=("game_id", "size"), first=("game_date", "min"), last=("game_date", "max"))
    tg = t["team_game_stats"].merge(g[["game_id", "season", "season_type"]], on="game_id")
    pg = t["player_game_stats"].merge(g[["game_id", "season", "season_type"]], on="game_id")
    out["team_rows"] = tg.groupby(["season", "season_type"]).size()
    out["player_rows"] = pg.groupby(["season", "season_type"]).size()
    out["players_played"] = pg[pg.played].groupby(["season", "season_type"]).size()
    out["scheduled_not_played"] = g[g.status != "final"].groupby(["season", "season_type"]).size()
    return out.fillna(0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+",
                    default=config.TRAIN_SEASONS + [config.BACKTEST_SEASON, config.LIVE_SEASON])
    ap.add_argument("--max-games", type=int, help="only the first N finished games per season (for testing)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    try:
        tables = collect(args.seasons, args.max_games)
    except fetch.FetchError as e:
        log.error("Stopped: %s. Rerun to resume from the cache.", e)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(args.out / f"{name}.parquet", index=False)
        log.info("wrote %s: %d rows", name, len(df))

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary(tables).to_string())

    problems = check(tables)
    if problems:
        print("\nCHECKS FAILED:")
        for p in problems:
            print(" -", p)
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
