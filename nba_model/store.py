"""Game history in Supabase (DECISIONS 47): upload from local parquet, load back for the cloud jobs.

The cloud jobs have no disk that persists between runs, so the history tables live
in the database and every job loads them at the start. Column types are restored
here so the rest of the pipeline sees the same frames as from the local parquet.
"""

from __future__ import annotations

import pandas as pd

from nba_model import config
from nba_model.db import Supabase

IN_DIR = config.DATA_DIR / "intermediate"

# In foreign-key order: each table only points at tables listed before it.
TABLES = {
    "teams": "team_id",
    "players": "player_id",
    "games": "game_id",
    "team_game_stats": "game_id,team_id",
    "player_game_stats": "game_id,player_id",
}

INT_COLS = {
    "teams": ["team_id"],
    "players": ["player_id", "height_in"],
    "games": ["home_team_id", "away_team_id"],
    "team_game_stats": ["team_id", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
                        "ast", "stl", "blk", "tov", "pf"],
    "player_game_stats": ["player_id", "team_id", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
                          "dreb", "reb", "ast", "stl", "blk", "tov", "pf"],
}
FLOAT_COLS = {                     # as in the local parquet (scores are empty before a game ends)
    "teams": ["arena_lat", "arena_lon"],
    "games": ["home_score", "away_score"],
    "team_game_stats": ["minutes", "possessions", "pace", "off_rating", "def_rating"],
    "player_game_stats": ["minutes", "usage_pct", "plus_minus"],
}
BOOL_COLS = {"team_game_stats": ["is_home"], "player_game_stats": ["started", "played"]}
DATE_COLS = {"games": ["game_date"], "players": ["birth_date"]}


def local_table(name: str) -> pd.DataFrame:
    return pd.read_parquet(IN_DIR / f"{name}.parquet")


def typed(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Restore the parquet column types on rows read back from the REST API (JSON)."""
    df = df.copy()
    for c in INT_COLS.get(name, []):
        if c in df:
            df[c] = pd.to_numeric(df[c]).astype("Int64" if df[c].isna().any() else "int64")
    for c in FLOAT_COLS.get(name, []):
        if c in df:
            df[c] = pd.to_numeric(df[c]).astype(float)
    for c in BOOL_COLS.get(name, []):
        if c in df:
            df[c] = df[c].astype(bool)
    for c in DATE_COLS.get(name, []):
        if c in df:
            df[c] = pd.to_datetime(df[c]).dt.date
    if name == "games" and "tipoff_utc" in df:
        df["tipoff_utc"] = pd.to_datetime(df.tipoff_utc, utc=True)
    return df


def upload(db: Supabase, tables: dict[str, pd.DataFrame], since: str | None = None) -> dict[str, int]:
    """Upsert the given tables in foreign-key order. `since` (YYYY-MM-DD) limits games and box
    scores to games on or after that date, for the daily top-up."""
    sent = {}
    keep = None
    if since is not None and "games" in tables:
        g = tables["games"]
        keep = set(g.game_id[pd.to_datetime(g.game_date) >= pd.Timestamp(since)])
    for name, key in TABLES.items():
        if name not in tables:
            continue
        df = tables[name]
        if keep is not None and "game_id" in df:
            df = df[df.game_id.isin(keep)]
        sent[name] = db.upsert(name, df, on_conflict=key)
    return sent


# NBA game ids: 002 regular season, 004 playoffs, 005 play-in, then the season's start year (2025-26: 25).
GAME_ID_PREFIXES = ("002", "004", "005")


def season_prefixes(season: str) -> list[str]:
    return [p + season[2:4] for p in GAME_ID_PREFIXES]


def load(db: Supabase, seasons: list[str]) -> dict[str, pd.DataFrame]:
    """Load the history for these seasons back from Supabase, typed like the local parquet."""
    # pages are only stable with a sort order: sort by each table's key
    out = {"teams": typed("teams", pd.DataFrame(db.select("teams", order=TABLES["teams"]))),
           "players": typed("players", pd.DataFrame(db.select("players", order=TABLES["players"])))}
    in_list = "(" + ",".join(f'"{s}"' for s in seasons) + ")"
    out["games"] = typed("games", pd.DataFrame(db.select("games", season=f"in.{in_list}", order=TABLES["games"])))
    for name in ["team_game_stats", "player_game_stats"]:
        rows = [r for s in seasons for pre in season_prefixes(s)
                for r in db.select(name, "*", game_id=f"like.{pre}*", order=TABLES[name])]
        out[name] = typed(name, pd.DataFrame(rows))
    return out
