"""Pre-game features for teams and players, built only from earlier games.

How leakage is prevented:
  1. After every finished game we store a snapshot of a team's (or player's)
     running stats, stamped with that game's date.
  2. A game's features are taken from the latest snapshot dated STRICTLY
     BEFORE the game date (pandas merge_asof with allow_exact_matches=False).
     NBA teams play at most once a day, so "strictly before the date" means
     "from earlier games only".
  3. Every feature row keeps `src_date`, the date of the snapshot it used, and
     tests check src_date < game_date and that changing a game's stats never
     changes features of games on or before that date.

Not included yet:
  - Travel distance: needs arena coordinates from a sourced list (BRIEF open question).
  - Whether the player starts this game: known only from lineups before tip-off,
    added at the modelling step.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TEAM_WINDOW = 10           # games in the "recent form" window for teams
PLAYER_WINDOWS = (5, 10, 30)   # games in the recent windows for players (30 carries across seasons)
REST_CAP = 10              # days; longer gaps (season start, All-Star break) count as 10
PER36_STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk", "fga", "fta", "tov"]


def _asof(left: pd.DataFrame, right: pd.DataFrame, by: str) -> pd.DataFrame:
    """Attach the latest `right` row with date strictly before each `left` date."""
    left = left.assign(_d=pd.to_datetime(left.game_date)).sort_values("_d")
    right = right.assign(_d=pd.to_datetime(right.src_date)).sort_values("_d")
    out = pd.merge_asof(left, right.drop(columns=["game_date"], errors="ignore"),
                        on="_d", by=by, allow_exact_matches=False, direction="backward")
    return out.drop(columns="_d")


# --- teams -------------------------------------------------------------------

def team_snapshots(games: pd.DataFrame, team_stats: pd.DataFrame) -> pd.DataFrame:
    """Running team stats after each finished game."""
    g = games[["game_id", "season", "game_date"]]
    ts = team_stats.merge(g, on="game_id", validate="many_to_one")
    opp = team_stats[["game_id", "team_id", "pts"]].rename(columns={"team_id": "opp_id", "pts": "opp_pts"})
    ts = ts.merge(opp, on="game_id")
    ts = ts[ts.team_id != ts.opp_id].sort_values(["team_id", "game_date"])

    grp = ts.groupby("team_id")
    sgrp = ts.groupby(["team_id", "season"])
    snap = ts[["team_id", "season", "game_date"]].copy()
    snap["src_date"] = ts.game_date

    for prefix, roll in (("season", lambda c: sgrp[c].cumsum()),
                         (f"l{TEAM_WINDOW}", lambda c: grp[c].transform(
                             lambda s: s.rolling(TEAM_WINDOW, min_periods=1).sum()))):
        pts, opp_pts, poss, mins = (roll(c) for c in ("pts", "opp_pts", "possessions", "minutes"))
        snap[f"{prefix}_off_rating"] = 100 * pts / poss
        snap[f"{prefix}_def_rating"] = 100 * opp_pts / poss
        snap[f"{prefix}_pace"] = 48 * poss / (mins / 5)
    snap["season_games"] = sgrp.cumcount() + 1
    return snap.rename(columns={"season": "src_season"})


def team_features(games: pd.DataFrame, team_stats: pd.DataFrame,
                  arenas: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (game, team) for every game in `games`, finished or not.

    arenas (team_id, latitude, longitude; see arena_table) adds travel: kilometres
    from the team's previous game venue and hours of time zone shift (east positive).
    """
    rows = pd.concat([
        games[["game_id", "season", "game_date", "home_team_id", "away_team_id"]]
        .rename(columns={"home_team_id": "team_id", "away_team_id": "opp_id"}).assign(is_home=True),
        games[["game_id", "season", "game_date", "away_team_id", "home_team_id"]]
        .rename(columns={"away_team_id": "team_id", "home_team_id": "opp_id"}).assign(is_home=False),
    ], ignore_index=True)

    f = _asof(rows, team_snapshots(games, team_stats), by="team_id")

    # Season-to-date numbers only count if the snapshot is from this season.
    new_season = f.src_season != f.season
    season_cols = [c for c in f.columns if c.startswith("season_")]
    f.loc[new_season, season_cols] = np.nan
    f.loc[new_season, "season_games"] = 0
    f["season_games"] = f.season_games.fillna(0).astype(int)
    f = f.drop(columns="src_season")

    # Schedule load: from the schedule itself (all games, played or not, before this date).
    f = f.merge(_schedule_load(games), on=["game_id", "team_id"], how="left")
    if arenas is not None:
        f = f.merge(_travel(games, arenas), on=["game_id", "team_id"], how="left")

    # Opponent's numbers on the same row.
    opp_cols = [c for c in f.columns if c.startswith(("season_", f"l{TEAM_WINDOW}_"))] + [
        "rest_days", "back_to_back", "games_last_7d"] + [c for c in ["travel_km", "tz_shift"] if c in f]
    opp = f[["game_id", "team_id"] + opp_cols].rename(
        columns={"team_id": "opp_id", **{c: f"opp_{c}" for c in opp_cols}})
    f = f.merge(opp, on=["game_id", "opp_id"], how="left")
    return f.sort_values(["game_date", "game_id", "is_home"]).reset_index(drop=True)


def _schedule_load(games: pd.DataFrame) -> pd.DataFrame:
    played = games[games.status.isin(["final", "scheduled", "live"])]
    long = pd.concat([
        played[["game_id", "game_date", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
        played[["game_id", "game_date", "away_team_id"]].rename(columns={"away_team_id": "team_id"}),
    ]).assign(game_date=lambda d: pd.to_datetime(d.game_date)).sort_values(["team_id", "game_date"])
    prev = long.groupby("team_id").game_date.shift(1)
    long["rest_days"] = (long.game_date - prev).dt.days.clip(upper=REST_CAP).fillna(REST_CAP)
    long["back_to_back"] = long.rest_days == 1
    # Games in the 7 days before this one (not counting it).
    long["games_last_7d"] = (
        long.set_index("game_date").groupby("team_id").game_id
        .transform(lambda s: s.rolling("7D", closed="left").count()).fillna(0).values)
    return long[["game_id", "team_id", "rest_days", "back_to_back", "games_last_7d"]]


CLIPPERS, LAKERS = 1610612746, 1610612747
CLIPPERS_MOVED = "2024-25"      # Intuit Dome from 2024-25; before that they shared the Lakers' arena


def arena_table(teams: pd.DataFrame) -> pd.DataFrame:
    """Arena coordinates by team_id from nba_model/arenas.csv (sources in the file)."""
    from nba_model.odds_api import odds_team_names
    a = pd.read_csv(Path(__file__).with_name("arenas.csv"))
    a["team_id"] = a.team.map(odds_team_names(teams))
    if a.team_id.isna().any():
        raise ValueError(f"arenas.csv teams not matched: {a[a.team_id.isna()].team.tolist()}")
    return a[["team_id", "latitude", "longitude"]].astype({"team_id": int})


def _travel(games: pd.DataFrame, arenas: pd.DataFrame) -> pd.DataFrame:
    """Travel into each game from the team's previous game of the season (from the schedule)."""
    a = arenas.set_index("team_id")
    g = games[["game_id", "season", "game_date", "home_team_id", "away_team_id"]].copy()
    host = np.where((g.home_team_id == CLIPPERS) & (g.season < CLIPPERS_MOVED), LAKERS, g.home_team_id)
    g["lat"], g["lon"] = a.latitude.reindex(host).values, a.longitude.reindex(host).values
    long = pd.concat([g.rename(columns={"home_team_id": "team_id"}).drop(columns="away_team_id"),
                      g.rename(columns={"away_team_id": "team_id"}).drop(columns="home_team_id")])
    long = long.assign(game_date=pd.to_datetime(long.game_date)).sort_values(["team_id", "game_date", "game_id"])
    grp = long.groupby(["team_id", "season"])
    plat, plon = grp.lat.shift(1), grp.lon.shift(1)
    long["travel_km"] = np.nan_to_num(_haversine_km(plat, plon, long.lat, long.lon), nan=0.0).round(1)
    long["tz_shift"] = ((long.lon - plon) / 15).fillna(0.0).round(2)
    return long[["game_id", "team_id", "travel_km", "tz_shift"]]


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, float)) for x in (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


# --- players -----------------------------------------------------------------

def player_snapshots(games: pd.DataFrame, player_stats: pd.DataFrame) -> pd.DataFrame:
    """Running player stats after each game the player was in the box score (DNPs included)."""
    g = games[["game_id", "season", "game_date"]]
    p = player_stats.merge(g, on="game_id", validate="many_to_one").sort_values(["player_id", "game_date"])
    p["usage_x_min"] = p.usage_pct.fillna(0) * p.minutes
    p["played"] = (p.minutes > 0).astype(float)

    grp = p.groupby("player_id")
    sgrp = p.groupby(["player_id", "season"])
    snap = p[["player_id", "team_id", "season", "game_date"]].copy()
    snap["src_date"] = p.game_date
    snap = snap.rename(columns={"team_id": "src_team_id", "season": "src_season"})

    def roll(col, n):
        return grp[col].transform(lambda s: s.rolling(n, min_periods=1).sum())

    sums = {}
    for n in PLAYER_WINDOWS:
        sums[f"l{n}"] = {c: roll(c, n) for c in ["minutes", "usage_x_min", "started", "played"] + PER36_STATS}
        sums[f"l{n}"]["games"] = grp.minutes.transform(lambda s: s.rolling(n, min_periods=1).count())
    sums["season"] = {c: sgrp[c].cumsum() for c in ["minutes", "usage_x_min", "started", "played"] + PER36_STATS}
    sums["season"]["games"] = sgrp.cumcount() + 1

    for w, s in sums.items():
        snap[f"{w}_min_avg"] = s["minutes"] / s["games"]
        # minutes in the games he actually played: a player back from an injury absence
        # is not a low-minutes player just because the absence counts as zeros above
        snap[f"{w}_min_played"] = s["minutes"] / s["played"].where(s["played"] > 0)
        snap[f"{w}_played_rate"] = s["played"] / s["games"]
        snap[f"{w}_start_rate"] = s["started"] / s["games"]
        snap[f"{w}_usage"] = s["usage_x_min"] / s["minutes"].where(s["minutes"] > 0)
        for c in PER36_STATS:
            snap[f"{w}_{c}_per36"] = 36 * s[c] / s["minutes"].where(s["minutes"] > 0)
    snap["season_games"] = sums["season"]["games"]
    return snap


def player_features(games: pd.DataFrame, player_stats: pd.DataFrame,
                    rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features for (game_id, player_id, team_id) rows. Defaults to every box score row."""
    if rows is None:
        rows = player_stats[["game_id", "player_id", "team_id"]]
    rows = rows.merge(games[["game_id", "season", "game_date"]], on="game_id", validate="many_to_one")
    f = _asof(rows, player_snapshots(games, player_stats), by="player_id")

    new_season = f.src_season != f.season
    season_cols = [c for c in f.columns if c.startswith("season_")]
    f.loc[new_season, season_cols] = np.nan
    f.loc[new_season, "season_games"] = 0
    f["season_games"] = f.season_games.fillna(0).astype(int)
    f["changed_team"] = f.src_team_id.notna() & (f.src_team_id != f.team_id)
    f["days_since_last"] = (pd.to_datetime(f.game_date) - pd.to_datetime(f.src_date)).dt.days

    # Team games missed since the player's last box score (absence / injury return signal).
    team_games = pd.concat([
        games[games.status == "final"][["game_id", "game_date", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
        games[games.status == "final"][["game_id", "game_date", "away_team_id"]].rename(columns={"away_team_id": "team_id"}),
    ])
    team_games["game_date"] = pd.to_datetime(team_games.game_date)
    f["team_games_missed"] = _games_between(f, team_games)
    return f.drop(columns=["src_season", "src_team_id"]).sort_values(
        ["game_date", "game_id", "player_id"]).reset_index(drop=True)


ROTATION_LOOKBACK = 5      # team games: a player who played in any of them is "in the rotation"


def missing_rotation(games: pd.DataFrame, player_stats: pd.DataFrame,
                     available: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per (game, team): rotation players who are not available for this game.

    Rotation = played (minutes > 0) for this team in any of its last ROTATION_LOOKBACK
    finished games before this game, in the same season. A player whose latest game
    before this one was for another team has left and is not counted as missing. `available` lists (game_id, player_id) who can
    play; by default the game's box score (everyone dressed, DNPs included). Live, it
    comes from the injury report and lineups instead.

    Returns missing_players, missing_min (sum of their last-10 minutes averages) and
    missing_usage_min (sum of usage x minutes), from features dated before the game.
    """
    if available is None:
        available = player_stats[["game_id", "player_id"]]
    g = games[["game_id", "game_date", "season"]].assign(game_date=lambda d: pd.to_datetime(d.game_date))
    played = player_stats[player_stats.minutes > 0][["game_id", "player_id", "team_id"]].merge(g, on="game_id")

    team_games = (played[["game_id", "team_id", "game_date", "season"]].drop_duplicates()
                  .sort_values(["team_id", "game_date"]))
    team_games["seq"] = team_games.groupby("team_id").cumcount()
    played = played.merge(team_games[["game_id", "team_id", "seq"]], on=["game_id", "team_id"])

    # Target team-games: both teams of every game listed in `available` (finished or upcoming).
    sel = games[games.game_id.isin(available.game_id.unique())]
    targets = pd.concat([sel[["game_id", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
                         sel[["game_id", "away_team_id"]].rename(columns={"away_team_id": "team_id"})])
    targets = targets.merge(g, on="game_id")
    # Position of each target among the team's finished games: games strictly before it.
    tg_dates = {t: d.game_date.values for t, d in team_games.groupby("team_id")}
    targets["n_before"] = [np.searchsorted(tg_dates.get(t, np.array([], "datetime64[ns]")), d, side="left")
                           for t, d in zip(targets.team_id, targets.game_date.values)]

    rows = []
    by_team = {t: d for t, d in played.groupby("team_id")}
    for tgt in targets.itertuples():
        p = by_team.get(tgt.team_id)
        if p is None or tgt.n_before == 0:
            continue
        recent = p[(p.seq >= tgt.n_before - ROTATION_LOOKBACK) & (p.seq < tgt.n_before)
                   & (p.season == tgt.season)]
        for pid in recent.player_id.unique():
            rows.append((tgt.game_id, tgt.team_id, pid, tgt.game_date))
    rot = pd.DataFrame(rows, columns=["game_id", "team_id", "player_id", "game_date"])
    if not rot.empty:
        # Drop players who have since played for another team (traded or released and signed).
        last = played.sort_values("game_date")[["player_id", "game_date", "team_id"]].rename(
            columns={"team_id": "last_team"})
        rot = pd.merge_asof(rot.sort_values("game_date"), last, on="game_date", by="player_id",
                            allow_exact_matches=False)
        rot = rot[rot.last_team == rot.team_id].drop(columns="last_team")
    if rot.empty:
        return pd.DataFrame(columns=["game_id", "team_id", "missing_players", "missing_min", "missing_usage_min"])

    avail = available[["game_id", "player_id"]].assign(_ok=True)
    rot = rot.merge(avail, on=["game_id", "player_id"], how="left")
    miss = rot[rot._ok.isna()].drop(columns="_ok")

    snaps = player_snapshots(games, player_stats)[["player_id", "src_date", "l10_min_avg", "l10_usage"]]
    miss = _asof(miss.assign(game_date=miss.game_date.dt.date), snaps, by="player_id")
    miss["usage_min"] = miss.l10_usage.fillna(0) * miss.l10_min_avg.fillna(0)
    out = miss.groupby(["game_id", "team_id"]).agg(
        missing_players=("player_id", "size"),
        missing_min=("l10_min_avg", "sum"),
        missing_usage_min=("usage_min", "sum")).reset_index()
    full = targets[["game_id", "team_id"]].merge(out, on=["game_id", "team_id"], how="left")
    return full.fillna({"missing_players": 0, "missing_min": 0.0, "missing_usage_min": 0.0})


def _games_between(f: pd.DataFrame, team_games: pd.DataFrame) -> np.ndarray:
    """For each row: team's finished games strictly after src_date and strictly before game_date."""
    out = np.full(len(f), np.nan)
    dates = {t: np.sort(d.game_date.values) for t, d in team_games.groupby("team_id")}
    gd = pd.to_datetime(f.game_date).values
    sd = pd.to_datetime(f.src_date).values
    for i, (team, g, s) in enumerate(zip(f.team_id.values, gd, sd)):
        if pd.isna(s) or team not in dates:
            continue
        d = dates[team]
        out[i] = np.searchsorted(d, g, side="left") - np.searchsorted(d, s, side="right")
    return out
