"""Turn raw NBA responses into tables shaped like db/schema.sql.

Pure functions: JSON in, DataFrames out. No network access here (see fetch.py).

Derived numbers use the standard public formulas (Basketball-Reference glossary):
  possessions  0.5 * (team estimate + opponent estimate), where an estimate is
               FGA + 0.4*FTA - 1.07 * ORB/(ORB + opp DRB) * (FGA - FGM) + TOV
  pace         48 * possessions / (team minutes / 5)
  off_rating   100 * points / possessions   (def_rating uses opponent points)
  usage_pct    (FGA + 0.44*FTA + TOV) * (team minutes / 5)
               / (minutes * (team FGA + 0.44*team FTA + team TOV)), as a fraction
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Game id prefix -> season type. Preseason (001), All-Star (003) and the NBA Cup final
# (006, which does not count in official stats) are left out.
SEASON_TYPES = {"002": "Regular Season", "004": "Playoffs", "005": "PlayIn"}
LOG_SEASON_TYPES = ["Regular Season", "PlayIn", "Playoffs"]

STATUS = {1: "scheduled", 2: "live", 3: "final"}

TEAM_COLUMNS = ["team_id", "abbreviation", "city", "name", "conference",
                "arena_lat", "arena_lon", "timezone", "odds_api_name"]
GAME_COLUMNS = ["game_id", "season", "season_type", "game_date", "tipoff_utc",
                "home_team_id", "away_team_id", "status", "home_score", "away_score"]
BOX_STATS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
             "ast", "stl", "blk", "tov", "pf"]
TEAM_STAT_COLUMNS = (["game_id", "team_id", "is_home", "minutes", "pts"] + BOX_STATS
                     + ["possessions", "pace", "off_rating", "def_rating"])
PLAYER_STAT_COLUMNS = (["game_id", "player_id", "team_id", "started", "played", "dnp_reason",
                        "minutes", "pts"] + BOX_STATS + ["plus_minus", "usage_pct"])


# --- schedule ----------------------------------------------------------------

def parse_schedule(data: dict, season: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Games and teams from ScheduleLeagueV2."""
    games, teams = [], {}
    for day in data["leagueSchedule"]["gameDates"]:
        for g in day["games"]:
            season_type = SEASON_TYPES.get(g["gameId"][:3])
            if season_type is None:
                continue
            home, away = g["homeTeam"], g["awayTeam"]
            status = STATUS.get(g["gameStatus"], "scheduled")
            text = (g.get("gameStatusText") or "").upper()
            if "PPD" in text or "POSTPONED" in text:
                status = "postponed"
            elif "CANCEL" in text:
                status = "cancelled"
            final = status == "final"
            games.append({
                "game_id": g["gameId"],
                "season": season,
                "season_type": season_type,
                "game_date": pd.Timestamp(g["gameDateEst"][:10]).date(),
                "tipoff_utc": _tipoff(g),
                "home_team_id": home["teamId"],
                "away_team_id": away["teamId"],
                "status": status,
                "home_score": home["score"] if final else None,
                "away_score": away["score"] if final else None,
                "if_necessary": str(g.get("ifNecessary", "false")).lower() == "true",
            })
            for t in (home, away):
                teams[t["teamId"]] = {
                    "team_id": t["teamId"], "abbreviation": t["teamTricode"],
                    "city": t["teamCity"], "name": t["teamName"],
                }
    games_df = pd.DataFrame(games)
    if not games_df.empty:
        # An unplayed "if necessary" playoff game in a finished season never happened.
        games_df = games_df[~(games_df.if_necessary & (games_df.status != "final"))]
        games_df = games_df.drop(columns="if_necessary").reset_index(drop=True)
    teams_df = pd.DataFrame(list(teams.values())).reindex(columns=TEAM_COLUMNS)
    return games_df, teams_df


def _tipoff(g: dict):
    """Tip-off in UTC, or NaT when the schedule has no time yet.

    Midnight UTC is a real tip-off (7:00 pm EST / 8:00 pm EDT). A time is unset when
    the status says TBD or the Eastern time is midnight, which no NBA game uses.
    """
    value = g.get("gameDateTimeUTC")
    if not value:
        return pd.NaT
    if "TBD" in (g.get("gameStatusText") or "").upper():
        return pd.NaT
    est = g.get("gameDateTimeEst") or ""
    if est[11:16] == "00:00":
        return pd.NaT
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


# --- team box scores -----------------------------------------------------------

def parse_team_log(data: dict) -> pd.DataFrame:
    """Team box score rows from LeagueGameLog (player_or_team = T)."""
    rs = data["resultSets"][0]
    df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
    if df.empty:
        return pd.DataFrame(columns=TEAM_STAT_COLUMNS)
    out = pd.DataFrame({
        "game_id": df.GAME_ID,
        "team_id": df.TEAM_ID,
        "is_home": df.MATCHUP.str.contains(" vs. ", regex=False),
        "minutes": df.MIN.astype(float),
        "pts": df.PTS,
    })
    for col in BOX_STATS:
        out[col] = df[col.upper()]
    return out


def add_team_ratings(team: pd.DataFrame) -> pd.DataFrame:
    """Possessions, pace and offensive/defensive rating per team-game. Needs both teams of each game."""
    counts = team.groupby("game_id").team_id.transform("size")
    if (counts != 2).any():
        bad = sorted(team.loc[counts != 2, "game_id"].unique())[:10]
        raise ValueError(f"games without exactly two team rows: {bad}")

    # Both teams always play the same minutes. The official log occasionally under-reports
    # one side (0022600231: 168 for one team, 240 in every player row), so use the larger.
    game_min = team.groupby("game_id").minutes.transform("max")
    wrong = team.minutes != game_min
    if wrong.any():
        log.warning("team minutes corrected to the opponent's in %d rows, e.g. %s",
                    int(wrong.sum()), sorted(team.loc[wrong, "game_id"].unique())[:5])
        team = team.assign(minutes=game_min)

    opp = team.rename(columns={c: f"opp_{c}" for c in team.columns if c != "game_id"})
    m = team.merge(opp, on="game_id")
    m = m[m.team_id != m.opp_team_id].copy()

    def estimate(p, q):  # p = team prefix, q = opponent prefix
        orb_share = m[f"{p}oreb"] / (m[f"{p}oreb"] + m[f"{q}dreb"])
        return (m[f"{p}fga"] + 0.4 * m[f"{p}fta"]
                - 1.07 * orb_share * (m[f"{p}fga"] - m[f"{p}fgm"]) + m[f"{p}tov"])

    m["possessions"] = 0.5 * (estimate("", "opp_") + estimate("opp_", ""))
    m["pace"] = 48 * m.possessions / (m.minutes / 5)
    m["off_rating"] = 100 * m.pts / m.possessions
    m["def_rating"] = 100 * m.opp_pts / m.possessions
    for c in ["possessions", "pace", "off_rating", "def_rating"]:
        m[c] = m[c].round(2)
    return m[TEAM_STAT_COLUMNS].sort_values(["game_id", "team_id"]).reset_index(drop=True)


# --- player box scores -------------------------------------------------------

_MIN_CLOCK = re.compile(r"^(\d+):(\d{1,2})$")
_MIN_ISO = re.compile(r"^PT(\d+)M([\d.]+)S$")


def parse_minutes(value) -> float:
    """'45:15' or 'PT45M15.00S' -> 45.25. Blank -> 0."""
    if value is None:
        return 0.0
    s = str(value).strip()
    if s == "":
        return 0.0
    for pattern in (_MIN_CLOCK, _MIN_ISO):
        m = pattern.match(s)
        if m:
            return round(int(m.group(1)) + float(m.group(2)) / 60, 2)
    raise ValueError(f"unrecognised minutes value: {value!r}")


def parse_box(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Player rows and player names from BoxScoreTraditionalV3."""
    box = data["boxScoreTraditional"]
    game_id = box["gameId"]
    rows, players = [], []
    for side in ("homeTeam", "awayTeam"):
        team = box[side]
        for p in team["players"]:
            s = p["statistics"]
            minutes = parse_minutes(s["minutes"])
            comment = (p.get("comment") or "").strip()
            rows.append({
                "game_id": game_id,
                "player_id": p["personId"],
                "team_id": team["teamId"],
                # Starters are the only players with a position in the box score.
                "started": bool((p.get("position") or "").strip()),
                "played": minutes > 0,
                "dnp_reason": comment or None,
                "minutes": minutes,
                "pts": s["points"],
                "fgm": s["fieldGoalsMade"], "fga": s["fieldGoalsAttempted"],
                "fg3m": s["threePointersMade"], "fg3a": s["threePointersAttempted"],
                "ftm": s["freeThrowsMade"], "fta": s["freeThrowsAttempted"],
                "oreb": s["reboundsOffensive"], "dreb": s["reboundsDefensive"],
                "reb": s["reboundsTotal"], "ast": s["assists"], "stl": s["steals"],
                "blk": s["blocks"], "tov": s["turnovers"], "pf": s["foulsPersonal"],
                "plus_minus": s["plusMinusPoints"],
            })
            players.append({
                "player_id": p["personId"],
                "full_name": f"{p['firstName']} {p['familyName']}".strip(),
            })
    return pd.DataFrame(rows), pd.DataFrame(players)


def add_usage(player: pd.DataFrame, team: pd.DataFrame) -> pd.DataFrame:
    t = team[["game_id", "team_id", "minutes", "fga", "fta", "tov"]].rename(
        columns={"minutes": "tm_min", "fga": "tm_fga", "fta": "tm_fta", "tov": "tm_tov"})
    m = player.merge(t, on=["game_id", "team_id"], how="left", validate="many_to_one")
    num = (m.fga + 0.44 * m.fta + m.tov) * (m.tm_min / 5)
    den = m.minutes * (m.tm_fga + 0.44 * m.tm_fta + m.tm_tov)
    m["usage_pct"] = np.where(m.minutes > 0, num / den.where(den > 0), np.nan)
    m["usage_pct"] = m.usage_pct.round(4)
    return m[PLAYER_STAT_COLUMNS]
