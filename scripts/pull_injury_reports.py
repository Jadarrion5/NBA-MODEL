"""Official NBA injury reports as they stood at each backtest decision time (DECISIONS 72).

For each game of the season, the report used is the latest one published at least
REPORT_LAG before the game's decision odds snapshot (reports come out every 15 minutes;
a missing file steps back 15 minutes at a time). Rows are matched to players with box
scores dated before the game only.

    python scripts/pull_injury_reports.py                # 2025-26, the backtest season
    python scripts/pull_injury_reports.py --season 2026-27

Writes data/intermediate/injury_reports_<season>.parquet: game_id, team_id, player_id,
status, report_at, decision_at. PDFs are cached in data/raw/injury_reports/.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import config, injuries, live  # noqa: E402

IN_DIR = config.DATA_DIR / "intermediate"
CACHE = config.RAW_DIR / "injury_reports"
REPORT_LAG = pd.Timedelta(minutes=10)     # a report needs a few minutes to be posted
DEFAULT_DECISION_ET = "10:55"         # most common decision snapshot in the 2025-26 backtest
MAX_STEPS = 16                            # look back at most 4 hours for a published report
URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{}.pdf"
log = logging.getLogger("injury_reports")


def slot_name(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%d_%I_%M%p")


def report_slot(decision_at: pd.Timestamp) -> pd.Timestamp:
    """The quarter hour at or before decision time minus REPORT_LAG (US Eastern)."""
    t = decision_at.tz_convert("America/New_York") - REPORT_LAG
    return t.floor("15min")


def get_pdf(t: pd.Timestamp, session: requests.Session) -> bytes | None:
    """The PDF for slot t from the cache or the NBA, None when that slot was not published."""
    path = CACHE / f"{slot_name(t)}.pdf"
    miss = CACHE / f"{slot_name(t)}.missing"
    if path.exists():
        return path.read_bytes()
    if miss.exists():
        return None
    # until late December 2025 reports were hourly, named ..._11AM.pdf instead of ..._11_00AM.pdf
    names = [slot_name(t)] + ([t.strftime("%Y-%m-%d_%I%p")] if t.minute == 0 else [])
    for name in names:
        r = session.get(URL.format(name), headers=injuries.UA, timeout=45)
        time.sleep(0.3)
        if r.status_code == 200 and r.content.startswith(b"%PDF"):
            path.write_bytes(r.content)
            return r.content
        if r.status_code not in (403, 404):
            raise RuntimeError(f"{name}: HTTP {r.status_code}")
    miss.touch()
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default=config.BACKTEST_SEASON)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    CACHE.mkdir(parents=True, exist_ok=True)

    games = pd.read_parquet(IN_DIR / "games.parquet")
    players = pd.read_parquet(IN_DIR / "player_game_stats.parquet")
    people = pd.read_parquet(IN_DIR / "players.parquet")
    teams = pd.read_parquet(IN_DIR / "teams.parquet")
    odds_file = IN_DIR / f"odds_snapshots_{args.season}.parquet"
    if odds_file.exists():
        odds = pd.read_parquet(odds_file, columns=["game_id", "snapshot_at", "snapshot_kind"])
        dec = (odds[odds.snapshot_kind == "decision"].groupby("game_id").snapshot_at.min()
               .pipe(lambda s: pd.to_datetime(s, utc=True)))
    else:   # no stored odds (e.g. 2026-27): the backtest's usual decision time, DEFAULT_DECISION_ET
        fin = games[(games.season == args.season) & (games.status == "final")]
        dec = pd.Series([pd.Timestamp(f"{d} {DEFAULT_DECISION_ET}").tz_localize("America/New_York").tz_convert("UTC")
                         for d in fin.game_date], index=fin.game_id.values)
        log.info("no odds file for %s: decision time %s ET for every game", args.season, DEFAULT_DECISION_ET)
    season_games = games[(games.season == args.season) & games.game_id.isin(dec.index)].copy()
    season_games["decision_at"] = season_games.game_id.map(dec)
    season_games["slot"] = season_games.decision_at.map(report_slot)
    gdate = games.set_index("game_id").game_date
    log.info("%d games, %d report slots", len(season_games), season_games.slot.nunique())

    session = requests.Session()
    found: dict[pd.Timestamp, pd.Timestamp | None] = {}
    for slot in sorted(season_games.slot.unique()):
        t = slot
        for _ in range(MAX_STEPS):
            if get_pdf(t, session) is not None:
                found[slot] = t
                break
            t -= pd.Timedelta(minutes=15)
        else:
            found[slot] = None
            log.warning("no report within %d steps before %s", MAX_STEPS, slot)

    out = []
    parsed: dict[pd.Timestamp, pd.DataFrame] = {}
    for (slot, date), grp in season_games.groupby(["slot", "game_date"]):
        t = found.get(slot)
        if t is None:
            continue
        if t not in parsed:
            parsed[t] = injuries.parse_report((CACHE / f"{slot_name(t)}.pdf").read_bytes())
        # names matched against box scores dated before this day only
        before = players[players.game_id.map(gdate) < date]
        pool = live.team_players(games, before, grp)
        m = injuries.match(parsed[t], games, teams, pool, people)
        m = m[m.game_id.isin(grp.game_id) & m.status.notna()]
        out.append(m.assign(report_at=t, decision_at=m.game_id.map(grp.set_index("game_id").decision_at))[
            ["game_id", "team_id", "player_id", "player_name_raw", "status", "report_at", "decision_at"]])
    rows = pd.concat(out, ignore_index=True)
    covered = rows.game_id.nunique()
    log.info("rows %d, games with a report %d of %d, unmatched names %d, ruled out %d",
             len(rows), covered, len(season_games), int(rows.player_id.isna().sum()),
             int(rows.status.isin(injuries.RULED_OUT).sum()))
    lag = (rows.decision_at - rows.report_at.map(lambda x: x.tz_convert("UTC"))).dt.total_seconds() / 60
    log.info("report age at decision (minutes): median %.0f, max %.0f", lag.median(), lag.max())
    path = IN_DIR / f"injury_reports_{args.season}.parquet"
    rows.astype({"report_at": "datetime64[ns, America/New_York]"}).to_parquet(path, index=False)
    print(f"Wrote {path}: {len(rows):,} rows for {covered} of {len(season_games)} games")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
