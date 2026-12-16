"""The official NBA injury report (PDF), parsed into rows and the day's ruled-out players.

Reports are published through the day at
  https://ak-static.cms.nba.com/referee/injury/Injury-Report_<YYYY-MM-DD>_<hh>_<mm><AM|PM>.pdf
and listed on www.nba.com/players/injury-report (reachable from GitHub Actions).

The PDF is a table. Its text comes out of pypdf as pieces with page coordinates; rows are
rebuilt from the height on the page and columns from the left edge of each header. Game
date, time, matchup and team are printed only on the first row of their group, so they
carry down. A reason that wraps onto extra lines is joined to the nearest player row.
"""

from __future__ import annotations

import io
import re
from datetime import datetime

import pandas as pd
import requests

from nba_model import odds_api

STATUSES = ["Out", "Doubtful", "Questionable", "Probable", "Available"]
RULED_OUT = {"Out", "Doubtful"}          # left out of the projection; Questionable plays (DECISIONS 52)
HEADERS = {"Game Date": "date", "Game Time": "time", "Matchup": "matchup", "Team": "team",
           "Player Name": "player", "Current Status": "status", "Reason": "reason"}
URL_RE = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0 Safari/537.36"}


def report_time(url: str) -> pd.Timestamp:
    """Eastern time printed in the file name."""
    m = URL_RE.search(url)
    if not m:
        raise ValueError(f"not an injury report URL: {url}")
    d, hh, mm, ap = m.groups()
    t = datetime.strptime(f"{d} {hh}:{mm} {ap}", "%Y-%m-%d %I:%M %p")
    return pd.Timestamp(t).tz_localize("America/New_York")


def latest_report_url(web, day) -> str | None:
    """Latest report published on or before `day` (US Eastern), from the www.nba.com listing.
    A report also lists the next day's games, so the previous evening's report covers a day
    until that day's first report is out; the caller keeps only the day's games."""
    pp = web.page_props("/players/injury-report")
    urls = [r["url"] for r in (pp.get("injuryReports") or {}).get("reports", []) if URL_RE.search(r.get("url", ""))]
    d = pd.Timestamp(day).date().isoformat()
    urls = [u for u in urls if URL_RE.search(u).group(1) <= d]
    return max(urls, key=report_time) if urls else None


def fetch_pdf(url: str) -> bytes:
    r = requests.get(url, headers=UA, timeout=45)
    if r.status_code != 200 or not r.content.startswith(b"%PDF"):
        raise RuntimeError(f"injury report {url}: HTTP {r.status_code}")
    return r.content


def _pieces(page) -> list[tuple[float, float, str]]:
    out = []

    def visit(text, cm, tm, font, size):
        if text.strip():
            x = cm[0] * tm[4] + cm[2] * tm[5] + cm[4]
            y = cm[1] * tm[4] + cm[3] * tm[5] + cm[5]
            out.append((y, x, text.strip()))
    page.extract_text(visitor_text=visit)
    return out


def _rows(pieces, tol: float = 1.5) -> list[tuple[float, list[tuple[float, str]]]]:
    rows: list[tuple[float, list]] = []
    for y, x, t in sorted(pieces, key=lambda p: (-p[0], p[1])):
        if rows and abs(rows[-1][0] - y) <= tol:
            rows[-1][1].append((x, t))
        else:
            rows.append((y, [(x, t)]))
    return rows


def parse_report(pdf: bytes) -> pd.DataFrame:
    """One row per player listed: game_date, matchup, team, player_name_raw, status, reason.
    Teams marked NOT YET SUBMITTED get one row with status None."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(pdf))
    out, ctx = [], {"date": None, "time": None, "matchup": None, "team": None}
    cols = None
    for page in reader.pages:
        rows = _rows(_pieces(page))
        body = rows
        # header row (page 1, sometimes repeated): columns start at its words; later pages reuse them
        for i, (y, items) in enumerate(rows):
            words = [t for _, t in items]
            if "Matchup" in words and "Player" in words:
                games_x = sorted(x for x, t in items if t == "Game")
                cols = sorted([(games_x[0] - 3, "date"), (games_x[1] - 3, "time")] +
                              [(min(x for x, t in items if t == name.split()[0]) - 3, key)
                               for name, key in HEADERS.items() if not name.startswith("Game")])
                body = rows[i + 1:]
                break
        if cols is None:
            continue
        entries, orphans = [], []
        for y, items in body:
            cells: dict[str, list[str]] = {}
            for x, t in sorted(items):
                key = [k for left, k in cols if x >= left]
                if key:
                    cells.setdefault(key[-1], []).append(t)
            text = {k: " ".join(v) for k, v in cells.items()}
            joined = " ".join(text.values())
            if "Report:" in joined or re.fullmatch(r"Page \d+ of \d+", joined.strip()):
                continue
            for k in ("date", "time", "matchup"):
                if text.get(k):
                    ctx[k] = text[k]
            if text.get("team"):
                ctx["team"] = text["team"]
            if "NOT YET SUBMITTED" in joined.upper():
                entries.append({**ctx, "player": None, "status": None, "reason": "NOT YET SUBMITTED", "y": y})
            elif text.get("player") and text.get("status") in STATUSES:
                entries.append({**ctx, "player": text["player"], "status": text["status"], "y": y,
                                "_parts": [(y, text.get("reason", ""))]})
            elif text.get("reason"):
                orphans.append((y, text["reason"]))
        # a wrapped reason is centred on its row: join each extra line to the nearest player row
        listed = [e for e in entries if e.get("player")]
        for y, t in orphans:
            if listed:
                min(listed, key=lambda e: abs(e["y"] - y))["_parts"].append((y, t))
        for e in listed:
            e["reason"] = " ".join(t for _, t in sorted(e.pop("_parts"), key=lambda p: -p[0]) if t)
        out += entries
    df = pd.DataFrame(out, columns=["date", "time", "matchup", "team", "player", "status", "reason", "y"])
    df["game_date"] = pd.to_datetime(df.date, format="%m/%d/%Y", errors="coerce").dt.date
    df["player_name_raw"] = df.player.map(_first_last)
    df["reason"] = df.reason.str.replace(r"\s+-\s*", " - ", regex=True).str.strip()
    return df.drop(columns=["date", "y", "player"])


def _first_last(name):
    """'Udeh Jr., Ernest' -> 'Ernest Udeh Jr.'"""
    if not isinstance(name, str):
        return None
    last, _, first = name.partition(",")
    return f"{first.strip()} {last.strip()}".strip()


def match(report: pd.DataFrame, games: pd.DataFrame, teams: pd.DataFrame, roster: pd.DataFrame,
          players: pd.DataFrame) -> pd.DataFrame:
    """Add game_id, team_id and player_id. Teams by abbreviation in the matchup plus the
    nickname in the team text; players by normalised name among that team's roster."""
    ab = teams.set_index("abbreviation").team_id
    nick = {t.team_id: odds_api.normalize_name(t.name) for t in teams.itertuples()}
    g = games.assign(game_date=pd.to_datetime(games.game_date).dt.date)
    r = report.copy()
    away_home = r.matchup.str.split("@", expand=True)
    r["away_id"], r["home_id"] = away_home[0].map(ab), away_home[1].map(ab)

    def team_of(row):
        t = odds_api.normalize_name(str(row.team)).replace(" ", "")
        for tid in (row.away_id, row.home_id):
            if pd.notna(tid) and nick[int(tid)].replace(" ", "") in t:
                return int(tid)
        return None
    r["team_id"] = r.apply(team_of, axis=1)
    r = r.merge(g[["game_id", "game_date", "home_team_id", "away_team_id"]],
                left_on=["game_date", "home_id", "away_id"], right_on=["game_date", "home_team_id", "away_team_id"],
                how="left").drop(columns=["home_team_id", "away_team_id", "away_id", "home_id"])
    names = players.set_index("player_id").full_name.map(odds_api.normalize_name)
    ros = roster.assign(norm=roster.player_id.map(names))
    lookup = {(t, n): p for t, n, p in zip(ros.team_id, ros.norm, ros.player_id)}
    every = {n: p for p, n in names.items()}
    r["player_id"] = [lookup.get((t, odds_api.normalize_name(n))) or every.get(odds_api.normalize_name(n))
                      if isinstance(n, str) else None for t, n in zip(r.team_id, r.player_name_raw)]
    return r


def ruled_out(matched: pd.DataFrame) -> set:
    """{(team_id, player_id)} listed Out or Doubtful."""
    m = matched[matched.status.isin(RULED_OUT) & matched.player_id.notna() & matched.team_id.notna()]
    return {(int(t), int(p)) for t, p in zip(m.team_id, m.player_id)}
