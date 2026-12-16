"""Check which data sources answer from the machine this runs on (used once from GitHub Actions).

    python scripts/probe_sources.py --out probe_result.json

stats.nba.com does not answer many cloud IP ranges (nba_api docs), so this tries it
next to the cdn.nba.com feeds, the official injury report site and The Odds API
(no key: a 401 still proves the host is reachable). Needs no secrets.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time

import requests

TIMEOUT = 25
BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
           "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com",
           "Accept": "application/json, text/plain, */*"}


def timed(name: str, fn) -> dict:
    t = time.time()
    try:
        detail = fn()
        return {"source": name, "ok": True, "seconds": round(time.time() - t, 1), "detail": detail}
    except Exception as e:  # noqa: BLE001 - the point is to record any failure
        return {"source": name, "ok": False, "seconds": round(time.time() - t, 1),
                "detail": f"{type(e).__name__}: {str(e)[:200]}"}


def get(url: str, expect=(200,), **kw) -> requests.Response:
    r = requests.get(url, headers=BROWSER, timeout=TIMEOUT, **kw)
    if r.status_code not in expect:
        raise RuntimeError(f"HTTP {r.status_code}")
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="probe_result.json")
    args = ap.parse_args()
    res, state = [], {}

    def cdn_schedule():
        d = get("https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json").json()
        games = [g for day in d["leagueSchedule"]["gameDates"] for g in day["games"]]
        final = [g for g in games if g.get("gameStatus") == 3]
        state["game_id"] = final[-1]["gameId"] if final else None
        return f"season {d['leagueSchedule']['seasonYear']}, {len(games)} games, {len(final)} final, last final {state['game_id']}"

    def cdn_scoreboard():
        d = get("https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json").json()
        return f"{d['scoreboard']['gameDate']}: {len(d['scoreboard']['games'])} games"

    def cdn_box():
        gid = state.get("game_id") or "0022600231"
        d = get(f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json").json()
        g = d["game"]
        return f"{gid}: {len(g['homeTeam']['players'])} + {len(g['awayTeam']['players'])} players"


    def stats_nba_api():
        from nba_api.stats.endpoints import LeagueGameLog
        d = LeagueGameLog(season="2026-27", season_type_all_star="Regular Season", timeout=TIMEOUT).get_dict()
        return f"{len(d['resultSets'][0]['rowSet'])} team-game rows"

    def stats_box():
        from nba_api.stats.endpoints import BoxScoreTraditionalV3
        gid = state.get("game_id") or "0022600231"
        d = BoxScoreTraditionalV3(game_id=gid, timeout=TIMEOUT).get_dict()
        return f"{gid}: keys {list(d)[:3]}"

    def injury_site():
        r = requests.get("https://www.nba.com/players/injury-report", headers={"User-Agent": BROWSER["User-Agent"]},
                         timeout=TIMEOUT)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        links = sorted(set(re.findall(r"https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_[^\"'\s>]+\.pdf", r.text)))
        state["injury_pdf"] = links[-1] if links else None
        return f"{len(links)} report links, latest {state['injury_pdf']}"

    def injury_pdf():
        r = requests.get(state["injury_pdf"], headers={"User-Agent": BROWSER["User-Agent"]}, timeout=TIMEOUT)
        if r.status_code != 200 or not r.content.startswith(b"%PDF"):
            raise RuntimeError(f"HTTP {r.status_code}, starts {r.content[:8]!r}")
        return f"{len(r.content):,} bytes"

    def odds_api():
        r = requests.get("https://api.the-odds-api.com/v4/sports", timeout=TIMEOUT)
        if r.status_code not in (200, 401):
            raise RuntimeError(f"HTTP {r.status_code}")
        return f"HTTP {r.status_code} (401 expected without a key)"

    lineups_url = "https://stats.nba.com/js/data/leaders/00_daily_lineups_20261215.json"

    def lineups_plain():                     # Dec 16, 2026: the starting lineups feed (DECISIONS 58)
        r = requests.get(lineups_url, timeout=TIMEOUT)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        return f"{len(r.json()['games'])} games, {len(r.content)} bytes"

    def lineups_browser():
        r = requests.get(lineups_url, timeout=TIMEOUT, headers={**BROWSER, "Referer": "https://www.nba.com/",
                                                              "Origin": "https://www.nba.com"})
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        return f"{len(r.json()['games'])} games, {len(r.content)} bytes"

    # Dec 16, 2026: only the lineups feed is checked now; the others were checked on Dec 16 (DECISIONS 48).
    for name, fn in [("stats.nba.com lineups feed, plain request", lineups_plain),
                     ("stats.nba.com lineups feed, browser headers", lineups_browser)]:
        res.append(timed(name, fn))
        print(f"{'OK  ' if res[-1]['ok'] else 'FAIL'} {name} ({res[-1]['seconds']}s): {res[-1]['detail']}", flush=True)

    out = {"ran_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
           "python": platform.python_version(), "results": res}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
