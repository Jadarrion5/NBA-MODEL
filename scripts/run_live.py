"""Daily projection job (GitHub Actions, or locally for a dry run).

    # cloud: history from Supabase, new games from www.nba.com, live odds, results to Supabase
    python scripts/run_live.py

    # offline check on a past date: local history cut before the date, the backtest's saved
    # odds, results to data/live/<date>.json. Spends no odds credits and writes nothing remote.
    python scripts/run_live.py --date 2026-03-10 --history local --odds saved --write json

Steps: load history, add finished games and the day's schedule from www.nba.com, read
odds, project and price every line (nba_model/live.py), write a model run, projections,
player projections and the flagged plays (tracker) to Supabase.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import backtest as B  # noqa: E402
from nba_model import config, db, history, injuries, lineups, live, nba_web, odds_api, publish, settle, store  # noqa: E402

log = logging.getLogger("run_live")
ET = "America/New_York"
LIVE_DIR = config.DATA_DIR / "live"


def today_et() -> pd.Timestamp:
    return pd.Timestamp.now(tz=ET).normalize().tz_localize(None)


def local_history(day) -> dict:
    """Local parquet as it stood before `day`: later games become scheduled, their results removed."""
    t = {n: store.local_table(n) for n in store.TABLES}
    g = t["games"]
    gd = pd.to_datetime(g.game_date)
    g = g[gd <= pd.Timestamp(day)].copy()
    on_day = pd.to_datetime(g.game_date) == pd.Timestamp(day)
    g.loc[on_day, ["status", "home_score", "away_score"]] = ["scheduled", np.nan, np.nan]
    t["games"] = g
    done = set(g.game_id[~on_day])
    for n in ["team_game_stats", "player_game_stats"]:
        t[n] = t[n][t[n].game_id.isin(done)]
    return t


TOP_UP_LOOKBACK_DAYS = 7      # an unfinished game older than this is not looked up again


def top_up_start(games: pd.DataFrame, day) -> pd.Timestamp:
    """First date to fetch: the day after the last finished game, or earlier if a game before
    `day` (within TOP_UP_LOOKBACK_DAYS) is still stored as scheduled or live. A near-tip run can
    store one game of a night as final before the rest finish; that night must still be fetched."""
    day = pd.Timestamp(day).normalize()
    gd = pd.to_datetime(games.game_date)
    final = games.status == "final"
    start = gd[final].max() + pd.Timedelta(days=1) if final.any() else day
    open_ = games.status.isin(["scheduled", "live"]) & (gd < day) & (gd >= day - pd.Timedelta(days=TOP_UP_LOOKBACK_DAYS))
    if open_.any():
        start = min(start, gd[open_].min())
    return min(start, day)


def top_up(hist: dict, day, web: nba_web.NbaWeb) -> dict:
    """Add finished games since the last one in the history, and the day's schedule, from www.nba.com."""
    start = top_up_start(hist["games"], day)
    new_g, new_p, new_t, names = [], [], [], []
    for d in pd.date_range(start, pd.Timestamp(day)):
        g = nba_web.parse_day(web.day(d), d)
        if d.date() < pd.Timestamp(day).date():
            for gid in g.game_id[g.status == "final"]:
                p, n, t = nba_web.parse_game(web.game(gid))
                new_p.append(p), new_t.append(t), names.append(n)
        new_g.append(g)
    if not new_g:
        return {}
    g = pd.concat(new_g, ignore_index=True)
    added = {"games": g}
    if new_t:
        t = history.add_team_ratings(pd.concat(new_t, ignore_index=True))
        p = history.add_usage(pd.concat(new_p, ignore_index=True), t)
        added["team_game_stats"], added["player_game_stats"] = t, p
        n = pd.concat(names).drop_duplicates("player_id")
        added["players"] = n[~n.player_id.isin(hist["players"].player_id)]
    for name, df in added.items():
        key = store.TABLES[name].split(",")
        old = hist[name]
        # retype: today's unplayed games have no score, and concat would leave object columns
        hist[name] = store.typed(name, pd.concat([old[~old.set_index(key).index.isin(df.set_index(key).index)], df],
                                                 ignore_index=True))
    log.info("from www.nba.com: %d games (%s to %s), %d box scores", len(g), start.date(), day,
             len(added.get("team_game_stats", [])) // 2)
    return added


def saved_odds(day, hist: dict) -> pd.DataFrame:
    """The backtest's saved odds for a past date, at the decision snapshot."""
    season = hist["games"].loc[pd.to_datetime(hist["games"].game_date) == pd.Timestamp(day), "season"].iloc[0]
    o = pd.read_parquet(config.DATA_DIR / "intermediate" / f"odds_snapshots_{season}.parquet")
    ids = set(hist["games"].game_id[pd.to_datetime(hist["games"].game_date) == pd.Timestamp(day)])
    o = o[o.game_id.isin(ids) & (o.snapshot_kind == "decision")]
    return o


def soon_events(events: pd.DataFrame, window_min: int) -> pd.DataFrame:
    """Events that tip off in the next `window_min` minutes."""
    now = pd.Timestamp.now(tz="UTC")
    start = pd.to_datetime(events.commence_time, utc=True)
    return events[(start > now) & (start <= now + pd.Timedelta(minutes=window_min))]


def live_odds(hist: dict, day, max_credits: int, window_min: int | None = None) -> pd.DataFrame:
    """Game lines for every event and props per event. window_min: props only for the games
    tipping off within that many minutes (the near-tip pull that becomes the closing line)."""
    client = odds_api.OddsApiClient()
    games = hist["games"]
    today = games[pd.to_datetime(games.game_date) == pd.Timestamp(day)]
    events = pd.DataFrame(client.events())
    if events.empty:
        return pd.DataFrame()
    events["commence_time"] = pd.to_datetime(events.commence_time, utc=True)
    ev = odds_api.match_events(events.rename(columns={"id": "event_id"}), today, hist["teams"])
    ev = ev[ev.game_id.notna()]
    if window_min is not None:
        ev = soon_events(ev, window_min)
    cost = odds_api.live_cost(len(ev))
    if cost > max_credits:
        raise SystemExit(f"a full pull costs about {cost} credits, above --max-credits {max_credits}. Stopped.")
    now = pd.Timestamp.now(tz="UTC")
    rows = [odds_api.parse_odds_response(client.live_odds(), snapshot_at=now)]
    for eid in ev.event_id:
        rows.append(odds_api.parse_odds_response([client.live_event_odds(eid, odds_api.PROP_MARKETS)], snapshot_at=now))
    log.info("odds: %d events, about %d credits used, %s left", len(ev), client.used_this_run, client.remaining)
    return pd.concat(rows, ignore_index=True)


def stored_odds(sb: db.Supabase, hist: dict, day) -> pd.DataFrame:
    """The latest stored odds for the day's games, per game and market (no credits used)."""
    games = hist["games"]
    today = games[pd.to_datetime(games.game_date) == pd.Timestamp(day)]
    rows = pd.DataFrame(sb.select("odds_snapshots", ",".join(SNAPSHOT_COLS), game_id=in_list(today.game_id)))
    if rows.empty:
        raise SystemExit(f"no stored odds for {pd.Timestamp(day).date()}: run with --odds api")
    rows["snapshot_at"] = pd.to_datetime(rows.snapshot_at, utc=True)
    # latest pull per game and market: a near-tip pull refreshes props for some games only
    rows = rows[rows.snapshot_at == rows.groupby(["game_id", "market"]).snapshot_at.transform("max")]
    names = {tid: name for name, tid in odds_api.odds_team_names(hist["teams"]).items()}
    home = today.set_index("game_id").home_team_id.map(names)
    log.info("odds: %d stored rows from %s (no credits used)", len(rows), rows.snapshot_at.max())
    return rows.assign(home_team=rows.game_id.map(home), point=pd.to_numeric(rows.point),
                       price_decimal=pd.to_numeric(rows.price_decimal),
                       player_id=pd.to_numeric(rows.player_id).astype(float))


def attach_ids(odds: pd.DataFrame, hist: dict, day) -> pd.DataFrame:
    # a book sometimes lists a closed side at 1.0: not a price (it would read as a sure thing)
    bad = ~(pd.to_numeric(odds.price_decimal, errors="coerce") > 1)
    if bad.any():
        log.info("odds rows with no usable price (dropped): %d, books %s", int(bad.sum()),
                 sorted(odds.bookmaker[bad].unique()))
        odds = odds[~bad]
    games = hist["games"]
    if "game_id" not in odds:
        odds = odds_api.match_events(odds, games[pd.to_datetime(games.game_date) == pd.Timestamp(day)], hist["teams"])
    is_prop = odds.market.str.startswith("player_")
    today = games[pd.to_datetime(games.game_date) == pd.Timestamp(day)]
    pool = live.team_players(games, hist["player_game_stats"], today)[["game_id", "player_id"]]   # no box score yet
    props = odds_api.match_players(odds[is_prop], hist["players"], pool) if is_prop.any() else odds[is_prop]
    odds = pd.concat([odds[~is_prop].assign(player_id=np.nan), props], ignore_index=True)
    unmatched = odds.market.str.startswith("player_") & odds.player_id.isna()
    if unmatched.any():
        log.info("props with no player match (left out): %d rows, e.g. %s", int(unmatched.sum()),
                 odds.player_name_raw[unmatched].drop_duplicates().head(5).tolist())
    return odds[odds.game_id.notna() & ~unmatched]


def outs_from_box(day) -> set:
    """Offline only: who did not dress, from the real box score (the backtest's assumption)."""
    ps = store.local_table("player_game_stats")
    g = store.local_table("games")
    ids = set(g.game_id[pd.to_datetime(g.game_date) == pd.Timestamp(day)])
    dressed = ps[ps.game_id.isin(ids)]
    return {"dressed": set(zip(dressed.team_id, dressed.player_id))}


SNAPSHOT_KEEP_DAYS = 3
SNAPSHOT_COLS = ["event_id", "game_id", "snapshot_at", "bookmaker", "book_updated_at", "market", "outcome",
                 "player_id", "player_name_raw", "point", "price_decimal"]


def in_list(values) -> str:
    return "in.(" + ",".join(str(v) for v in values) + ")"


def settle_pending(sb: db.Supabase, hist: dict) -> int:
    """Grade pending plays whose games are final; then drop odds snapshots of games settled
    more than SNAPSHOT_KEEP_DAYS ago (the database stays inside the free tier)."""
    pending = pd.DataFrame(sb.select("plays", result="eq.pending"))
    games = hist["games"]
    final = games[games.status == "final"]
    # Grade only games whose box score is stored: a near-tip run sees tonight's early games go
    # final before their box scores are fetched (next day), and grading then would void every play.
    graded = final[final.game_id.isin(hist["player_game_stats"].game_id)]
    if len(pending):
        pending = pending[pending.game_id.isin(graded.game_id)]
    if len(pending):
        ids = sorted(pending.game_id.unique())
        snaps = pd.DataFrame(sb.select("odds_snapshots", game_id=in_list(ids)))
        tips = graded.set_index("game_id").tipoff_utc.reindex(ids)
        names = {tid: name for name, tid in odds_api.odds_team_names(hist["teams"]).items()}
        info = graded[graded.game_id.isin(ids)].assign(home_team=lambda d: d.home_team_id.map(names))
        box = hist["player_game_stats"][hist["player_game_stats"].game_id.isin(ids)]
        for row in settle.settle(pending, box, snaps, tips, games=info).itertuples(index=False):
            values = row._asdict()
            sb.update("plays", {k: v for k, v in values.items() if k != "id"}, id=values["id"])
        log.info("settled %d plays from %d games", len(pending), len(ids))
    old = final[pd.to_datetime(final.game_date) < pd.Timestamp.now() - pd.Timedelta(days=SNAPSHOT_KEEP_DAYS)]
    recent_old = old[pd.to_datetime(old.game_date) >= pd.Timestamp.now() - pd.Timedelta(days=SNAPSHOT_KEEP_DAYS + 7)]
    if len(recent_old):
        sb.delete("odds_snapshots", game_id=in_list(sorted(recent_old.game_id)))
    return len(pending)


def injury_report(hist: dict, day, web: nba_web.NbaWeb) -> tuple[set, pd.DataFrame]:
    """Ruled-out players from the latest official report for the day, and rows for injury_reports.
    No report yet: nobody ruled out (logged)."""
    url = injuries.latest_report_url(web, day)
    if url is None:
        log.warning("no injury report listed for %s yet: nobody ruled out", pd.Timestamp(day).date())
        return set(), pd.DataFrame()
    rep = injuries.parse_report(injuries.fetch_pdf(url))
    games = hist["games"]
    today = games[pd.to_datetime(games.game_date) == pd.Timestamp(day)]
    pool = live.team_players(games, hist["player_game_stats"], today)
    m = injuries.match(rep, games, hist["teams"], pool, hist["players"])
    m = m[m.game_id.isin(today.game_id)]
    listed = m[m.status.notna()]
    missing = m[m.status.isna()].team.unique()
    log.info("injury report %s: %d listed, %d ruled out, %d unmatched names, not yet submitted: %s",
             injuries.report_time(url).strftime("%I:%M %p"), len(listed), len(injuries.ruled_out(listed)),
             int(listed.player_id.isna().sum()), ", ".join(missing) or "none")
    rows = listed.assign(report_at=injuries.report_time(url), source="nba_official")[
        ["report_at", "game_id", "team_id", "player_id", "player_name_raw", "status", "reason", "source"]]
    rows = rows[rows.team_id.notna()].astype({"team_id": int})
    rows["player_id"] = rows.player_id.astype("Int64")
    return injuries.ruled_out(listed), rows


def lineup_info(hist: dict, day) -> tuple[set, dict, pd.DataFrame]:
    """From the NBA's daily lineups feed: players listed inactive, confirmed starts
    {(team_id, player_id): 1 or 0}, and starter rows for the lineups table. Feed not out
    yet or unreachable: nothing (logged), the run goes on without it."""
    games = hist["games"]
    today = games[pd.to_datetime(games.game_date) == pd.Timestamp(day)]
    try:
        lu = lineups.parse(lineups.fetch(day))
    except Exception as e:                 # never stop the run for the lineups
        log.warning("lineups feed failed (%s): going on without lineups", e)
        return set(), {}, pd.DataFrame()
    lu = lu[lu.game_id.isin(today.game_id)]
    if lu.empty:
        log.info("lineups: not published yet for %s", pd.Timestamp(day).date())
        return set(), {}, pd.DataFrame()
    starts = lineups.confirmed_starts(lu)
    teams = lu.groupby("team_id").confirmed.all()
    log.info("lineups: %d teams confirmed, %d projected, %d players inactive",
             int(teams.sum()), int((~teams).sum()), int((~lu.active).sum()))
    return lineups.inactive(lu), starts, lineups.table_rows(lu, set(hist["players"].player_id))


def expected_back(hist: dict, day, odds: pd.DataFrame, inj_rows: pd.DataFrame) -> set:
    """{(team_id, player_id)} expected tonight though not seen in the team's last games: a book
    posts a prop for him, or the injury report lists him as Questionable, Probable or Available."""
    games = hist["games"]
    today = games[pd.to_datetime(games.game_date) == pd.Timestamp(day)]
    team_of = live.team_players(games, hist["player_game_stats"], today).set_index(["game_id", "player_id"]).team_id
    keys = set()
    if len(odds) and "player_id" in odds:
        props = odds[odds.market.str.startswith("player_") & odds.player_id.notna()]
        keys |= set(zip(props.game_id, props.player_id.astype(int)))
    if len(inj_rows):
        ok = inj_rows[inj_rows.status.isin(["Questionable", "Probable", "Available"]) & inj_rows.player_id.notna()]
        keys |= set(zip(ok.game_id, ok.player_id.astype(int)))
    extra = {(int(team_of[k]), k[1]) for k in keys if k in team_of.index}
    roster = live.roster_rows(games, hist["player_game_stats"], today)
    new = extra - set(zip(roster.team_id, roster.player_id))
    if new:
        names = hist["players"].set_index("player_id").full_name
        log.info("back from absence, added to the roster: %s", ", ".join(sorted(names.get(p, str(p)) for _, p in new)))
    return extra


def tracked_plays(flagged: pd.DataFrame) -> pd.DataFrame:
    """Flagged props on the priced platforms, one per (game, market, player): the best EV
    across platforms and lines, as the backtest's pick_plays."""
    p = flagged[~flagged.bookmaker.isin(["prizepicks", "underdog"])]
    return p.sort_values("ev", ascending=False).drop_duplicates(["game_id", "market", "player_id"])


def tracked_game_lines(proj: pd.DataFrame) -> pd.DataFrame:
    """Spreads, totals and moneylines for their own section of the Tracker (DECISIONS 78): one
    side per game and market, the best EV on the client's priced platforms by the model's own
    probability, kept at 3% or more. Information only: these are never flagged. The model alone
    is used because the live moneyline probability is the market's (no fitted weight), so the
    combined number would not measure the model there."""
    g = proj[proj.market.isin(publish.GAME_MARKETS) & proj.bookmaker.isin(B.CLIENT_PRICED)].copy()
    g["model_prob"] = g.model_only_prob
    g["ev"] = B.ev(g.model_prob, g.push_prob, g.market_price_decimal)
    g = g[g.ev >= B.EV_THRESHOLD]
    return g.sort_values("ev", ascending=False, kind="stable").drop_duplicates(["game_id", "market"])


def play_rows(plays: pd.DataFrame) -> pd.DataFrame:
    return plays.rename(columns={"market_price_decimal": "price_taken_decimal"})[
        ["game_id", "market", "outcome", "player_id", "point", "bookmaker", "price_taken_decimal",
         "model_prob", "ev"]]


def full_run_today(sb: db.Supabase, day) -> bool:
    runs = sb.select("model_runs", "params", run_kind="eq.live", status="eq.ok",
                     started_at=f"gte.{(pd.Timestamp(day) - pd.Timedelta(hours=12)).isoformat()}Z")
    return any((r.get("params") or {}).get("date") == str(pd.Timestamp(day).date()) and
               (r.get("params") or {}).get("mode", "full") == "full" for r in runs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="US Eastern date (default: today)")
    ap.add_argument("--history", choices=["supabase", "local"], default="supabase")
    ap.add_argument("--odds", choices=["api", "saved", "stored"], default="api",
                    help="api: live pull (credits); saved: backtest odds; stored: the day's last pull in Supabase")
    ap.add_argument("--write", choices=["supabase", "json"], default="supabase")
    ap.add_argument("--sims", type=int, default=10_000)
    ap.add_argument("--max-credits", type=int, default=250, help="stop if a full odds pull would cost more")
    ap.add_argument("--mode", choices=["full", "close"], default="full",
                    help="full: odds for every game; close: props only for games tipping off within "
                         "--window minutes (closing lines), other games from stored odds")
    ap.add_argument("--window", type=int, default=30,
                    help="close mode: minutes ahead of tip-off (db/scheduler.sql checks every 30 minutes)")
    ap.add_argument("--skip-if-done", action="store_true",
                    help="exit if a full run already finished ok today (GitHub's backup schedule)")
    ap.add_argument("--known-lineups", action="store_true",
                    help="offline only: treat players missing from the real box score as out")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    t0 = time.time()
    day = pd.Timestamp(args.date) if args.date else today_et()

    sb = db.Supabase.from_env() if "supabase" in (args.history, args.write) else None
    if args.mode == "close":
        if args.odds != "api" or args.write != "supabase":
            raise SystemExit("--mode close needs --odds api and --write supabase")
        events = pd.DataFrame(odds_api.OddsApiClient().events())   # free
        if events.empty or soon_events(events, args.window).empty:
            print(f"No game tips off in the next {args.window} minutes: nothing to do (no credits used).")
            return 0
    if args.skip_if_done and full_run_today(sb, day):
        print(f"A full run already finished today ({day.date()}): skipped.")
        return 0
    if args.history == "local":
        hist = local_history(day)
        added = {}
    else:
        hist = store.load(sb, config.LIVE_TRAIN_SEASONS + [config.LIVE_SEASON])
        added = top_up(hist, day, nba_web.NbaWeb())

    if args.odds == "stored":
        odds = stored_odds(sb, hist, day)
    else:
        odds = (saved_odds(day, hist) if args.odds == "saved" else
                live_odds(hist, day, args.max_credits, args.window if args.mode == "close" else None))
        odds = attach_ids(odds, hist, day) if len(odds) else odds
        if args.write == "supabase" and len(odds):
            # store the pull before the model runs: a failed run can be rerun with --odds stored
            if added:
                log.info("history added to Supabase: %s", store.upload(sb, added))
                added = {}
            snaps = odds.reindex(columns=SNAPSHOT_COLS).astype({"player_id": "Int64"})
            sb.upsert("odds_snapshots", snaps, ignore_duplicates=True,
                      on_conflict="event_id,snapshot_at,bookmaker,market,outcome,player_name_raw,point")
            log.info("odds snapshots stored: %d rows", len(snaps))
            if args.mode == "close":
                odds = stored_odds(sb, hist, day)   # this pull plus the latest for the other games

    outs, inj_rows = set(), pd.DataFrame()
    if args.history == "supabase":
        outs, inj_rows = injury_report(hist, day, nba_web.NbaWeb())
    if args.known_lineups:
        dressed = outs_from_box(day)["dressed"]
        g = hist["games"][pd.to_datetime(hist["games"].game_date) == pd.Timestamp(day)]
        roster = live.roster_rows(hist["games"], hist["player_game_stats"], g)
        outs = {(t, p) for t, p in zip(roster.team_id, roster.player_id) if (t, p) not in dressed}

    starts, lineup_rows = {}, pd.DataFrame()
    if args.history == "supabase":
        inactive, starts, lineup_rows = lineup_info(hist, day)
        outs |= inactive
    extra = expected_back(hist, day, odds, inj_rows) | {k for k, v in starts.items() if v == 1}
    out = live.project_day(hist, day, odds, outs=outs, extra=extra, starts=starts, n_sims=args.sims)
    if not out:
        print(f"No scheduled games on {day.date()}.")
        return 0
    proj, pp = out["projections"], out["player_projections"]
    flagged = proj[proj.flagged]
    print(f"LIVE {day.date()}: {len(out['today'])} games, {out['lines']} lines, {len(proj):,} priced sides, "
          f"{int(flagged.bookmaker.isin(['prizepicks', 'underdog']).sum())} pick'em at 55%+, "
          f"{int((~flagged.bookmaker.isin(['prizepicks', 'underdog'])).sum())} flagged props, {time.time() - t0:.0f}s")

    if args.write == "json":
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        path = LIVE_DIR / f"{day.date()}.json"
        path.write_text(json.dumps({"projections": db.records(proj), "player_projections": db.records(pp),
                                    "calibration": out["cals"]}, default=str), encoding="utf-8")
        print(f"Wrote {path} (nothing sent to Supabase)")
        return 0

    if added:
        sent = store.upload(sb, added)
        log.info("history added to Supabase: %s", sent)
    settle_pending(sb, hist)
    if len(lineup_rows):
        sb.upsert("lineups", lineup_rows, on_conflict="game_id,team_id,kind,source,as_of,slot", ignore_duplicates=True)
    if len(inj_rows):
        sb.upsert("injury_reports", inj_rows, on_conflict="report_at,game_id,team_id,player_name_raw",
                  ignore_duplicates=True)
    # The Tracker logs the day's decision, as the backtest did: the first full run of the day
    # (11:15 ET, or the backup), one play per game, market and player at the best price on the
    # client's platforms. Later runs refresh the dashboard but log nothing (DECISIONS 68).
    # Game lines are logged at the same moment, for information (tracked_game_lines).
    plays, gl_plays = tracked_plays(flagged), tracked_game_lines(proj)
    if args.mode != "full" or full_run_today(sb, day):
        plays, gl_plays = plays.iloc[:0], gl_plays.iloc[:0]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    run_id = sb.start_run("live", pd.Timestamp.now(tz="UTC"), model_version="v2", code_version=commit or None,
                          params={"sims": args.sims, "date": str(day.date()), "mode": args.mode})
    try:
        sb.upsert("projections", proj.assign(run_id=run_id), on_conflict=db.PROJECTION_KEY)
        sb.upsert("player_projections", pp.assign(run_id=run_id), on_conflict="run_id,game_id,player_id")
        for p in (plays, gl_plays):
            if len(p):
                sb.upsert("plays", play_rows(p), on_conflict=db.PLAY_KEY, ignore_duplicates=True)   # first price stays
        sb.finish_run(run_id, "ok")
    except Exception as e:
        sb.finish_run(run_id, "failed", notes=str(e)[:500])
        raise
    print(f"Written to Supabase: run {run_id}, {len(proj):,} projections, {len(plays)} plays and "
          f"{len(gl_plays)} game lines logged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
