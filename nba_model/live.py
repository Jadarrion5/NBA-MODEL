"""Project one day's games for the live dashboard: the same models and pricing as the backtest,
trained on everything finished before the day.

    out = live.project_day(hist, day, odds, outs=set(), params=live.Params.load())

hist: dict of frames (games, teams, players, team_game_stats, player_game_stats) holding every
finished game before `day` and the day's scheduled games. Nothing dated on or after `day`
is used for training (checked).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nba_model import backtest as B
from nba_model import config, features, injuries, minutes, odds_api, pricing, publish, ratings, sim, stats

log = logging.getLogger(__name__)
PARAMS_FILE = Path(__file__).with_name("live_params.json")
ROSTER_LOOKBACK = 10            # team games: a player seen for the team in any of them is on the roster


@dataclass
class Params:
    """Settings fitted offline and shipped with the code (scripts/fit_live_params.py).

    blend: per market [w_model, w_market, bias] for the model + market combination
    (DECISIONS 43). A market without weights uses the market alone, so it is never
    flagged until there is history to fit on.
    """
    blend: dict = field(default_factory=dict)
    fitted_on: str = ""

    @classmethod
    def load(cls, path: Path = PARAMS_FILE) -> "Params":
        if not path.exists():
            log.warning("%s not found: every market uses the market price alone", path.name)
            return cls()
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def blender(self, market: str) -> B.Blend:
        w = self.blend.get(market)
        return B.Blend(*w) if w else B.Blend()


def team_players(games: pd.DataFrame, player_stats: pd.DataFrame, day_games: pd.DataFrame) -> pd.DataFrame:
    """(game_id, player_id, team_id): every player whose latest box score is for a team playing,
    however long ago. Wider than the roster: used to match prop names and report names."""
    ps = player_stats.merge(games[["game_id", "game_date"]], on="game_id")
    last_team = ps.sort_values("game_date").groupby("player_id").team_id.last()
    rows = [(gm.game_id, p, team) for gm in day_games.itertuples()
            for team in (gm.home_team_id, gm.away_team_id) for p in last_team.index[last_team == team]]
    return pd.DataFrame(rows, columns=["game_id", "player_id", "team_id"])


def roster_rows(games: pd.DataFrame, player_stats: pd.DataFrame, day_games: pd.DataFrame,
                extra: set | None = None) -> pd.DataFrame:
    """(game_id, player_id, team_id) for each team playing: players in the team's box scores in
    its last ROSTER_LOOKBACK games this season whose latest box score is for this team, plus
    `extra` {(team_id, player_id)}: players back from a long absence that a prop or the injury
    report shows are expected tonight."""
    g = games[["game_id", "game_date", "season"]]
    ps = player_stats.merge(g, on="game_id")
    last_team = ps.sort_values("game_date").groupby("player_id").team_id.last()
    rows = []
    for gm in day_games.itertuples():
        for team in (gm.home_team_id, gm.away_team_id):
            t = ps[(ps.team_id == team) & (ps.season == gm.season) & (ps.game_date < gm.game_date)]
            recent = t.game_id.drop_duplicates().tail(ROSTER_LOOKBACK) if not t.empty else []
            pids = t[t.game_id.isin(recent)].player_id.unique()
            pids = [p for p in pids if last_team.get(p) == team]
            pids += [p for t2, p in (extra or ()) if t2 == team and p not in pids]
            rows += [(gm.game_id, p, team) for p in pids]
    return pd.DataFrame(rows, columns=["game_id", "player_id", "team_id"])


def report_availability(games: pd.DataFrame, players: pd.DataFrame, bt_games: pd.DataFrame,
                        dec: pd.DataFrame | None, inj: pd.DataFrame) -> pd.DataFrame:
    """(game_id, player_id, team_id) expected to play at decision time, built as the live job
    builds it (DECISIONS 72): per day, rosters from box scores dated before the day only
    (roster_rows), plus players back from an absence (a prop at the decision snapshot, or
    listed Questionable, Probable or Available), minus players the report lists Out or Doubtful.
    Late scratches after the report stay in, as they would live (their props are void)."""
    gdate = games.set_index("game_id").game_date
    pdate = players.game_id.map(gdate)
    props = dec[dec.market.str.startswith("player_") & (dec.player_id >= 0)] if dec is not None else \
        pd.DataFrame(columns=["game_id", "player_id"])
    ok = inj[inj.status.isin(["Questionable", "Probable", "Available"]) & inj.player_id.notna()]
    back = set(zip(props.game_id, props.player_id.astype(int))) | set(zip(ok.game_id, ok.player_id.astype(int)))
    rows = []
    for day, today in bt_games.groupby("game_date"):
        before = players[pdate < day]
        team_of = team_players(games, before, today).set_index(["game_id", "player_id"]).team_id
        extra = {(int(team_of[k]), k[1]) for k in back if k in team_of.index}
        rows.append(roster_rows(games, before, today, extra))
    roster = pd.concat(rows, ignore_index=True)
    out = inj[inj.status.isin(injuries.RULED_OUT) & inj.player_id.notna()]
    ruled = set(zip(out.game_id, out.player_id.astype(int)))
    keep = [(g, p) not in ruled for g, p in zip(roster.game_id, roster.player_id)]
    log.info("report availability: %d roster rows, %d ruled out by the report", len(roster), len(roster) - sum(keep))
    return roster[keep].reset_index(drop=True)


def two_sided_lines(odds: pd.DataFrame) -> pd.DataFrame:
    """Latest two-sided line per (game, book, market, player, line) from odds rows that carry game_id
    (and player_id for props). Main lines only, as in the backtest."""
    lines = B.two_sided(odds)
    latest = lines.groupby(["game_id", "bookmaker", "market"]).snapshot_at.transform("max")
    lines = lines[lines.snapshot_at == latest]
    return B.main_lines(lines)


def project_day(hist: dict, day, odds: pd.DataFrame, outs: set | None = None, extra: set | None = None,
                starts: dict | None = None,
                params: Params | None = None, n_sims: int = sim.N_SIMS,
                train_seasons: list[str] | None = None) -> dict:
    """Projections for the scheduled games on `day`.

    odds: odds rows with game_id (and player_id for props), as from odds_api.parse_odds_response
    plus match_events / match_players. outs: {(team_id, player_id)} ruled out for the day.
    starts: {(team_id, player_id): 1 or 0} for teams with a confirmed starting five; their
    minutes come from the model that knows who starts (DECISIONS 58).
    Returns frames: projections, player_projections, game_means, roster.
    """
    day = pd.Timestamp(day).date()
    params = params or Params.load()
    train_seasons = train_seasons or config.LIVE_TRAIN_SEASONS
    games = hist["games"]
    team, players = hist["team_game_stats"], hist["player_game_stats"]
    gdate = pd.to_datetime(games.set_index("game_id").game_date).dt.date
    # Leakage guard: no result on or after the day may be in the history.
    late = set(players.game_id) | set(team.game_id)
    late = [gid for gid in late if gdate.get(gid, day) >= day]
    if late:
        raise ValueError(f"history holds box scores dated {day} or later, e.g. {late[:3]}")
    today = games[(gdate.reindex(games.game_id).values == day) & (games.status == "scheduled")]
    if today.empty:
        log.info("no scheduled games on %s", day)
        return {}
    season_of = games.set_index("game_id").season
    seasons = sorted(set(train_seasons) | set(today.season))
    games = games[games.season.isin(seasons)]

    # ---- rosters and availability
    roster = roster_rows(games, players, today, extra)
    outs = outs or set()
    avail = roster[[(t, p) not in outs for t, p in zip(roster.team_id, roster.player_id)]]
    log.info("%d games, %d roster players, %d ruled out", len(today), len(roster), len(roster) - len(avail))

    # ---- features (history rows plus today's rows)
    arenas = features.arena_table(hist["teams"])
    tf = features.team_features(games, team, arenas)
    pf_hist = features.player_features(games, players)
    pf_today = features.player_features(games, players, rows=avail)
    miss_hist = features.missing_rotation(games, players)
    miss_today = features.missing_rotation(games, players, available=avail[["game_id", "player_id"]])
    miss_today = miss_today[miss_today.game_id.isin(today.game_id)]

    # ---- games
    _, preds = ratings.walk_forward(games, team)
    miss_all = pd.concat([miss_hist[~miss_hist.game_id.isin(today.game_id)], miss_today])
    gi = sim.game_inputs(preds, games, tf, miss_all)
    gi["season"] = gi.game_id.map(season_of)
    fin = gi.game_id.isin(games.game_id[games.status == "final"])
    gm = sim.GameModel().fit(gi[fin & gi.season.isin(seasons)])
    gt = gi[gi.game_id.isin(today.game_id)].reset_index(drop=True)
    h, a = gm.simulate(gt, n=n_sims, seed=1)
    mu_h, mu_a = gm.means(gt)
    game_means = pd.DataFrame({"game_id": gt.game_id, "exp_home_pts": mu_h, "exp_away_pts": mu_a,
                               "margin_sd": np.sqrt(gm.cov[0, 0] + gm.cov[1, 1] - 2 * gm.cov[0, 1]),
                               "total_sd": np.sqrt(gm.cov[0, 0] + gm.cov[1, 1] + 2 * gm.cov[0, 1])})
    pos = pd.Series(np.arange(len(gt)), index=gt.game_id)

    # ---- players: train on every finished game, then today's rows
    d = stats.add_stat_targets(minutes.build_dataset(games, team, players, tf, pf_hist), players)
    d_today = minutes.build_dataset(games, team, players, tf, pf_today, missing=miss_today)
    seas = d.game_id.map(season_of)
    train = d[seas.isin(seasons)]
    starts = {k: v for k, v in (starts or {}).items() if k in set(zip(avail.team_id, avail.player_id))}
    if starts:
        # teams with a confirmed lineup: starters 1, others 0; other teams keep the base model
        known = {t for t, _ in starts}
        key = list(zip(d_today.team_id, d_today.player_id))
        d_today["starts_tonight"] = [starts.get(k, 0) if k[0] in known else np.nan for k in key]
        log.info("confirmed lineups used for %d teams", len(known))
    mm = (minutes.LineupMinutes() if starts else minutes.MinutesModel()).fit(train)
    sm = stats.StatModel().fit(train)
    d_today["cond"] = mm.predict_if_played(d_today)
    pmeans = pricing.player_means(d_today, mm, sm)

    # ---- odds -> lines -> probabilities
    lines = two_sided_lines(odds[odds.game_id.isin(today.game_id)])
    gl = pricing.price_game_lines(lines[lines.market.isin(pricing.GAME_MARKETS)], h, a, pos)
    pl_lines = lines[lines.market.str.startswith("player_")]
    prop_markets = sorted(pl_lines.market.unique())
    fit_s, chk_s = train_seasons[:-1], train_seasons[-1]
    cals = pricing.prop_calibrators(d, season_of, fit_s, chk_s, prop_markets, n=min(n_sims, 4000)) if prop_markets else {}
    pl = pricing.price_prop_lines(pl_lines, d_today, mm, sm, cals, n=n_sims) if len(pl_lines) else pl_lines.iloc[:0]
    cand = pd.concat([gl, pl], ignore_index=True)

    # ---- model + market (DECISIONS 43)
    cand["model_only_a"] = cand.p_a / (cand.p_a + cand.p_b)
    mf = B.market_fair(cand)
    cand = cand.merge(mf, on=B.KEY, how="left")
    cand["mkt_a"] = cand.mkt_a.fillna(pd.Series(B.fair_prob_a(cand.price_a, cand.price_b), index=cand.index))
    blend = pd.Series(np.nan, index=cand.index)
    for m in cand.market.unique():
        k = cand.market == m
        blend[k] = params.blender(m)(cand.model_only_a[k], cand.mkt_a[k])
    rest = 1 - cand.p_push
    cand["p_a"] = blend * rest
    cand["p_b"] = rest - cand.p_a

    names = {v: k for k, v in odds_api.odds_team_names(hist["teams"]).items()}
    proj = publish.projection_rows(cand, game_means, pmeans, games, names, tested=set(params.blend))
    return {"projections": proj, "player_projections": publish.player_projection_rows(pmeans),
            "game_means": game_means, "roster": roster, "today": today,
            "lines": len(lines), "cals": {m: [c.a, c.b] for m, c in cals.items()}}
