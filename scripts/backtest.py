"""Walk-forward backtest on the held-out season (default 2025-26). Rules: DECISIONS 41.

    python scripts/backtest.py                 # 10,000 sims per game
    python scripts/backtest.py --sims 2000     # quicker run while developing

Writes to data/backtest/: plays (client platforms and all priced books), the
model-vs-market comparison and the DFS pick table, and prints the summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import backtest as B  # noqa: E402
from nba_model import config, features, minutes, odds_api, ratings, sim, stats  # noqa: E402

IN_DIR = config.DATA_DIR / "intermediate"
OUT_DIR = config.BACKTEST_DIR
log = logging.getLogger("backtest")
GAME_MARKETS = ["h2h", "spreads", "totals"]
CHUNK = 1500                      # player-games simulated at once (memory)


def load(season: str):
    games = pd.read_parquet(IN_DIR / "games.parquet")
    keep = config.TRAIN_SEASONS + [season]
    games = games[games.season.isin(keep)]                      # nothing after the backtest season
    ids = set(games.game_id)
    def t(name):
        df = pd.read_parquet(IN_DIR / f"{name}.parquet")
        return df[df.game_id.isin(ids)]
    return (games, t("team_game_stats"), t("player_game_stats"), t("team_features"),
            t("player_features"), pd.read_parquet(IN_DIR / "players.parquet"))


def prop_calibrators(d: pd.DataFrame, season_of: pd.Series, markets: list[str], n: int) -> dict:
    """Per market, fitted on the last training season with models trained on the earlier ones."""
    fit_s, chk_s = config.TRAIN_SEASONS[:-1], config.TRAIN_SEASONS[-1]
    seas = d.game_id.map(season_of)
    mm = minutes.MinutesModel().fit(d[seas.isin(fit_s)])
    sm = stats.StatModel().fit(d[seas.isin(fit_s)])
    full = d[seas == chk_s].copy()
    full["cond"] = mm.predict_if_played(full)
    c = full[(full.minutes > 0) & (full.l10_min_avg >= 15)].reset_index(drop=True)
    rates = pd.DataFrame({s: sm.rate(c, s) for s in stats.STATS})
    draws = sim.simulate_props(rates, c.cond.values, mm.sd(c.cond).values, sm.k, n=n, seed=11)
    cals = {}
    for m in markets:
        parts = sim.COMBOS[m]
        base = sum(c[f"l10_{s}_per36"].fillna(c[f"season_{s}_per36"]).fillna(0) for s in parts) / 36 * c.l10_min_avg
        line = np.floor(base.values) + 0.5
        p = sim.prop_probs(draws, np.arange(len(c)), m, line)[:, 0]
        cals[m] = sim.Calibrator().fit(p, (sum(c[s] for s in parts).values > line).astype(float))
    return cals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", default=config.BACKTEST_SEASON)
    ap.add_argument("--sims", type=int, default=sim.N_SIMS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    games, team, players, tf, pf, people = load(args.season)
    season_of = games.set_index("game_id").season
    bt_games = games[(games.season == args.season) & (games.status == "final")]
    tips = pd.to_datetime(bt_games.set_index("game_id").tipoff_utc, utc=True)

    # ---- odds: two-sided lines at the decision and closing snapshots
    odds = pd.read_parquet(IN_DIR / f"odds_snapshots_{args.season}.parquet")
    odds = odds[odds.game_id.isin(bt_games.game_id)]
    is_prop = odds.market.str.startswith("player_")
    props = odds_api.match_players(odds[is_prop], people, players[["game_id", "player_id"]])
    odds = pd.concat([odds[~is_prop].assign(player_id=np.nan), props], ignore_index=True)
    log.info("odds rows %d (props matched to a player: %.1f%%)", len(odds), 100 * props.player_id.notna().mean())
    odds = odds[~(odds.market.str.startswith("player_") & odds.player_id.isna())]   # unmatched props are void
    lines = B.two_sided(odds)
    dec_times = odds[odds.snapshot_kind == "decision"][["game_id", "snapshot_at"]].drop_duplicates()
    dec = B.main_lines(B.at_snapshot(lines, tips, dec_times))
    close = B.at_snapshot(lines, tips, max_before=pd.Timedelta(minutes=60))
    log.info("decision lines %d, closing lines %d", len(dec), len(close))

    # ---- games: ratings each day on earlier games, second stage trained on training seasons
    _, preds = ratings.walk_forward(games, team)
    miss = features.missing_rotation(games, players)
    gi = sim.game_inputs(preds, games, tf, miss)
    gi["season"] = gi.game_id.map(season_of)
    gm = sim.GameModel().fit(gi[gi.season.isin(config.TRAIN_SEASONS[1:])])
    gb = gi[gi.game_id.isin(bt_games.game_id)].reset_index(drop=True)
    h, a = gm.simulate(gb, n=args.sims, seed=1)
    mu_h, mu_a = gm.means(gb)
    pd.DataFrame({"game_id": gb.game_id, "exp_home_pts": mu_h, "exp_away_pts": mu_a,
                  "margin_sd": np.sqrt(gm.cov[0, 0] + gm.cov[1, 1] - 2 * gm.cov[0, 1]),
                  "total_sd": np.sqrt(gm.cov[0, 0] + gm.cov[1, 1] + 2 * gm.cov[0, 1])}
                 ).to_parquet(OUT_DIR / f"game_means_{args.season}.parquet", index=False)
    pos = pd.Series(np.arange(len(gb)), index=gb.game_id)
    log.info("games simulated: %d x %d (%.0fs)", len(gb), args.sims, time.time() - t0)

    gl = dec[dec.market.isin(GAME_MARKETS)].copy()
    gl = gl[gl.game_id.isin(pos.index)]
    i = pos[gl.game_id].values
    margin, total = h[i] - a[i], h[i] + a[i]
    line = gl.line.values[:, None]
    x = np.where((gl.market == "totals").values[:, None], total - line, margin + line)
    p_a = (x > 0).mean(1)
    p_push = (x == 0).mean(1)
    is_ml = (gl.market == "h2h").values
    p_a = np.where(is_ml, p_a + 0.5 * p_push, p_a)              # overtime decides a tied margin
    p_push = np.where(is_ml, 0.0, p_push)
    gl["p_a"], gl["p_push"], gl["p_b"] = p_a, p_push, 1 - p_a - p_push
    del h, a, margin, total, x

    # ---- props: minutes and stats trained on training seasons, frozen for the season
    d = stats.add_stat_targets(minutes.build_dataset(games, team, players, tf, pf), players)
    seas = d.game_id.map(season_of)
    prop_markets = sorted(dec.market[dec.market.str.startswith("player_")].unique())
    cals = prop_calibrators(d, season_of, prop_markets, n=min(args.sims, 4000))
    log.info("prop calibration: %s", {m: (round(c.a, 3), round(c.b, 3)) for m, c in cals.items()})
    train = d[seas.isin(config.TRAIN_SEASONS)]
    mm, sm = minutes.MinutesModel().fit(train), stats.StatModel().fit(train)
    full = d[seas == args.season].copy()
    full["cond"] = mm.predict_if_played(full)                   # team scaling on the full roster
    full["p_play"] = mm.p_play(full)
    full["min_sd"] = mm.sd(full.cond)
    pmeans = full[["game_id", "player_id", "team_id", "cond", "min_sd", "p_play"]].copy()
    for s_ in stats.STATS:
        pmeans[f"{s_}_mean"] = sm.rate(full, s_) * full.cond
    pmeans.to_parquet(OUT_DIR / f"player_means_{args.season}.parquet", index=False)
    pl = dec[dec.market.str.startswith("player_")].copy()
    pl = pl.merge(full[["game_id", "player_id"]].assign(_row=np.arange(len(full))),
                  on=["game_id", "player_id"], how="left")
    pl = pl[pl._row.notna()]                                     # not in the box score: inactive, void
    need = np.sort(pl._row.unique().astype(int))
    rows = full.iloc[need]
    p3 = np.zeros((len(pl), 3))
    for start in range(0, len(need), CHUNK):
        part = rows.iloc[start:start + CHUNK]
        rates = pd.DataFrame({s: sm.rate(part, s) for s in stats.STATS})
        draws = sim.simulate_props(rates, part.cond.values, mm.sd(part.cond).values, sm.k,
                                   n=args.sims, seed=100 + start)
        local = pd.Series(np.arange(len(part)), index=need[start:start + CHUNK])
        sel = pl._row.astype(int).isin(local.index).values
        for m in prop_markets:
            s2 = sel & (pl.market == m).values
            if s2.any():
                raw = sim.prop_probs(draws, local[pl._row[s2].astype(int)].values, m, pl.line.values[s2])
                p3[s2] = sim.calibrate_lines(raw, cals[m])
    pl["p_a"], pl["p_push"], pl["p_b"] = p3[:, 0], p3[:, 1], p3[:, 2]
    pl = pl.drop(columns="_row")
    log.info("props priced: %d lines for %d player-games (%.0fs)", len(pl), len(need), time.time() - t0)

    cand = pd.concat([gl, pl], ignore_index=True)

    # ---- outcomes for grading
    res = bt_games.set_index("game_id")
    pstats = players.set_index(["game_id", "player_id"])

    def outcome(p: pd.DataFrame) -> pd.Series:
        v = pd.Series(np.nan, index=p.index)
        gm_ = p.market.isin(GAME_MARKETS)
        hs, as_ = res.home_score.reindex(p.game_id[gm_]).values, res.away_score.reindex(p.game_id[gm_]).values
        v[gm_] = np.where(p.market[gm_] == "totals", hs + as_, hs - as_)
        pr = ~gm_
        if pr.any():
            key = list(zip(p.game_id[pr], p.player_id[pr].astype(int)))
            box = pstats.reindex(key)
            played = box.minutes.fillna(0).values > 0
            for m in p.market[pr].unique():
                mm_ = (p.market[pr] == m).values
                val = sum(box[s].values for s in sim.COMBOS[m]).astype(float)
                val[~played] = np.nan
                v.loc[p.index[pr][mm_]] = val[mm_]
        return v

    out = {}
    for name, books in [("client_platforms", B.CLIENT_PRICED), ("all_priced_books", B.PRICED_BOOKS)]:
        plays = B.pick_plays(cand, books, threshold=0.0)
        plays = B.add_clv(B.grade(plays, outcome(plays)), close)
        plays["group"] = np.where(plays.market.isin(GAME_MARKETS), plays.market, "props:" + plays.market)
        plays.to_parquet(OUT_DIR / f"plays_{name}_{args.season}.parquet", index=False)
        out[name] = plays

    # ---- model against the market: closing-free comparison at the decision snapshot
    ref = cand[cand.bookmaker.isin(B.PRICED_BOOKS)].copy()
    ref["fair_a"] = B.fair_prob_a(ref.price_a, ref.price_b)
    ref = ref.assign(_sharp=(ref.bookmaker == B.SHARP)).sort_values("_sharp", ascending=False)
    ref = ref.drop_duplicates(["game_id", "market", "player_id", "line"])
    ref = ref.assign(side="a", price=ref.price_a)
    v = outcome(ref)
    score = np.where(ref.market.isin(["h2h", "spreads"]), v + ref.line, v - ref.line)
    ok = ~np.isnan(score) & (score != 0)
    ref, y = ref[ok], (score[ok] > 0).astype(float)
    p_model = ref.p_a / (ref.p_a + ref.p_b)
    ll = lambda p, yy: float(-(yy * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - yy) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6))).mean())  # noqa: E731
    cmp_rows = []
    for m in sorted(ref.market.unique()):
        k = (ref.market == m).values
        cmp_rows.append({"market": m, "lines": int(k.sum()),
                         "model_log_loss": ll(p_model[k].values, y[k]), "market_log_loss": ll(ref.fair_a[k].values, y[k]),
                         "model_brier": float(((p_model[k] - y[k]) ** 2).mean()),
                         "market_brier": float(((ref.fair_a[k] - y[k]) ** 2).mean())})
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(OUT_DIR / f"model_vs_market_{args.season}.csv", index=False)
    calib = pd.DataFrame({"p": p_model.values, "y": y, "market": ref.market.values})
    calib["bucket"] = pd.cut(calib.p, [0, .2, .35, .45, .55, .65, .8, 1], include_lowest=True)
    calib_tab = calib.groupby(["market", "bucket"], observed=True).agg(n=("y", "size"), model_p=("p", "mean"),
                                                                        actual=("y", "mean")).reset_index()
    calib_tab.to_csv(OUT_DIR / f"calibration_{args.season}.csv", index=False)

    # ---- PrizePicks and Underdog: hit rate of the model's side at their standard line
    def dfs_table(c: pd.DataFrame) -> pd.DataFrame:
        dfs = c[c.bookmaker.isin(B.DFS_BOOKS)].copy()
        dfs["side"] = np.where(dfs.p_a >= dfs.p_b, "a", "b")
        dfs["p_side"] = np.maximum(dfs.p_a, dfs.p_b)
        dfs["price"] = 1.0
        dfs = B.grade(dfs, outcome(dfs))
        dfs = dfs[dfs.result != "void"]
        dfs["bucket"] = pd.cut(dfs.p_side, [0.5, 0.55, 0.5774, 0.6, 0.65, 1.0], include_lowest=True)
        return dfs.groupby(["bookmaker", "market", "bucket"], observed=True).agg(
            picks=("result", "size"), model_p=("p_side", "mean"),
            hit_rate=("result", lambda r: (r == "win").sum() / max(((r == "win") | (r == "loss")).sum(), 1))
        ).reset_index()

    dfs_tab = dfs_table(cand)
    dfs_tab.to_csv(OUT_DIR / f"dfs_picks_{args.season}.csv", index=False)

    # ---- Version 2 (DECISIONS 43, decided after the first run): the model combined with the
    # market. Weights per market are refitted each month on earlier months of the season only;
    # the first month uses the market alone. Shown next to version 1, not instead of it.
    gdate = pd.to_datetime(bt_games.set_index("game_id").game_date)
    mf = B.market_fair(cand)
    hist = ref[B.KEY].copy().reset_index(drop=True).merge(mf, on=B.KEY, how="left")
    hist["p_model_a"], hist["y"] = p_model.values, y
    hist["month"] = hist.game_id.map(gdate).dt.to_period("M")
    c2 = cand.merge(mf, on=B.KEY, how="left")
    c2["mkt_a"] = c2.mkt_a.fillna(pd.Series(B.fair_prob_a(c2.price_a, c2.price_b), index=c2.index))
    c2["month"] = c2.game_id.map(gdate).dt.to_period("M")
    pm = c2.p_a / (c2.p_a + c2.p_b)
    blend_p = pd.Series(np.nan, index=c2.index)
    hist["p_blend"] = np.nan
    weights = []
    for mkt in sorted(c2.market.unique()):
        for mo in sorted(c2.month.unique()):
            past = hist[(hist.market == mkt) & (hist.month < mo)].dropna(subset=["mkt_a"])
            bl = B.Blend().fit(past.p_model_a, past.mkt_a, past.y) if len(past) >= 200 else B.Blend()
            k = (c2.market == mkt) & (c2.month == mo)
            blend_p[k] = bl(pm[k], c2.mkt_a[k])
            kh = (hist.market == mkt) & (hist.month == mo)
            hist.loc[kh, "p_blend"] = bl(hist.p_model_a[kh], hist.mkt_a[kh])
            weights.append({"market": mkt, "month": str(mo), "fit_rows": len(past),
                            "w_model": bl.w_model, "w_market": bl.w_market, "bias": bl.bias})
    weights = pd.DataFrame(weights)
    weights.to_csv(OUT_DIR / f"blend_weights_{args.season}.csv", index=False)
    c2["model_only_a"] = pm
    c2["blend_a"] = blend_p
    c2.drop(columns=["month"]).to_parquet(OUT_DIR / f"projections_v2_{args.season}.parquet", index=False)
    rest = 1 - c2.p_push
    c2["p_a"] = blend_p * rest
    c2["p_b"] = rest - c2.p_a
    out2 = {}
    for name, books in [("client_platforms", B.CLIENT_PRICED), ("all_priced_books", B.PRICED_BOOKS)]:
        plays = B.pick_plays(c2.drop(columns=["mkt_a", "month", "model_only_a", "blend_a"]), books, threshold=0.0)
        plays = B.add_clv(B.grade(plays, outcome(plays)), close)
        plays["group"] = np.where(plays.market.isin(GAME_MARKETS), plays.market, "props:" + plays.market)
        plays.to_parquet(OUT_DIR / f"plays_v2_{name}_{args.season}.parquet", index=False)
        out2[name] = plays
    h2 = hist.dropna(subset=["mkt_a", "p_blend"])
    cmp2 = []
    for m in sorted(h2.market.unique()):
        k = h2.market == m
        cmp2.append({"market": m, "lines": int(k.sum()), "model": ll(h2.p_model_a[k].values, h2.y[k].values),
                     "market_price": ll(h2.mkt_a[k].values, h2.y[k].values),
                     "model_plus_market": ll(h2.p_blend[k].values, h2.y[k].values)})
    cmp2 = pd.DataFrame(cmp2)
    cmp2.to_csv(OUT_DIR / f"log_loss_v2_{args.season}.csv", index=False)
    dfs_tab2 = dfs_table(c2)
    dfs_tab2.to_csv(OUT_DIR / f"dfs_picks_v2_{args.season}.csv", index=False)

    # ---- print
    pd.set_option("display.width", 200)
    print(f"\nBACKTEST {args.season}: {len(bt_games)} games, {args.sims} sims, {time.time() - t0:.0f}s")
    def show(label, results):
        for name, plays in results.items():
            print(f"\n== {label} / {name}: plays at EV >= {B.EV_THRESHOLD:.0%} (1 unit each)")
            main = plays[plays.ev >= B.EV_THRESHOLD]
            tab = B.summarize(main, ["group"])
            tot = B.summarize(main.assign(all="ALL"), ["all"]).rename(columns={"all": "group"})
            print(pd.concat([tab, tot]).round(3).to_string(index=False))
            sens = []
            for thr in [0.0, 0.02, 0.04, 0.06, 0.08]:
                s_ = B.summarize(plays[plays.ev >= thr].assign(all="ALL"), ["all"])
                if len(s_):
                    sens.append({"ev_threshold": thr, **s_.drop(columns="all").iloc[0].to_dict()})
            print("EV threshold sensitivity:")
            print(pd.DataFrame(sens)[["ev_threshold", "plays", "hit_rate", "roi", "avg_clv", "beat_close"]]
                  .round(3).to_string(index=False))

    show("VERSION 1 (model alone, rules fixed before the run)", out)
    show("VERSION 2 (model + market, monthly walk-forward)", out2)
    print("\n== Log loss at market lines, walk-forward (lower is better)")
    print(cmp2.round(4).to_string(index=False))
    print("\n== Blend weights by month (model, market)")
    print(weights.round(3).to_string(index=False))
    print("\n== PrizePicks / Underdog, version 2")
    print(dfs_tab2.round(3).to_string(index=False))
    print("\n== Model against the market (no-vig, Pinnacle where it has the line), lower is better")
    print(cmp_df.round(4).to_string(index=False))
    print("\n== Calibration of the model at market lines")
    print(calib_tab.round(3).to_string(index=False))
    print("\n== PrizePicks / Underdog: model side at the standard line")
    print(dfs_tab.round(3).to_string(index=False))
    meta = {"season": args.season, "sims": args.sims, "games": int(len(bt_games)),
            "second_stage_margin": dict(zip(["const"] + sim.ADJ_INPUTS, map(float, gm.coef_margin))),
            "prop_calibration": {m: [c.a, c.b] for m, c in cals.items()}, "runtime_s": round(time.time() - t0)}
    (OUT_DIR / f"meta_{args.season}.json").write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
