"""Write web/demo-data.json: one real 2025-26 slate from the backtest, in the shape the
dashboard reads from Supabase, so the page can be previewed without the live database.

    python scripts/make_demo_data.py --date 2026-03-10

The numbers are the backtest's own (prices captured before tip-off, model and
combined probabilities); the tracker shows the backtest's flagged plays up to that
date with their real results. The page labels it as a sample.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import backtest as B, config, odds_api, publish  # noqa: E402

BT, IN = config.BACKTEST_DIR, config.DATA_DIR / "intermediate"


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", default="2026-03-10")
    ap.add_argument("--season", default=config.BACKTEST_SEASON)
    args = ap.parse_args()
    day = pd.Timestamp(args.date).date()

    games = pd.read_parquet(IN / "games.parquet")
    teams = pd.read_parquet(IN / "teams.parquet")
    people = pd.read_parquet(IN / "players.parquet")
    slate = games[games.game_date == day]
    if slate.empty:
        print(f"no games on {day}")
        return 1
    names = {v: k for k, v in odds_api.odds_team_names(teams).items()}
    proj = pd.read_parquet(BT / f"projections_v2_{args.season}.parquet")
    proj = proj[proj.game_id.isin(slate.game_id)].copy()
    proj["model_only_a"] = proj.model_only_a.fillna(proj.p_a / (proj.p_a + proj.p_b))
    rest = 1 - proj.p_push
    proj["p_a"] = proj.blend_a * rest
    proj["p_b"] = rest - proj.p_a
    gm = pd.read_parquet(BT / f"game_means_{args.season}.parquet")
    pm = pd.read_parquet(BT / f"player_means_{args.season}.parquet")
    pm = pm[pm.game_id.isin(slate.game_id)]
    rows = publish.projection_rows(proj, gm, pm, games, names)
    pp = publish.player_projection_rows(pm)

    plays = pd.read_parquet(BT / f"plays_v2_client_platforms_{args.season}.parquet")
    plays = plays[plays.group.str.startswith("props") & (plays.ev >= B.EV_THRESHOLD)]
    # the live flag rule (DECISIONS 75): a price at least as good as the other priced books
    lines = pd.read_parquet(BT / f"projections_v2_{args.season}.parquet")
    ref = pd.Series(np.nan, index=plays.index)
    for side in ("a", "b"):
        best = lines.assign(_ref=B.best_reference_price(lines, side)).drop_duplicates(B.KEY).set_index(B.KEY)._ref
        k = plays.side == side
        ref[k] = best.reindex(pd.MultiIndex.from_frame(plays.loc[k, B.KEY])).values
    plays = plays[ref.isna() | (plays.price >= ref - 1e-9)]
    pdate = plays.game_id.map(games.set_index("game_id").game_date)
    plays = plays[pdate <= day].copy()
    plays["game_date"] = pdate[pdate <= day].astype(str)
    plays = plays.sort_values("game_date", ascending=False)
    track = pd.DataFrame({
        "game_id": plays.game_id, "game_date": plays.game_date, "market": plays.market,
        "outcome": np.where(plays.side == "a", "Over", "Under"), "player_id": plays.player_id.astype(int),
        "point": plays.line, "bookmaker": plays.bookmaker, "price_taken_decimal": plays.price,
        "model_prob": plays.p_win, "ev": plays.ev,
        # the sample day's games are shown as not played yet, so no close or result
        "closing_novig_prob": plays.close_fair.where(pdate[plays.index] != day),
        "clv": plays.clv.where(pdate[plays.index] != day),
        "result": np.where(pdate[plays.index] == day, "pending",
                           plays.result.map({"win": "hit", "loss": "miss", "push": "push", "void": "void"})),
        "profit_units": np.where(pdate[plays.index] == day, np.nan, plays.profit)})

    # game lines, for information (run_live.tracked_game_lines): the model alone at 3% or more
    tips = pd.to_datetime(games.set_index("game_id").tipoff_utc, utc=True)
    gl = lines[lines.market.isin(publish.GAME_MARKETS)]
    gl = B.pick_plays(gl[gl.game_id.map(games.set_index("game_id").game_date) <= day], B.CLIENT_PRICED)
    g = games.set_index("game_id").loc[gl.game_id]
    home, away = g.home_team_id.map(names).values, g.away_team_id.map(names).values
    hs, aws = g.home_score.astype(float).values, g.away_score.astype(float).values
    gl = B.grade(gl, pd.Series(np.where(gl.market == "totals", hs + aws, hs - aws), index=gl.index))
    odds = pd.read_parquet(IN / f"odds_snapshots_{args.season}.parquet")
    close = B.at_snapshot(B.two_sided(odds[odds.market.isin(publish.GAME_MARKETS)]), tips,
                          max_before=pd.Timedelta(minutes=60))
    gl = B.add_clv(gl, close)
    gday, total = g.game_date.values, (gl.market == "totals").values
    shown = gday != day
    a = (gl.side == "a").values
    track_gl = pd.DataFrame({
        "game_id": gl.game_id, "game_date": gday.astype(str), "market": gl.market,
        "home_team_id": g.home_team_id.values, "away_team_id": g.away_team_id.values,
        "outcome": np.where(total, np.where(a, "Over", "Under"), np.where(a, home, away)),
        "point": np.where(gl.market == "h2h", np.nan, np.where((gl.market == "spreads") & ~a, -gl.line, gl.line)),
        "bookmaker": gl.bookmaker, "price_taken_decimal": gl.price, "model_prob": gl.p_win, "ev": gl.ev,
        "closing_novig_prob": gl.close_fair.where(shown), "clv": gl.clv.where(shown),
        "result": np.where(shown, gl.result.map({"win": "hit", "loss": "miss", "push": "push", "void": "void"}), "pending"),
        "profit_units": gl.profit.where(shown)}).sort_values("game_date", ascending=False, kind="stable")

    pids = set(rows.player_id.dropna().astype(int)) | set(pp.player_id) | set(track.player_id)
    data = {
        "sample": f"Sample from the 2025-26 backtest: the {day} slate with real prices captured before tip-off, and the tracker holding every flagged prop of that season up to that day, with the game lines on their own below.",
        "run": {"run_id": 0, "finished_at": f"{day}T16:30:00Z", "data_cutoff": f"{day}T16:00:00Z"},
        "teams": records(teams[["team_id", "abbreviation", "city", "name"]]),
        "games": records(slate[["game_id", "game_date", "tipoff_utc", "home_team_id", "away_team_id"]]
                         .assign(game_date=lambda d: d.game_date.astype(str))),
        "players": records(people[people.player_id.isin(pids)][["player_id", "full_name"]]),
        "projections": records(rows.round(5)),
        "player_projections": records(pp),
        "plays": records(track.round(5)) + records(track_gl.round(5)),
    }
    out = config.WEB_DIR / "demo-data.json"
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out}: {len(slate)} games, {len(rows):,} projection rows, "
          f"{int(rows.flagged.sum())} flagged, {len(track)} tracker plays, {len(track_gl)} game lines, {out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
