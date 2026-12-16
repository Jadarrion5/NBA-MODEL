"""Fit the live model + market weights (nba_model/live_params.json) from the backtest season.

    python scripts/backtest.py          # writes data/backtest/blend_history_<season>.parquet
    python scripts/fit_live_params.py

One weight set per market, fitted on every line of the backtest season with a known
result (the backtest itself refits month by month on earlier months only). Markets with
fewer than MIN_ROWS lines get no weights, so the live job uses the market price alone
for them and never flags them (DECISIONS 50).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_model import backtest as B, config, live  # noqa: E402

MIN_ROWS = 2000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--season", default=config.BACKTEST_SEASON)
    args = ap.parse_args()
    h = pd.read_parquet(config.BACKTEST_DIR / f"blend_history_{args.season}.parquet").dropna(subset=["mkt_a"])
    blend = {}
    for m, d in h.groupby("market"):
        if len(d) < MIN_ROWS:
            print(f"{m}: {len(d)} lines, below {MIN_ROWS}: market price alone")
            continue
        b = B.Blend().fit(d.p_model_a, d.mkt_a, d.y)
        blend[m] = [round(b.w_model, 4), round(b.w_market, 4), round(b.bias, 4)]
        print(f"{m}: {len(d):,} lines, weights model {b.w_model:.3f}, market {b.w_market:.3f}, bias {b.bias:+.3f}")
    out = {"blend": blend, "fitted_on": f"{args.season} backtest, {len(h):,} lines with results"}
    live.PARAMS_FILE.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {live.PARAMS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
