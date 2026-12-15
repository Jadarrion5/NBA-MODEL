# Backtest report: NBA 2025-26 season

Every number below comes from a walk-forward test on the 2025-26 season, which the
models never trained on. Each game was predicted using only information available
before it, priced against real odds captured about 8.6 hours before tip-off, and
graded against the final box score. 1,321 games, 10,000
simulations per game.

## Summary

- **Player props show a small edge when the model is combined with the market.**
  The combined probability was more accurate than the market price alone for
  points and PRA, and its prop plays made +2.9% (points) and +6.5% (PRA) per
  play across the priced books. One season is not enough to rule out luck (the
  95% ranges below still touch zero), so start with small stakes and track it.
- **PrizePicks and Underdog are the clearest result.** When the combined
  probability was 55% or more, the model's side hit about 56 to 59%, above the
  54.2% break-even of flex entries. Much of this comes from catching their fixed
  line after the sharp books have moved, so it depends on fresh odds data.
- **Game lines (moneyline, spread, total) show no edge.** The market price is
  more accurate than the model, combined or not, and those plays lost money. The
  dashboard will show game-line numbers as information, not as plays.
- **Closing line value** (whether the price moved your way before tip-off) is
  shown for every group. It is the fastest early check of whether an edge is real.

## How the test was run

- Training: 2021-22 to 2024-25. Tested on 2025-26, held out.
- Team ratings were refitted every day using only earlier games. Player models
  were trained once on the training seasons and not updated during 2025-26
  (the live system retrains weekly, so live accuracy should be slightly better).
- Prices: the snapshot around 11:00 ET (or 3 hours before the first tip-off)
  is the price taken. Closing price: the last snapshot before tip-off.
- A play: expected value of at least 3% at the best price on the
  chosen platforms, 1 unit each. Pushes return the stake. Props for players who
  did not play are void.
- Injuries: the official injury report archive was not used. Players who were
  inactive for a game (not in the box score) are treated as out, which assumes
  the late injury news was known at decision time.
- Two versions are shown. Version 1 was the rule set fixed before the test.
  After it showed the model alone overstated its edge, version 2 combined the
  model with the market price, with the weights learned month by month from
  earlier months only. Both are reported so nothing is hidden.

## Accuracy: model, market and combined

Log loss at the market's main line (lower is better). The market price is the
no-vig probability, from Pinnacle where available.

| Market | Lines | Model alone | Market price (no-vig) | Model + market |
|---|---|---|---|---|
| Moneyline | 1321 | 0.5954 | 0.5810 | 0.5870 |
| Points | 20745 | 0.6999 | 0.6915 | 0.6909 |
| PRA | 16139 | 0.7031 | 0.6923 | 0.6916 |
| Spread | 2941 | 0.7035 | 0.6927 | 0.6938 |
| Total | 3423 | 0.7071 | 0.6931 | 0.6962 |

The model alone is less accurate than the market everywhere. Combined with the
market, it improves on the market for both prop markets, and does not for game lines.

Brier score, model alone against the market (lower is better):

| Market | Lines | Model alone | Market price (no-vig) |
|---|---|---|---|
| Moneyline | 1321 | 0.2047 | 0.1992 |
| Points | 20745 | 0.2528 | 0.2492 |
| PRA | 16139 | 0.2541 | 0.2496 |
| Spread | 2941 | 0.2548 | 0.2497 |
| Total | 3423 | 0.2564 | 0.2499 |

Moneyline calibration (model alone): when the model gave the home team a given
chance, how often the home team won.

| Model said home wins | Games | Model average | Home actually won |
|---|---|---|---|
| (0, 0.2] | 52 | 15.2% | 11.5% |
| (0.2, 0.35] | 189 | 28.4% | 24.3% |
| (0.35, 0.45] | 203 | 40.1% | 42.9% |
| (0.45, 0.55] | 223 | 50.3% | 50.7% |
| (0.55, 0.65] | 225 | 60.2% | 63.6% |
| (0.65, 0.8] | 296 | 72.0% | 75.3% |
| (0.8, 1.0] | 133 | 85.6% | 86.5% |

## Results: version 2 (model + market), your platforms

Novig and Kalshi (Courtside is not in the historical odds data; Kalshi has no
player props in it).

| Market | Plays | Hit rate | Avg price | Units won | ROI | ROI 95% range | Avg CLV | Beat close |
|---|---|---|---|---|---|---|---|---|
| Moneyline | 738 | 29.8% | 4.72 | -103.9 | -14.1% | -26.3% to -1.9% | +4.3% | 61% |
| Points | 1769 | 50.5% | 2.03 | +31.9 | +1.8% | -2.9% to +6.5% | +0.8% | 53% |
| PRA | 465 | 51.2% | 2.01 | +10.5 | +2.3% | -6.9% to +11.4% | -0.6% | 43% |
| Spread | 521 | 50.3% | 1.96 | -7.1 | -1.4% | -9.8% to +7.1% | -1.0% | 38% |
| Total | 453 | 46.4% | 2.02 | -28.4 | -6.3% | -15.6% to +3.0% | +0.9% | 56% |
| All markets | 3946 | 46.2% | 2.52 | -97.0 | -2.5% | -6.1% to +1.2% | +1.2% | 52% |

Moneyline note: these plays are mostly underdogs (average price about 4.8). Their
closing line value looks positive, but the standard way of removing the margin
overstates underdogs' chances, so it flatters these plays. The loss is the
better guide here.

## Results: version 2, best price across all priced books

Novig, Kalshi, Pinnacle, DraftKings, FanDuel, Caesars.

| Market | Plays | Hit rate | Avg price | Units won | ROI | ROI 95% range | Avg CLV | Beat close |
|---|---|---|---|---|---|---|---|---|
| Moneyline | 744 | 29.7% | 4.70 | -106.4 | -14.3% | -26.4% to -2.2% | +4.3% | 61% |
| Points | 2495 | 51.8% | 2.00 | +73.6 | +2.9% | -1.0% to +6.9% | +0.9% | 52% |
| PRA | 666 | 53.8% | 1.99 | +43.2 | +6.5% | -1.0% to +14.0% | -0.0% | 44% |
| Spread | 533 | 50.7% | 1.96 | -3.9 | -0.7% | -9.1% to +7.6% | -1.0% | 37% |
| Total | 457 | 46.7% | 2.02 | -25.5 | -5.6% | -14.8% to +3.7% | +1.0% | 57% |
| All markets | 4895 | 48.1% | 2.41 | -18.9 | -0.4% | -3.6% to +2.8% | +1.2% | 52% |

Prop results by month (all priced books; prop odds were downloaded for the
regular season only):

| Month | Prop plays | Units won | ROI | Avg CLV |
|---|---|---|---|---|
| 2025-10 | 100 | +4.5 | +4.5% | -0.7% |
| 2025-11 | 459 | +4.3 | +0.9% | +1.1% |
| 2025-12 | 389 | +36.4 | +9.4% | +2.0% |
| 2026-01 | 688 | -17.1 | -2.5% | +1.5% |
| 2026-02 | 627 | +31.4 | +5.0% | +0.5% |
| 2026-03 | 702 | +40.2 | +5.7% | -0.4% |
| 2026-04 | 196 | +17.1 | +8.7% | -1.1% |

## Results: version 1 (model alone, rules fixed before the test)

Best price across all priced books.

| Market | Plays | Hit rate | Avg price | Units won | ROI | ROI 95% range | Avg CLV | Beat close |
|---|---|---|---|---|---|---|---|---|
| Moneyline | 1104 | 37.8% | 3.99 | +12.3 | +1.1% | -8.4% to +10.6% | +4.0% | 61% |
| Points | 10145 | 52.2% | 1.95 | +152.7 | +1.5% | -0.4% to +3.4% | -0.9% | 41% |
| PRA | 7314 | 53.2% | 1.91 | +81.9 | +1.1% | -1.1% to +3.3% | -2.6% | 31% |
| Spread | 1124 | 49.5% | 2.02 | +1.0 | +0.1% | -5.8% to +6.0% | +0.2% | 46% |
| Total | 1094 | 51.5% | 1.99 | +29.1 | +2.7% | -3.2% to +8.6% | -0.5% | 40% |
| All markets | 20781 | 51.6% | 2.05 | +277.0 | +1.3% | -0.0% to +2.7% | -1.1% | 39% |

The model alone made a small profit (+1.2% per play) on many more plays, but
its closing line value was negative and it claimed edges of 14% and more on
average, far above what it delivered. That gap is why version 2 combines it with
the market: fewer plays, each with a realistic edge estimate.

## PrizePicks and Underdog

These apps do not price each pick, so the test shows how often the model's side
hit at their standard line, by how confident the model was (version 2). Typical
break-even rates: about 54.2% for 5 and 6-pick flex entries and 57.7% for a
2-pick power entry (check the current payouts in each app).

Picks where the model gave its side 55% or more:

| Platform | Market | Picks at 55%+ | Hit rate | 95% range |
|---|---|---|---|---|
| PrizePicks | Points | 886 | 56.2% | 52.9% to 59.5% |
| PrizePicks | PRA | 443 | 58.2% | 53.6% to 62.8% |
| Underdog | Points | 642 | 57.0% | 53.2% to 60.8% |
| Underdog | PRA | 388 | 59.3% | 54.4% to 64.2% |

All picks by model probability:

| Platform | Market | Model probability | Picks | Hit rate |
|---|---|---|---|---|
| PrizePicks | Points | 50 to 55% | 12714 | 52.5% |
| PrizePicks | Points | 55 to 57.7% | 726 | 57.2% |
| PrizePicks | Points | 57.7 to 60% | 116 | 53.4% |
| PrizePicks | Points | 60 to 65% | 39 | 53.8% |
| PrizePicks | Points | 65% and up | 5 | 0.0% |
| PrizePicks | PRA | 50 to 55% | 13525 | 52.4% |
| PrizePicks | PRA | 55 to 57.7% | 363 | 58.7% |
| PrizePicks | PRA | 57.7 to 60% | 57 | 64.9% |
| PrizePicks | PRA | 60 to 65% | 19 | 42.1% |
| PrizePicks | PRA | 65% and up | 4 | 0.0% |
| Underdog | Points | 50 to 55% | 10261 | 52.5% |
| Underdog | Points | 55 to 57.7% | 538 | 57.2% |
| Underdog | Points | 57.7 to 60% | 70 | 58.6% |
| Underdog | Points | 60 to 65% | 32 | 53.1% |
| Underdog | Points | 65% and up | 2 | 0.0% |
| Underdog | PRA | 50 to 55% | 12580 | 52.4% |
| Underdog | PRA | 55 to 57.7% | 311 | 58.8% |
| Underdog | PRA | 57.7 to 60% | 52 | 71.2% |
| Underdog | PRA | 60 to 65% | 21 | 47.6% |
| Underdog | PRA | 65% and up | 4 | 0.0% |

## What this means for using the model

1. Focus on player props, and on PrizePicks and Underdog picks at 55% or more.
   Use the combined probability, not the model alone.
2. Treat game-line numbers as information only for now.
3. Track closing line value from day one. If props keep beating the close, the
   edge is real; if not, the dashboard will show it quickly.
4. Points and PRA were tested here. The other prop markets use the same model,
   but have not been backtested against real prices.

ROI ranges are approximate 95% ranges from the spread of results. A range that
includes zero means the season alone cannot rule out luck.
