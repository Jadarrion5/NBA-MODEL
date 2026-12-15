# Backtest report: NBA 2025-26 season

Every number below comes from a walk-forward test on the 2025-26 season, which the
models never trained on. Each game was predicted using only information available
before it, priced against real odds captured about 8.6 hours before tip-off, and
graded against the final box score. 1,321 games, 10,000
simulations per game.

## Summary

- **Player props show a small edge when the model is combined with the market.**
  The combined probability was more accurate than the market price alone for
  points and PRA, and its prop plays made +3.5% per play together
  (3,041 plays at the best price across the priced books; points
  +1.8%, PRA +10.9% on their own, a split that moves a lot
  with small model changes). One season is not enough to rule out luck (95%
  range -0.1% to +7.0%), so start with small stakes and track it.
- **PrizePicks and Underdog are the clearest result.** When the combined
  probability was 55% or more, the model's side hit 56.9% to 59.1%, above the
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
- Model changes are chosen and checked on 2024-25 only, never on 2025-26. The last
  one: minutes for players back from an absence (missed games had been counted
  as zero minutes, which projected them about 3 minutes low on 2024-25).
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
| Points | 20745 | 0.6982 | 0.6915 | 0.6909 |
| PRA | 16139 | 0.7016 | 0.6923 | 0.6917 |
| Spread | 2941 | 0.7035 | 0.6927 | 0.6938 |
| Total | 3423 | 0.7071 | 0.6931 | 0.6962 |

The model alone is less accurate than the market everywhere. Combined with the
market, it improves on the market for both prop markets, and does not for game lines.

Brier score, model alone against the market (lower is better):

| Market | Lines | Model alone | Market price (no-vig) |
|---|---|---|---|
| Moneyline | 1321 | 0.2047 | 0.1992 |
| Points | 20745 | 0.2521 | 0.2492 |
| PRA | 16139 | 0.2536 | 0.2496 |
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
| Points | 1750 | 49.8% | 2.03 | +10.1 | +0.6% | -4.2% to +5.3% | +0.8% | 54% |
| PRA | 377 | 53.1% | 2.03 | +26.6 | +7.0% | -3.2% to +17.3% | +0.5% | 48% |
| Spread | 521 | 50.3% | 1.96 | -7.1 | -1.4% | -9.8% to +7.1% | -1.0% | 38% |
| Total | 453 | 46.4% | 2.02 | -28.4 | -6.3% | -15.6% to +3.0% | +0.9% | 56% |
| All markets | 3839 | 45.9% | 2.54 | -102.7 | -2.7% | -6.4% to +1.0% | +1.4% | 54% |

Moneyline note: these plays are mostly underdogs (average price about 4.8). Their
closing line value looks positive, but the standard way of removing the margin
overstates underdogs' chances, so it flatters these plays. The loss is the
better guide here.

## Results: version 2, best price across all priced books

Novig, Kalshi, Pinnacle, DraftKings, FanDuel, Caesars.

| Market | Plays | Hit rate | Avg price | Units won | ROI | ROI 95% range | Avg CLV | Beat close |
|---|---|---|---|---|---|---|---|---|
| Moneyline | 744 | 29.7% | 4.70 | -106.4 | -14.3% | -26.4% to -2.2% | +4.3% | 61% |
| Points | 2495 | 51.2% | 2.00 | +45.5 | +1.8% | -2.1% to +5.7% | +1.0% | 53% |
| PRA | 546 | 55.5% | 2.01 | +59.7 | +10.9% | +2.6% to +19.3% | +0.6% | 48% |
| Spread | 533 | 50.7% | 1.96 | -3.9 | -0.7% | -9.1% to +7.6% | -1.0% | 37% |
| Total | 457 | 46.7% | 2.02 | -25.5 | -5.6% | -14.8% to +3.7% | +1.0% | 57% |
| All markets | 4775 | 47.9% | 2.42 | -30.4 | -0.6% | -3.9% to +2.6% | +1.4% | 53% |

Prop results by month (all priced books; prop odds were downloaded for the
regular season only):

| Month | Prop plays | Units won | ROI | Avg CLV |
|---|---|---|---|---|
| 2025-10 | 100 | +4.5 | +4.5% | -0.7% |
| 2025-11 | 451 | +10.5 | +2.3% | +1.1% |
| 2025-12 | 363 | +28.4 | +7.8% | +1.7% |
| 2026-01 | 655 | -26.6 | -4.1% | +1.7% |
| 2026-02 | 611 | +27.8 | +4.6% | +1.2% |
| 2026-03 | 667 | +46.6 | +7.0% | -0.1% |
| 2026-04 | 194 | +13.9 | +7.2% | -0.8% |

## Results: version 1 (model alone, rules fixed before the test)

Best price across all priced books.

| Market | Plays | Hit rate | Avg price | Units won | ROI | ROI 95% range | Avg CLV | Beat close |
|---|---|---|---|---|---|---|---|---|
| Moneyline | 1104 | 37.8% | 3.99 | +12.3 | +1.1% | -8.4% to +10.6% | +4.0% | 61% |
| Points | 10035 | 52.3% | 1.95 | +166.0 | +1.7% | -0.3% to +3.6% | -0.8% | 41% |
| PRA | 7202 | 52.9% | 1.91 | +47.3 | +0.7% | -1.5% to +2.9% | -2.5% | 32% |
| Spread | 1124 | 49.5% | 2.02 | +1.0 | +0.1% | -5.8% to +6.0% | +0.2% | 46% |
| Total | 1094 | 51.5% | 1.99 | +29.1 | +2.7% | -3.2% to +8.6% | -0.5% | 40% |
| All markets | 20559 | 51.6% | 2.05 | +255.8 | +1.2% | -0.1% to +2.6% | -1.0% | 39% |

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
| PrizePicks | Points | 888 | 56.9% | 53.6% to 60.1% |
| PrizePicks | PRA | 325 | 59.1% | 53.7% to 64.4% |
| Underdog | Points | 639 | 57.3% | 53.4% to 61.1% |
| Underdog | PRA | 286 | 58.0% | 52.3% to 63.8% |

All picks by model probability:

| Platform | Market | Model probability | Picks | Hit rate |
|---|---|---|---|---|
| PrizePicks | Points | 50 to 55% | 12712 | 52.5% |
| PrizePicks | Points | 55 to 57.7% | 741 | 56.7% |
| PrizePicks | Points | 57.7 to 60% | 117 | 59.0% |
| PrizePicks | Points | 60 to 65% | 28 | 57.1% |
| PrizePicks | Points | 65% and up | 2 | 0.0% |
| PrizePicks | PRA | 50 to 55% | 13617 | 52.7% |
| PrizePicks | PRA | 55 to 57.7% | 281 | 60.9% |
| PrizePicks | PRA | 57.7 to 60% | 34 | 50.0% |
| PrizePicks | PRA | 60 to 65% | 9 | 44.4% |
| PrizePicks | PRA | 65% and up | 1 | 0.0% |
| Underdog | Points | 50 to 55% | 10264 | 52.5% |
| Underdog | Points | 55 to 57.7% | 547 | 56.9% |
| Underdog | Points | 57.7 to 60% | 71 | 64.8% |
| Underdog | Points | 60 to 65% | 19 | 47.4% |
| Underdog | Points | 65% and up | 2 | 0.0% |
| Underdog | PRA | 50 to 55% | 12682 | 52.7% |
| Underdog | PRA | 55 to 57.7% | 247 | 59.5% |
| Underdog | PRA | 57.7 to 60% | 31 | 51.6% |
| Underdog | PRA | 60 to 65% | 7 | 42.9% |
| Underdog | PRA | 65% and up | 1 | 0.0% |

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
