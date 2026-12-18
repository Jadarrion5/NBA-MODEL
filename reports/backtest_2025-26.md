# Backtest report: NBA 2025-26 season

Every number below comes from a walk-forward test on the 2025-26 season, which the
models never trained on. Each game was predicted using only information available
before it, including who was ruled out on the official injury report at that time,
priced against real odds captured about 8.6 hours before tip-off, and graded
against the final box score. 1,321 games, 10,000
simulations per game.

## Summary

- **With the injury report as it stood at decision time, player props show no
  clear edge.** Prop plays made -0.2% per play (2,357 plays at the
  best price across the priced books; points -0.7%, PRA
  +2.3%), 95% range -4.3% to +3.8%. Average closing line value
  -0.21%, beat the close 49%. The combined probability is about as accurate
  as the market price, not clearly better.
- **The first version of this report was too optimistic.** It treated players
  missing from the box score as known to be out, which includes late scratches
  nobody knew about at the morning price. That hindsight made props look like
  +3.5% per play and PrizePicks and Underdog picks at 55%+ hit 57 to 59%.
  The table below shows both side by side.
- **PrizePicks and Underdog picks at 55% or more hit 54.5% to 55.1%,**
  close to the 54.2% break-even of flex entries: no clear edge either.
- **Game lines (moneyline, spread, total) show no edge,** as before. The market
  price is more accurate than the model, combined or not.
- **The 2026-27 check** (below) tests the model the dashboard uses on games
  it has never seen, for accuracy and calibration. Results against live prices on
  2026-27 come from the Tracker, with closing line value as the early signal.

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
- Injuries: the official NBA injury report published just before each decision
  price (at least 10 minutes earlier; reports came out hourly until late December
  2025 and every 15 minutes since). Players
  listed Out or Doubtful are left out and their minutes go to teammates; everyone
  else on the roster plays. Rosters come from box scores dated before the day only.
  A late scratch after that report is not known, exactly as it would not be live,
  and his props are void. Games priced a day or more before tip-off (mostly
  playoffs and games added late) have nobody ruled out, since no report covered
  them yet. The first version of this report used who appeared in
  the box score instead, which knew late scratches in hindsight; both are compared
  below.
- Two versions are shown. Version 1 was the rule set fixed before the test.
  After it showed the model alone overstated its edge, version 2 combined the
  model with the market price, with the weights learned month by month from
  earlier months only. Both are reported so nothing is hidden.

## Injuries at decision time against hindsight

Prop plays at EV 3% or more, version 2. The first row of each pair is the
first version of this report (who plays from the box score, which knows late scratches),
the second is this one (the official report at decision time).

| Prices | Who plays | Prop plays | Units won | ROI | Avg CLV | Beat close |
|---|---|---|---|---|---|---|
| Your platforms | Box score (hindsight) | 2127 | +36.7 | +1.7% | +0.8% | 53% |
| Your platforms | Injury report at decision time | 1676 | -33.2 | -2.0% | -0.2% | 50% |
| All priced books | Box score (hindsight) | 3041 | +105.2 | +3.5% | +0.9% | 52% |
| All priced books | Injury report at decision time | 2357 | -5.2 | -0.2% | -0.2% | 49% |

## Accuracy: model, market and combined

Log loss at the market's main line (lower is better). The market price is the
no-vig probability, from Pinnacle where available.

| Market | Lines | Model alone | Market price (no-vig) | Model + market |
|---|---|---|---|---|
| Moneyline | 1321 | 0.5954 | 0.5810 | 0.5872 |
| Points | 20665 | 0.7069 | 0.6914 | 0.6915 |
| PRA | 16084 | 0.7119 | 0.6922 | 0.6919 |
| Spread | 2941 | 0.7046 | 0.6927 | 0.6944 |
| Total | 3423 | 0.7075 | 0.6931 | 0.6965 |

The model alone is less accurate than the market everywhere. Combined with the
market, it matches the market on points and PRA (differences in the fourth
decimal) and is worse on game lines.

Brier score, model alone against the market (lower is better):

| Market | Lines | Model alone | Market price (no-vig) |
|---|---|---|---|
| Moneyline | 1321 | 0.2043 | 0.1992 |
| Points | 20665 | 0.2560 | 0.2492 |
| PRA | 16084 | 0.2579 | 0.2495 |
| Spread | 2941 | 0.2555 | 0.2498 |
| Total | 3423 | 0.2566 | 0.2499 |

Moneyline calibration (model alone): when the model gave the home team a given
chance, how often the home team won.

| Model said home wins | Games | Model average | Home actually won |
|---|---|---|---|
| (0, 0.2] | 40 | 15.9% | 12.5% |
| (0.2, 0.35] | 180 | 28.4% | 22.8% |
| (0.35, 0.45] | 209 | 40.2% | 38.8% |
| (0.45, 0.55] | 228 | 50.1% | 54.8% |
| (0.55, 0.65] | 237 | 59.9% | 60.8% |
| (0.65, 0.8] | 302 | 71.8% | 76.8% |
| (0.8, 1.0] | 125 | 85.4% | 84.0% |

## Calibration by market

When the combined probability (the number on the dashboard) gave a side a given chance,
how often that side won, next to the same check for the no-vig market price. Each line
counts twice, once for each side. Game lines and props, version 2, walk-forward.

**Moneyline**

| Predicted | Lines | Combined said | Actually won | Market lines | Market said | Won (market buckets) |
|---|---|---|---|---|---|---|
| 0 to 30% | 569 | 19.6% | 19.5% | 580 | 19.6% | 19.3% |
| 30 to 40% | 367 | 35.1% | 35.4% | 366 | 34.9% | 36.1% |
| 40 to 45% | 200 | 42.4% | 45.5% | 197 | 42.4% | 43.1% |
| 45 to 50% | 187 | 47.4% | 43.9% | 182 | 47.5% | 52.7% |
| 50 to 55% | 183 | 52.6% | 56.3% | 174 | 52.6% | 47.1% |
| 55 to 60% | 200 | 57.6% | 54.5% | 197 | 57.6% | 56.9% |
| 60 to 70% | 367 | 64.9% | 64.6% | 366 | 65.1% | 63.9% |
| 70 to 100% | 569 | 80.4% | 80.5% | 580 | 80.4% | 80.7% |

**Spread**

| Predicted | Lines | Combined said | Actually won | Market lines | Market said | Won (market buckets) |
|---|---|---|---|---|---|---|
| 0 to 30% | 7 | 17.3% | 28.6% | 3 | 19.7% | 33.3% |
| 30 to 40% | 54 | 38.3% | 37.0% | 1 | 34.3% | 100.0% |
| 40 to 45% | 453 | 43.3% | 45.9% | 72 | 44.3% | 37.5% |
| 45 to 50% | 2477 | 48.3% | 50.7% | 3124 | 48.9% | 49.2% |
| 50 to 55% | 2377 | 51.8% | 49.3% | 2606 | 51.4% | 51.0% |
| 55 to 60% | 453 | 56.7% | 54.1% | 72 | 55.7% | 62.5% |
| 60 to 70% | 54 | 61.7% | 63.0% | 1 | 65.7% | 0.0% |
| 70 to 100% | 7 | 82.7% | 71.4% | 3 | 80.3% | 66.7% |

**Total**

| Predicted | Lines | Combined said | Actually won | Market lines | Market said | Won (market buckets) |
|---|---|---|---|---|---|---|
| 30 to 40% | 6 | 37.6% | 100.0% | 0 |  |  |
| 40 to 45% | 334 | 43.6% | 53.0% | 0 |  |  |
| 45 to 50% | 3206 | 48.5% | 49.3% | 3925 | 49.2% | 49.6% |
| 50 to 55% | 2960 | 51.6% | 50.7% | 2921 | 51.1% | 50.6% |
| 55 to 60% | 334 | 56.4% | 47.0% | 0 |  |  |
| 60 to 70% | 6 | 62.4% | 0.0% | 0 |  |  |

**Points**

| Predicted | Lines | Combined said | Actually won | Market lines | Market said | Won (market buckets) |
|---|---|---|---|---|---|---|
| 0 to 30% | 13 | 21.4% | 15.4% | 12 | 23.2% | 16.7% |
| 30 to 40% | 90 | 37.5% | 33.3% | 38 | 36.5% | 34.2% |
| 40 to 45% | 1909 | 43.7% | 45.5% | 540 | 43.9% | 43.3% |
| 45 to 50% | 18679 | 47.9% | 48.0% | 20452 | 48.2% | 47.9% |
| 50 to 55% | 18627 | 52.1% | 52.0% | 19698 | 51.9% | 52.2% |
| 55 to 60% | 1909 | 56.3% | 54.5% | 540 | 56.1% | 56.7% |
| 60 to 70% | 90 | 62.5% | 66.7% | 38 | 63.5% | 65.8% |
| 70 to 100% | 13 | 78.6% | 84.6% | 12 | 76.8% | 83.3% |

**PRA**

| Predicted | Lines | Combined said | Actually won | Market lines | Market said | Won (market buckets) |
|---|---|---|---|---|---|---|
| 30 to 40% | 14 | 38.3% | 7.1% | 5 | 38.4% | 20.0% |
| 40 to 45% | 380 | 43.8% | 42.4% | 164 | 43.7% | 48.2% |
| 45 to 50% | 15727 | 48.5% | 48.1% | 16291 | 48.6% | 48.0% |
| 50 to 55% | 15653 | 51.5% | 51.9% | 15539 | 51.4% | 52.1% |
| 55 to 60% | 380 | 56.2% | 57.6% | 164 | 56.3% | 51.8% |
| 60 to 70% | 14 | 61.7% | 92.9% | 5 | 61.6% | 80.0% |

## Results: version 2 (model + market), your platforms

Novig and Kalshi (Courtside is not in the historical odds data; Kalshi has no
player props in it).

| Market | Plays | Hit rate | Avg price | Units won | ROI | ROI 95% range | Avg CLV | Beat close |
|---|---|---|---|---|---|---|---|---|
| Moneyline | 738 | 29.4% | 4.69 | -95.1 | -12.9% | -25.2% to -0.6% | +3.8% | 60% |
| Points | 1381 | 48.3% | 2.04 | -25.5 | -1.8% | -7.2% to +3.5% | -0.2% | 51% |
| PRA | 295 | 47.8% | 2.04 | -7.6 | -2.6% | -14.3% to +9.1% | +0.1% | 47% |
| Spread | 552 | 49.8% | 1.97 | -12.1 | -2.2% | -10.4% to +6.0% | -1.4% | 36% |
| Total | 470 | 45.5% | 2.02 | -37.5 | -8.0% | -17.1% to +1.1% | +1.0% | 57% |
| All markets | 3436 | 44.1% | 2.60 | -177.8 | -5.2% | -9.2% to -1.2% | +0.8% | 51% |

Moneyline note: these plays are mostly underdogs (average price about 4.7). Their
closing line value looks positive, but the standard way of removing the margin
overstates underdogs' chances, so it flatters these plays. The loss is the
better guide here.

## Results: version 2, best price across all priced books

Novig, Kalshi, Pinnacle, DraftKings, FanDuel, Caesars.

| Market | Plays | Hit rate | Avg price | Units won | ROI | ROI 95% range | Avg CLV | Beat close |
|---|---|---|---|---|---|---|---|---|
| Moneyline | 741 | 29.6% | 4.68 | -92.3 | -12.5% | -24.8% to -0.1% | +3.9% | 60% |
| Points | 1971 | 49.7% | 2.01 | -14.0 | -0.7% | -5.1% to +3.7% | -0.2% | 50% |
| PRA | 386 | 51.0% | 2.01 | +8.8 | +2.3% | -7.8% to +12.3% | -0.4% | 42% |
| Spread | 570 | 49.2% | 1.96 | -20.5 | -3.6% | -11.6% to +4.5% | -1.4% | 35% |
| Total | 475 | 45.9% | 2.02 | -34.4 | -7.2% | -16.3% to +1.8% | +1.1% | 58% |
| All markets | 4143 | 45.7% | 2.49 | -152.3 | -3.7% | -7.2% to -0.1% | +0.7% | 50% |

Prop results by month (all priced books; prop odds were downloaded for the
regular season only):

| Month | Prop plays | Units won | ROI | Avg CLV |
|---|---|---|---|---|
| 2025-10 | 95 | +3.4 | +3.6% | -0.6% |
| 2025-11 | 515 | -4.1 | -0.8% | +0.7% |
| 2025-12 | 331 | +3.4 | +1.0% | +0.7% |
| 2026-01 | 414 | -29.5 | -7.1% | +0.3% |
| 2026-02 | 436 | -2.8 | -0.6% | -0.2% |
| 2026-03 | 452 | +26.8 | +5.9% | -1.8% |
| 2026-04 | 114 | -2.5 | -2.2% | -2.8% |

## Results: version 1 (model alone, rules fixed before the test)

Best price across all priced books.

| Market | Plays | Hit rate | Avg price | Units won | ROI | ROI 95% range | Avg CLV | Beat close |
|---|---|---|---|---|---|---|---|---|
| Moneyline | 1126 | 36.1% | 4.08 | +1.5 | +0.1% | -9.3% to +9.6% | +2.9% | 57% |
| Points | 10499 | 51.4% | 1.94 | -48.1 | -0.5% | -2.3% to +1.4% | -2.4% | 35% |
| PRA | 7827 | 52.0% | 1.90 | -94.2 | -1.2% | -3.3% to +0.9% | -3.7% | 27% |
| Spread | 1110 | 48.1% | 2.03 | -27.9 | -2.5% | -8.5% to +3.4% | -0.0% | 45% |
| Total | 1118 | 50.1% | 1.99 | -1.1 | -0.1% | -5.9% to +5.7% | -0.6% | 38% |
| All markets | 21680 | 50.6% | 2.05 | -169.7 | -0.8% | -2.1% to +0.6% | -2.4% | 34% |

The model alone made -0.8% per play on many more plays, its closing line
value was negative, and it claimed edges of 17% on average, far above what it
delivered. That gap is why version 2 combines it with
the market: fewer plays, each with a realistic edge estimate.

## PrizePicks and Underdog

These apps do not price each pick, so the test shows how often the model's side
hit at their standard line, by how confident the model was (version 2). Typical
break-even rates: about 54.2% for 5 and 6-pick flex entries and 57.7% for a
2-pick power entry (check the current payouts in each app).

Picks where the model gave its side 55% or more:

| Platform | Market | Picks at 55%+ | Hit rate | 95% range |
|---|---|---|---|---|
| PrizePicks | Points | 594 | 54.5% | 50.5% to 58.5% |
| PrizePicks | PRA | 185 | 55.1% | 48.0% to 62.3% |
| Underdog | Points | 458 | 54.8% | 50.2% to 59.4% |
| Underdog | PRA | 164 | 54.9% | 47.3% to 62.5% |

All picks by model probability:

| Platform | Market | Model probability | Picks | Hit rate |
|---|---|---|---|---|
| PrizePicks | Points | 50 to 55% | 12901 | 51.8% |
| PrizePicks | Points | 55 to 57.7% | 533 | 54.2% |
| PrizePicks | Points | 57.7 to 60% | 50 | 54.0% |
| PrizePicks | Points | 60 to 65% | 10 | 70.0% |
| PrizePicks | Points | 65% and up | 1 | 100.0% |
| PrizePicks | PRA | 50 to 55% | 13668 | 52.2% |
| PrizePicks | PRA | 55 to 57.7% | 160 | 53.1% |
| PrizePicks | PRA | 57.7 to 60% | 21 | 61.9% |
| PrizePicks | PRA | 60 to 65% | 4 | 100.0% |
| Underdog | Points | 50 to 55% | 10415 | 51.8% |
| Underdog | Points | 55 to 57.7% | 411 | 54.3% |
| Underdog | Points | 57.7 to 60% | 39 | 56.4% |
| Underdog | Points | 60 to 65% | 7 | 71.4% |
| Underdog | Points | 65% and up | 1 | 100.0% |
| Underdog | PRA | 50 to 55% | 12763 | 52.2% |
| Underdog | PRA | 55 to 57.7% | 142 | 52.8% |
| Underdog | PRA | 57.7 to 60% | 18 | 61.1% |
| Underdog | PRA | 60 to 65% | 4 | 100.0% |

## Untouched check: the 2026-27 season so far

The model the dashboard uses, frozen on 2022-23 to 2025-26, checked on
380 2026-27 games (2026-10-20 to 2026-12-14) that no training, tuning or weight fit
has seen. Who plays comes from the official injury report at 10:55 AM ET. No odds are stored for
this season (they would cost about 24,000 Odds API credits), so this checks accuracy and
calibration only; ROI and CLV against the market on 2026-27 come from the live Tracker.

Home win: log loss 0.6411 (baseline 0.6959, the home team at its
usual win rate), Brier 0.2249 (baseline 0.2514), winner picked
63.2%. Average miss: margin 11.5 points, total 14.6 points.

Props: each rotation player who played gets a line at his recent average, priced by the live
code with the per-market calibration (model alone, no market).

| Market | Lines | Over hit | Model P(over) | Log loss | Hit-rate only |
|---|---|---|---|---|---|
| Points | 5571 | 46.4% | 45.7% | 0.6654 | 0.6906 |
| Rebounds | 5571 | 46.7% | 44.6% | 0.6618 | 0.6910 |
| Assists | 5571 | 46.5% | 43.8% | 0.6628 | 0.6907 |
| Threes | 5571 | 40.2% | 38.3% | 0.6185 | 0.6737 |
| Steals | 5571 | 42.2% | 42.2% | 0.6385 | 0.6808 |
| Blocks | 5571 | 30.7% | 29.5% | 0.5782 | 0.6166 |
| Blocks + steals | 5571 | 43.8% | 43.3% | 0.6502 | 0.6854 |
| PRA | 5571 | 48.4% | 46.5% | 0.6646 | 0.6927 |
| Pts + reb | 5571 | 47.5% | 46.0% | 0.6643 | 0.6919 |
| Pts + ast | 5571 | 47.5% | 46.3% | 0.6632 | 0.6919 |
| Reb + ast | 5571 | 48.3% | 45.4% | 0.6676 | 0.6926 |

Average error per player-game, against simply using his last-10 average:

| Stat | Model error | Last-10 average error |
|---|---|---|
| Points | 4.91 | 5.11 |
| Rebounds | 1.95 | 2.03 |
| Assists | 1.46 | 1.51 |
| Minutes | 4.50 | 4.94 |

Calibration (when the model said a given chance, how often it hit):

**Home win**

| Predicted | Lines | Model said | Actually hit |
|---|---|---|---|
| 0 to 30% | 55 | 22.2% | 25.5% |
| 30 to 40% | 51 | 35.5% | 33.3% |
| 40 to 45% | 23 | 42.4% | 43.5% |
| 45 to 50% | 29 | 47.2% | 51.7% |
| 50 to 55% | 31 | 52.9% | 41.9% |
| 55 to 60% | 27 | 57.3% | 63.0% |
| 60 to 70% | 68 | 65.3% | 57.4% |
| 70 to 100% | 96 | 78.6% | 71.9% |

**Points**

| Predicted | Lines | Model said | Actually hit |
|---|---|---|---|
| 0 to 30% | 446 | 23.4% | 27.8% |
| 30 to 40% | 1277 | 35.8% | 38.1% |
| 40 to 45% | 978 | 42.6% | 41.4% |
| 45 to 50% | 954 | 47.5% | 46.9% |
| 50 to 55% | 809 | 52.4% | 52.0% |
| 55 to 60% | 513 | 57.3% | 61.6% |
| 60 to 70% | 459 | 64.0% | 62.7% |
| 70 to 100% | 135 | 75.6% | 74.1% |

**PRA**

| Predicted | Lines | Model said | Actually hit |
|---|---|---|---|
| 0 to 30% | 489 | 22.7% | 28.0% |
| 30 to 40% | 1206 | 35.7% | 39.0% |
| 40 to 45% | 878 | 42.6% | 44.8% |
| 45 to 50% | 892 | 47.4% | 46.4% |
| 50 to 55% | 784 | 52.3% | 53.1% |
| 55 to 60% | 559 | 57.4% | 60.8% |
| 60 to 70% | 527 | 63.9% | 66.8% |
| 70 to 100% | 236 | 77.5% | 75.0% |

**Rebounds**

| Predicted | Lines | Model said | Actually hit |
|---|---|---|---|
| 0 to 30% | 542 | 24.4% | 25.3% |
| 30 to 40% | 1386 | 35.5% | 37.7% |
| 40 to 45% | 992 | 42.5% | 43.5% |
| 45 to 50% | 937 | 47.5% | 51.2% |
| 50 to 55% | 753 | 52.4% | 54.8% |
| 55 to 60% | 429 | 57.4% | 56.2% |
| 60 to 70% | 392 | 63.9% | 68.1% |
| 70 to 100% | 140 | 75.4% | 77.9% |

**Assists**

| Predicted | Lines | Model said | Actually hit |
|---|---|---|---|
| 0 to 30% | 693 | 24.6% | 28.1% |
| 30 to 40% | 1482 | 35.3% | 38.5% |
| 40 to 45% | 931 | 42.6% | 44.7% |
| 45 to 50% | 872 | 47.4% | 50.0% |
| 50 to 55% | 605 | 52.4% | 52.6% |
| 55 to 60% | 450 | 57.4% | 60.2% |
| 60 to 70% | 406 | 64.0% | 70.2% |
| 70 to 100% | 132 | 74.9% | 74.2% |

**Threes**

| Predicted | Lines | Model said | Actually hit |
|---|---|---|---|
| 0 to 30% | 1451 | 18.8% | 20.1% |
| 30 to 40% | 1507 | 35.2% | 37.6% |
| 40 to 45% | 733 | 42.5% | 44.1% |
| 45 to 50% | 683 | 47.4% | 49.6% |
| 50 to 55% | 480 | 52.4% | 54.6% |
| 55 to 60% | 347 | 57.3% | 59.9% |
| 60 to 70% | 302 | 64.0% | 64.6% |
| 70 to 100% | 68 | 73.1% | 79.4% |


## What this means for using the model

1. Treat the projections and fair odds as a strong reference, not as a proven
   edge over the market. On 2025-26, the model plus market matched the market
   price; it did not beat it once late injury news was taken out.
2. The flagged plays on the dashboard are where the combined number differs most
   from the price. Track them with small or paper stakes, and judge them by
   closing line value on the Tracker: consistently beating the close is the
   sign of a real edge.
3. Game-line numbers are information only.
4. Points and PRA were tested here. The other prop markets use the same model,
   but have not been backtested against real prices.

ROI ranges are approximate 95% ranges from the spread of results. A range that
includes zero means the season alone cannot rule out luck.
