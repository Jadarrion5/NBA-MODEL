# NBA projection model

An automated NBA model that runs in the cloud every day. It collects stats, the
official injury report, starting lineups and odds; projects every game and player
prop; runs 10,000 simulations per game; and shows where a price disagrees with the
model on a dashboard for iPhone and PC. Each day's flagged plays are tracked with
their result and closing line value (CLV).

Nothing runs on your computer. GitHub runs the jobs, Supabase stores the data,
Netlify shows the dashboard.

---

## 1. What runs, and when

| When (New York time) | Run | What it does |
|---|---|---|
| 11:15 AM | Full run | New odds for every game, injury report, lineups, projections for the whole slate, settles last night's plays |
| 4:15 PM | Full run | The same, after the afternoon injury report |
| About 15 minutes before each tip-off | Close run | Lineups are confirmed by then. New prop odds for the games about to start (these prices become the closing line), projections for the rest of the slate updated |
| 12:30 PM (1:30 PM in summer) | Backup | Only if the 11:15 run did not happen (it skips itself otherwise) |

The database (Supabase) starts the runs on time. The schedule lives in
`db/scheduler.sql`; the times follow New York time all year, including when the
clocks change.

Each run takes about 4 to 5 minutes. You can see every run, with its log, on
GitHub: the repository, then **Actions**, then **Daily projections**.

---

## 2. The dashboard

The site is **Slatehouse**: https://slatehouse.netlify.app. It is one site for every
sport you add: the welcome screen, passphrase and address stay the same, and each sport
has its own section (NBA is at /nba). Once a second sport is live, a "Pick your slate"
screen appears after the passphrase. Tap Slatehouse at the top left of any page to go back
to the welcome screen.

Open the address and enter the passphrase. The device stays signed in.
On iPhone: open it in Safari, tap **Share**, then **Add to Home Screen**.

| Tab | Shows |
|---|---|
| Props | Each prop with the model's projection, its probability, the no-vig market probability, the fair price and the EV at the listed price. Novig, Kalshi and Courtside by default; all priced books with the book filter |
| Pick'em | PrizePicks and Underdog picks with the model's probability. Flagged at 55% or more, on points and PRA |
| Games | Spread, total and moneyline: market line next to the model's line and probabilities. Shown for information only, never flagged (in the backtest the market was more accurate here, see the report) |
| Tracker | The day's flagged props, logged once by the first full run of the day (11:15 AM ET), one per game, stat and player at the best price, with closing line, CLV and result. Running record, units, ROI and CLV, overall and for each market. The period filter shows the forward test (games from Dec 18, 2026, when the flag rules and market weights were fixed) on its own. Game lines have a separate section: the side the model alone likes by 3% or more on each spread, total and moneyline, for information only and never added to the prop numbers |
| How it works | A short version of this guide |

How to read a prop:

- **Probability** is the model combined with the market price. In the backtest it
  was as accurate as the market price on points and PRA and better than the model
  alone (report, section "Accuracy"). It is not proven to beat the market, so judge
  the flags by CLV on the Tracker.
- **Model alone** and **market no-vig** are shown next to it, so you can see where
  they disagree.
- **EV** is the expected return per unit at the listed price. Flagged means EV of
  3% or more on Novig, Kalshi or Courtside, on points or PRA: the two prop markets
  the backtest tested, and the only ones with fitted model + market weights. Other
  prop markets show all their numbers but are never flagged until they have
  weights (see `nba_model/live_params.json` below).
- A flag also needs a price at least as good as the best of Pinnacle, DraftKings,
  FanDuel, Caesars and Circa on the same line. On the 2025-26 backtest this moved
  Novig props from beating the close 50% of the time to 55% (it was found on that
  season, so watch it on the Tracker).
- **Flagged** is the side the model likes at that price: the side on the card
  (for example Over 21.5). Prices can move after the run, so check it is still
  there.
- **CLV** in the tracker: how the price you got compares with the closing price.
  Beating the close regularly is the best early sign that an edge is real.

The backtest on the 2025-26 season is in `reports/backtest_2025-26.md`: ROI, CLV,
hit rates by market, calibration for every market, the PrizePicks and Underdog
results, and an untouched check on the 2026-27 games played so far. Who plays in
the backtest comes from the official injury report published before each price,
so late scratches are not known in hindsight (`scripts/pull_injury_reports.py`).

---

## 3. Running it by hand

GitHub, the repository, **Actions**, **Daily projections**, **Run workflow**:

| Option | Use |
|---|---|
| Date | Blank for today (New York date) |
| Simulations per game | 10000 normally |
| mode | `full` (all games) or `close` (props for games tipping off within 30 minutes) |
| odds | `api`: a new odds pull, uses credits. `stored`: reuses the last pull, free. Use `stored` to rerun after a failed run |

---

## 4. Settings you can change

Change the file on GitHub (open it, the pencil icon, **Commit changes**). The next
run uses the new value. Changes to the page (`web/`) go live on Netlify within a
minute.

| Setting | Where | Now | Effect |
|---|---|---|---|
| EV needed to flag a prop | `nba_model/backtest.py`, `EV_THRESHOLD` | 0.03 | Higher: fewer, stronger plays. Also change `.03` in `web/index.html` (green highlight) |
| Pick'em probability to flag | `nba_model/publish.py`, `DFS_MIN_PROB` | 0.55 | Also change `.55` in `web/index.html` |
| Books where props are flagged | `nba_model/backtest.py`, `CLIENT_PRICED` | Novig, Kalshi, Courtside | Also `CLIENT` in `web/index.html` (default book filter) |
| Books and markets pulled | `nba_model/odds_api.py`, `CLIENT_BOOKS`, `REFERENCE_BOOKS`, `PROP_MARKETS` | 10 books, 11 prop markets | More books past 10 or more markets cost more credits per pull |
| Credit limit per pull | `scripts/run_live.py`, `--max-credits` | 250 | A run stops before pulling if a pull would cost more |
| Run times | `db/scheduler.sql` | 11 AM, 4 PM, near tip-off | Edit, then paste the whole file into the Supabase SQL Editor and run it |
| Simulations | Run workflow option, or `N_SIMS` in `nba_model/config.py` | 10,000 | Fewer: faster, a little less precise |
| Seasons | `nba_model/config.py`, `LIVE_SEASON`, `LIVE_TRAIN_SEASONS` | 2026-27, last 4 seasons | Update once a year in October (see section 6) |

Model weights for combining with the market are in `nba_model/live_params.json`
(refit with `scripts/fit_live_params.py`). Leave them unless you rerun the backtest.
A market is flagged only if it has weights here, so this file also decides which
prop markets can be flagged.

---

## 5. Accounts and costs

| Service | Used for | Cost |
|---|---|---|
| GitHub | Code and the daily runs | Free (about 30 of the 2,000 free minutes a day) |
| Supabase | Database, sign-in, schedule | Free plan |
| Netlify | The dashboard page | Free plan |
| The Odds API | Odds and props | 20K plan ($30 a month). A 13-game night uses about 450 credits; about 10,000 to 12,000 a month |

Secrets (never in the code):

- **GitHub**, repository Settings, Secrets and variables, Actions:
  `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `ODDS_API_KEY`.
- **Supabase Vault**: the GitHub token the schedule uses (`github_actions_token`).

The page has the Supabase address and the public (publishable) key in
`web/config.js`. That key reads nothing without the passphrase sign-in.

---

## 6. When something goes wrong

| What you see | What to do |
|---|---|
| A run failed (red on GitHub Actions) | Open it and read the last lines of the log. If it failed after "odds snapshots stored", rerun with **odds: stored** (free) |
| No runs at all for a day | The GitHub token in Supabase may have expired. Make a new one (same settings) and run in the Supabase SQL Editor: `select vault.update_secret((select id from vault.secrets where name = 'github_actions_token'), 'NEW_TOKEN');` |
| "credits" error, or odds missing | The Odds API plan ran out for the month. Check the usage on the-odds-api.com |
| "no injury report listed yet" or "lineups: not published yet" in the log | Normal early in the day. The run goes on without them |
| Dashboard asks for the passphrase again | Sign in again; it happens after clearing the browser's data |
| New season (October) | In `nba_model/config.py` set `LIVE_SEASON` to the new season and move `LIVE_TRAIN_SEASONS` one season forward |

To check the schedule itself, in the Supabase SQL Editor:
`select * from cron.job_run_details order by start_time desc limit 10;`

---

## 7. How the model works

1. **Data**: box scores from www.nba.com (the official stats site), the official
   injury report (PDF), the NBA's daily starting lineups, and odds from The Odds API.
2. **Team ratings**: offense and defense ratings refit every day on earlier games
   only, plus rest, travel and back-to-backs, for each team's expected points.
3. **Minutes**: a LightGBM model gives each player's chance to play and minutes if
   he plays. Minutes of players who are out go to teammates. Once a team confirms
   its starters, a second model that knows who starts is used for that team.
4. **Stats**: per-minute rates for points, rebounds, assists, threes, steals and
   blocks, times projected minutes.
5. **Simulation**: 10,000 simulations per game for win, cover and total, and per
   player for every prop line.
6. **Calibration and market**: probabilities are calibrated, then combined with
   the no-vig market price using weights fitted on past seasons. EV uses that
   combined probability.
7. **Retraining**: every run retrains the models on all results up to the day
   before, so new games are always in.

The backtest was chronological and out of sample: for each game the model only
saw data from before it, and only the injury report that was out at the time.

---

## 8. For a developer

Python 3.13. Install and test:

```
pip install -r requirements.txt
python -m pytest -q
```

Copy `.env.example` to `.env` and fill in the keys. Useful commands:

```
python scripts/run_live.py --odds stored --write json   # today's projections to data/live/, nothing sent
python scripts/serve_web.py                             # the dashboard at http://127.0.0.1:8765 (/?demo for sample data)
python scripts/build_history.py                         # download the game history to data/ (first time)
python scripts/sync_history.py                          # count what would be uploaded to Supabase (dry run)
python scripts/backtest.py                              # the 2025-26 backtest (needs the history and saved odds)
python scripts/pull_injury_reports.py                   # official injury reports at each decision time (run before the backtest)
python scripts/holdout_check.py                         # untouched check on the current season (accuracy, calibration)
python scripts/backtest_report.py                       # rebuild reports/backtest_2025-26.md
```

| Folder | Contents |
|---|---|
| `nba_model/` | The engine: data, features, models, simulation, pricing, database |
| `scripts/` | Entry points: daily run, backtest, history, training checks |
| `db/` | Database tables (`schema.sql`) and the schedule (`scheduler.sql`) |
| `web/` | The Slatehouse site (one page, no build step). A new sport: add it to `SPORTS` in `web/index.html`, its two lines in `netlify.toml` and in `scripts/serve_web.py` |
| `reports/` | The backtest report |
| `tests/` | Tests, with saved real files (injury report, lineups, box scores) |
