-- NBA projection model: database schema (Supabase / Postgres 15+).
--
-- Paste into the Supabase SQL editor, or apply locally with psql. Safe to rerun:
-- tables use IF NOT EXISTS and policies are dropped before they are recreated.
--
-- Leakage rule: every row that can change over time carries the time it became
-- known (report_at, as_of, snapshot_at). Features and backtests must only read
-- rows stamped strictly before the game's tip-off or the run's cutoff.
--
-- Security: row-level security is on for every table. The dashboard is password
-- protected: it signs in through Supabase Auth, and only a signed-in user can
-- SELECT the tables listed at the bottom. The public anon key alone reads
-- nothing. The pipeline writes with the service key, which bypasses RLS. Raw
-- odds snapshots are not readable by the dashboard.

-- ---------------------------------------------------------------------------
-- Reference data
-- ---------------------------------------------------------------------------

create table if not exists teams (
    team_id       integer primary key,          -- NBA team id, e.g. 1610612747
    abbreviation  text not null unique,         -- LAL
    city          text not null,
    name          text not null,                -- Lakers
    conference    text check (conference in ('East', 'West')),
    arena_lat     double precision,             -- for travel distance; filled from a sourced list
    arena_lon     double precision,
    timezone      text,                         -- IANA name, e.g. America/Los_Angeles
    odds_api_name text unique                   -- team name as The Odds API spells it
);

create table if not exists players (
    player_id   integer primary key,            -- NBA person id
    full_name   text not null,
    position    text,
    height_in   smallint,
    birth_date  date,
    updated_at  timestamptz not null default now()
);

create index if not exists players_full_name_idx on players (lower(full_name));

-- ---------------------------------------------------------------------------
-- Games and results
-- ---------------------------------------------------------------------------

create table if not exists games (
    game_id        text primary key,            -- NBA game id, e.g. 0022500001
    season         text not null check (season ~ '^\d{4}-\d{2}$'),   -- 2025-26
    season_type    text not null check (season_type in ('Regular Season', 'Playoffs', 'PlayIn')),
    game_date      date not null,               -- local (US Eastern) game date
    tipoff_utc     timestamptz,                 -- scheduled tip-off
    home_team_id   integer not null references teams (team_id),
    away_team_id   integer not null references teams (team_id),
    status         text not null default 'scheduled'
                   check (status in ('scheduled', 'live', 'final', 'postponed', 'cancelled')),
    home_score     smallint,
    away_score     smallint,
    odds_event_id  text unique,                 -- The Odds API event id
    updated_at     timestamptz not null default now(),
    check (home_team_id <> away_team_id)
);

create index if not exists games_date_idx on games (game_date);
create index if not exists games_season_idx on games (season, season_type);

create table if not exists team_game_stats (
    game_id      text not null references games (game_id) on delete cascade,
    team_id      integer not null references teams (team_id),
    is_home      boolean not null,
    minutes      numeric(6, 2),
    pts          smallint,
    fgm          smallint, fga smallint,
    fg3m         smallint, fg3a smallint,
    ftm          smallint, fta smallint,
    oreb         smallint, dreb smallint, reb smallint,
    ast          smallint, stl smallint, blk smallint, tov smallint, pf smallint,
    possessions  numeric(6, 2),
    pace         numeric(6, 2),
    off_rating   numeric(6, 2),
    def_rating   numeric(6, 2),
    primary key (game_id, team_id)
);

create table if not exists player_game_stats (
    game_id      text not null references games (game_id) on delete cascade,
    player_id    integer not null references players (player_id),
    team_id      integer not null references teams (team_id),
    started      boolean not null default false,
    played       boolean not null default true,  -- false for DNP / inactive
    dnp_reason   text,
    minutes      numeric(5, 2),
    pts          smallint,
    fgm          smallint, fga smallint,
    fg3m         smallint, fg3a smallint,
    ftm          smallint, fta smallint,
    oreb         smallint, dreb smallint, reb smallint,
    ast          smallint, stl smallint, blk smallint, tov smallint, pf smallint,
    plus_minus   smallint,
    usage_pct    numeric(7, 4),                  -- share of team plays; above 1 for a few seconds on court
    primary key (game_id, player_id)
);

create index if not exists player_game_stats_player_idx on player_game_stats (player_id);

-- ---------------------------------------------------------------------------
-- Availability: injury report and lineups (time-stamped, append only)
-- ---------------------------------------------------------------------------

create table if not exists injury_reports (
    id               bigint generated always as identity primary key,
    report_at        timestamptz not null,      -- time printed on the official report
    fetched_at       timestamptz not null default now(),
    game_id          text references games (game_id) on delete cascade,
    team_id          integer not null references teams (team_id),
    player_id        integer references players (player_id),   -- null until matched
    player_name_raw  text not null,             -- name exactly as printed
    status           text not null
                     check (status in ('Out', 'Doubtful', 'Questionable', 'Probable', 'Available')),
    reason           text,
    source           text not null default 'nba_official',
    unique nulls not distinct (report_at, game_id, team_id, player_name_raw)
);

create index if not exists injury_reports_game_idx on injury_reports (game_id, report_at);

create table if not exists lineups (
    id          bigint generated always as identity primary key,
    game_id     text not null references games (game_id) on delete cascade,
    team_id     integer not null references teams (team_id),
    player_id   integer not null references players (player_id),
    slot        smallint not null check (slot between 1 and 5),
    kind        text not null check (kind in ('projected', 'confirmed')),
    source      text not null,
    as_of       timestamptz not null,           -- when this lineup was published or fetched
    unique (game_id, team_id, kind, source, as_of, slot)
);

create index if not exists lineups_game_idx on lineups (game_id, as_of);

-- ---------------------------------------------------------------------------
-- Odds (append only; one row per price seen)
-- ---------------------------------------------------------------------------

create table if not exists odds_snapshots (
    id               bigint generated always as identity primary key,
    event_id         text not null,             -- The Odds API event id
    game_id          text references games (game_id) on delete cascade,
    snapshot_at      timestamptz not null,      -- time the price applies to (historical timestamp or fetch time)
    fetched_at       timestamptz not null default now(),
    bookmaker        text not null,             -- Odds API key, e.g. draftkings
    book_updated_at  timestamptz,               -- bookmaker last_update from the API
    market           text not null,             -- h2h, spreads, totals, player_points, ...
    outcome          text not null,             -- team name, Over, Under
    player_id        integer references players (player_id),
    player_name_raw  text,                      -- props: name as the API spells it
    point            numeric(6, 2),             -- spread or total or prop line; null for h2h
    price_decimal    numeric(8, 4) not null check (price_decimal > 1),
    unique nulls not distinct (event_id, snapshot_at, bookmaker, market, outcome, player_name_raw, point)
);

create index if not exists odds_snapshots_game_idx on odds_snapshots (game_id, market, snapshot_at);
create index if not exists odds_snapshots_event_idx on odds_snapshots (event_id, snapshot_at);

-- Closing price: the last snapshot at or before tip-off, per book, market and outcome.
create or replace view closing_odds
with (security_invoker = true) as
select distinct on (o.game_id, o.bookmaker, o.market, o.outcome, o.player_name_raw)
       o.game_id, o.bookmaker, o.market, o.outcome, o.player_id, o.player_name_raw,
       o.point, o.price_decimal, o.snapshot_at
from odds_snapshots o
join games g on g.game_id = o.game_id
where g.tipoff_utc is not null
  and o.snapshot_at <= g.tipoff_utc
order by o.game_id, o.bookmaker, o.market, o.outcome, o.player_name_raw, o.snapshot_at desc;

-- ---------------------------------------------------------------------------
-- Model output
-- ---------------------------------------------------------------------------

create table if not exists model_runs (
    run_id         bigint generated always as identity primary key,
    run_kind       text not null check (run_kind in ('live', 'backtest', 'retrain')),
    data_cutoff    timestamptz not null,        -- no input may be stamped at or after this
    started_at     timestamptz not null default now(),
    finished_at    timestamptz,
    status         text not null default 'running' check (status in ('running', 'ok', 'failed')),
    model_version  text not null,
    code_version   text,                        -- git commit
    params         jsonb not null default '{}'::jsonb,
    notes          text
);

create table if not exists team_ratings (
    as_of          date not null,               -- built from games before this date only
    team_id        integer not null references teams (team_id),
    model_version  text not null,
    off_rating     numeric(6, 2) not null,
    def_rating     numeric(6, 2) not null,
    pace           numeric(6, 2) not null,
    games_used     smallint not null,
    primary key (as_of, team_id, model_version)
);

-- Per player, per game: the minutes / usage / stat projection behind every prop and team number.
create table if not exists player_projections (
    run_id          bigint not null references model_runs (run_id) on delete cascade,
    game_id         text not null references games (game_id) on delete cascade,
    player_id       integer not null references players (player_id),
    team_id         integer not null references teams (team_id),
    status_assumed  text not null check (status_assumed in ('active', 'out', 'questionable')),
    minutes         numeric(5, 2) not null,
    minutes_base    numeric(5, 2),              -- before injury redistribution, to show the shift
    usage_pct       numeric(5, 4),
    pts_mean numeric(6, 2), pts_sd numeric(6, 2),
    reb_mean numeric(6, 2), reb_sd numeric(6, 2),
    ast_mean numeric(6, 2), ast_sd numeric(6, 2),
    fg3m_mean numeric(6, 2), fg3m_sd numeric(6, 2),
    primary key (run_id, game_id, player_id)
);

-- One row per market line priced by the model (game lines and props).
create table if not exists projections (
    id                    bigint generated always as identity primary key,
    run_id                bigint not null references model_runs (run_id) on delete cascade,
    game_id               text not null references games (game_id) on delete cascade,
    market                text not null,
    outcome               text not null,
    player_id             integer references players (player_id),
    point                 numeric(6, 2),          -- the line evaluated; null for h2h
    bookmaker             text,                   -- book whose price is compared
    model_mean            numeric(7, 2),          -- projected margin, total or stat
    model_sd              numeric(7, 2),
    model_prob            numeric(6, 5) not null check (model_prob between 0 and 1),
    fair_price_decimal    numeric(10, 4),         -- 1 / model_prob
    market_price_decimal  numeric(8, 4),
    novig_prob            numeric(6, 5) check (novig_prob between 0 and 1),
    ev                    numeric(8, 5),          -- per 1 unit
    flagged               boolean not null default false,
    created_at            timestamptz not null default now(),
    unique nulls not distinct (run_id, game_id, market, outcome, player_id, point, bookmaker)
);

create index if not exists projections_game_idx on projections (game_id, market);

-- Tracker: every flagged play with the price taken, closing price, CLV and result.
create table if not exists plays (
    id                     bigint generated always as identity primary key,
    projection_id          bigint references projections (id) on delete set null,
    logged_at              timestamptz not null default now(),
    game_id                text not null references games (game_id) on delete cascade,
    market                 text not null,
    outcome                text not null,
    player_id              integer references players (player_id),
    point                  numeric(6, 2),
    bookmaker              text not null,
    price_taken_decimal    numeric(8, 4) not null check (price_taken_decimal > 1),
    model_prob             numeric(6, 5) not null check (model_prob between 0 and 1),
    ev                     numeric(8, 5),
    units                  numeric(6, 2) not null default 1,
    closing_point          numeric(6, 2),
    closing_price_decimal  numeric(8, 4),
    closing_novig_prob     numeric(6, 5),
    clv                    numeric(8, 5),          -- closing no-vig prob vs price taken
    result                 text not null default 'pending'
                           check (result in ('pending', 'hit', 'miss', 'push', 'void')),
    profit_units           numeric(8, 4),
    settled_at             timestamptz,
    unique nulls not distinct (game_id, market, outcome, player_id, point, bookmaker)
);

create index if not exists plays_logged_idx on plays (logged_at);

-- Added Dec 16, 2026 (DECISIONS 42, 43). ADD COLUMN IF NOT EXISTS keeps this file safe
-- to rerun on a database that already has the tables.
-- model_prob is the probability the EV uses: the model combined with the market.
alter table projections add column if not exists model_only_prob numeric(6, 5)
    check (model_only_prob between 0 and 1);           -- the model alone, before combining
alter table projections add column if not exists push_prob numeric(6, 5)
    check (push_prob between 0 and 1);                 -- whole-number lines can push
alter table player_projections add column if not exists play_prob numeric(5, 4)
    check (play_prob between 0 and 1);                 -- chance he plays tonight
alter table player_projections add column if not exists stl_mean numeric(6, 2);
alter table player_projections add column if not exists stl_sd numeric(6, 2);
alter table player_projections add column if not exists blk_mean numeric(6, 2);
alter table player_projections add column if not exists blk_sd numeric(6, 2);

-- ---------------------------------------------------------------------------
-- Row-level security
-- ---------------------------------------------------------------------------

alter table teams              enable row level security;
alter table players            enable row level security;
alter table games              enable row level security;
alter table team_game_stats    enable row level security;
alter table player_game_stats  enable row level security;
alter table injury_reports     enable row level security;
alter table lineups            enable row level security;
alter table odds_snapshots     enable row level security;
alter table model_runs         enable row level security;
alter table team_ratings       enable row level security;
alter table player_projections enable row level security;
alter table projections        enable row level security;
alter table plays              enable row level security;

-- Read-only access for the signed-in dashboard user. No insert, update or delete
-- policies exist, so the dashboard cannot change anything. Signed-out visitors
-- (anon) get no rows. odds_snapshots has no policy on purpose.
do $$
declare
    t text;
begin
    foreach t in array array[
        'teams', 'players', 'games', 'team_game_stats', 'player_game_stats',
        'injury_reports', 'lineups', 'model_runs', 'team_ratings',
        'player_projections', 'projections', 'plays'
    ]
    loop
        execute format('drop policy if exists dashboard_read on %I', t);
        execute format('create policy dashboard_read on %I for select to authenticated using (true)', t);
    end loop;
end
$$;

-- Added Dec 16, 2026: usage can pass 1 for a player on the floor a few seconds (37 of
-- 182,000 rows since 2021-22, up to 13.3), so the column takes values up to 999.
alter table player_game_stats alter column usage_pct type numeric(7, 4);
