"""db/schema.sql on a real (local) Postgres: structure, constraints, RLS and the closing-line view.

All rows here are made-up test fixtures inside rolled-back transactions. Team ids 1 and 2
are deliberately not real NBA ids.
"""

from pathlib import Path

import pytest

from conftest import SCHEMA

TABLES = [
    "teams", "players", "games", "team_game_stats", "player_game_stats",
    "injury_reports", "lineups", "odds_snapshots", "model_runs", "team_ratings",
    "player_projections", "projections", "plays",
]

SEED = """
insert into teams (team_id, abbreviation, city, name, conference) values
  (1, 'TSA', 'Test City A', 'Alphas', 'East'),
  (2, 'TSB', 'Test City B', 'Betas', 'West');
insert into players (player_id, full_name) values (100, 'Test Player');
insert into games (game_id, season, season_type, game_date, tipoff_utc, home_team_id, away_team_id, odds_event_id)
  values ('TEST001', '2025-26', 'Regular Season', '2026-01-10', '2026-01-11 00:30:00+00', 1, 2, 'evt1');
"""


def run_rolled_back(pg, body: str, check: bool = True):
    return pg.psql(f"begin; {SEED} {body} rollback;", check=check)


def test_all_tables_exist(pg):
    names = pg.scalar(
        "select string_agg(table_name, ',' order by table_name) from information_schema.tables "
        "where table_schema = 'public' and table_type = 'BASE TABLE'"
    ).split(",")
    assert sorted(names) == sorted(TABLES)


def test_rls_enabled_everywhere(pg):
    off = pg.scalar(
        "select coalesce(string_agg(relname, ','), '') from pg_class c "
        "join pg_namespace n on n.oid = c.relnamespace "
        "where n.nspname = 'public' and c.relkind = 'r' and not c.relrowsecurity"
    )
    assert off == ""


def test_schema_can_be_rerun(pg):
    pg.psql(file=SCHEMA)  # raises if any statement fails the second time


def test_signed_in_user_can_read_dashboard_tables(pg):
    out = run_rolled_back(pg, "set local role authenticated; select count(*) from games;").stdout
    assert out.strip() == "1"


def test_signed_out_visitor_reads_nothing(pg):
    out = run_rolled_back(pg, "set local role anon; select count(*) from games; select count(*) from plays;").stdout
    assert out.split() == ["0", "0"]


def test_dashboard_cannot_read_raw_odds(pg):
    out = run_rolled_back(pg, """
        insert into odds_snapshots (event_id, game_id, snapshot_at, bookmaker, market, outcome, price_decimal)
          values ('evt1', 'TEST001', '2026-01-10 20:00+00', 'bookA', 'h2h', 'Alphas', 1.9);
        set local role authenticated;
        select count(*) from odds_snapshots;
        select count(*) from closing_odds;
    """).stdout.split()
    assert out == ["0", "0"]


@pytest.mark.parametrize("role", ["anon", "authenticated"])
def test_dashboard_roles_cannot_write(pg, role):
    result = run_rolled_back(
        pg,
        f"set local role {role}; insert into plays (game_id, market, outcome, bookmaker, price_taken_decimal, model_prob) "
        "values ('TEST001', 'h2h', 'Alphas', 'bookA', 1.9, 0.55);",
        check=False,
    )
    assert result.returncode != 0
    assert "row-level security" in result.stderr


def test_service_role_can_write(pg):
    out = run_rolled_back(pg, """
        set local role service_role;
        insert into plays (game_id, market, outcome, bookmaker, price_taken_decimal, model_prob)
          values ('TEST001', 'h2h', 'Alphas', 'bookA', 1.9, 0.55);
        select count(*) from plays;
    """).stdout
    assert out.strip() == "1"


def test_closing_odds_is_last_snapshot_before_tipoff(pg):
    # Tip-off is 00:30 UTC. The 00:45 snapshot is after tip-off and must be ignored.
    out = run_rolled_back(pg, """
        insert into odds_snapshots (event_id, game_id, snapshot_at, bookmaker, market, outcome, point, price_decimal) values
          ('evt1', 'TEST001', '2026-01-10 15:00+00', 'bookA', 'spreads', 'Alphas', -3.5, 1.91),
          ('evt1', 'TEST001', '2026-01-11 00:20+00', 'bookA', 'spreads', 'Alphas', -4.5, 1.87),
          ('evt1', 'TEST001', '2026-01-11 00:45+00', 'bookA', 'spreads', 'Alphas', -9.5, 1.50);
        select point || '|' || price_decimal from closing_odds where market = 'spreads';
    """).stdout.split()
    assert out == ["-4.50|1.8700"]


def test_odds_upsert_key_treats_null_point_as_equal(pg):
    # h2h has no point. Without NULLS NOT DISTINCT a rerun would store duplicates.
    result = run_rolled_back(pg, """
        insert into odds_snapshots (event_id, game_id, snapshot_at, bookmaker, market, outcome, price_decimal)
          values ('evt1', 'TEST001', '2026-01-10 20:00+00', 'bookA', 'h2h', 'Alphas', 1.9);
        insert into odds_snapshots (event_id, game_id, snapshot_at, bookmaker, market, outcome, price_decimal)
          values ('evt1', 'TEST001', '2026-01-10 20:00+00', 'bookA', 'h2h', 'Alphas', 1.9);
    """, check=False)
    assert result.returncode != 0
    assert "duplicate key" in result.stderr


@pytest.mark.parametrize("bad", [
    "insert into projections (run_id, game_id, market, outcome, model_prob) "
    "select run_id, 'TEST001', 'h2h', 'Alphas', 1.2 from model_runs;",
    "insert into odds_snapshots (event_id, snapshot_at, bookmaker, market, outcome, price_decimal) "
    "values ('evt1', now(), 'bookA', 'h2h', 'Alphas', 0.9);",
    "insert into games (game_id, season, season_type, game_date, home_team_id, away_team_id) "
    "values ('TEST002', '2025', 'Regular Season', '2026-01-12', 1, 2);",
    "insert into games (game_id, season, season_type, game_date, home_team_id, away_team_id) "
    "values ('TEST003', '2025-26', 'Regular Season', '2026-01-12', 1, 1);",
])
def test_check_constraints_reject_bad_values(pg, bad):
    setup = "insert into model_runs (run_kind, data_cutoff, model_version) values ('backtest', now(), 'test');"
    result = run_rolled_back(pg, setup + bad, check=False)
    assert result.returncode != 0
    assert "violates check constraint" in result.stderr


def test_added_columns_exist(pg):
    cols = pg.scalar(
        "select string_agg(table_name || '.' || column_name, ',' order by 1) from information_schema.columns "
        "where table_schema = 'public' and column_name in ('model_only_prob', 'push_prob', 'play_prob', 'stl_mean', 'blk_sd')")
    assert set(cols.split(",")) == {"player_projections.blk_sd", "player_projections.play_prob",
                                    "player_projections.stl_mean", "projections.model_only_prob",
                                    "projections.push_prob"}


SCHEDULER = Path(__file__).parents[1] / "db" / "scheduler.sql"

# Supabase-only parts replaced by stand-ins: the GitHub call is recorded, cron jobs are listed.
SCHEDULER_STUBS = """
create schema if not exists net; create schema if not exists vault; create schema if not exists cron;
create table if not exists net.calls (url text, body jsonb, headers jsonb);
create or replace function net.http_post(url text, body jsonb, headers jsonb) returns bigint
  language sql as $$ insert into net.calls values (url, body, headers); select 1::bigint $$;
create table if not exists vault.secrets (secret text, name text);
create or replace view vault.decrypted_secrets as select secret as decrypted_secret, name from vault.secrets;
create or replace function vault.create_secret(s text, n text) returns void
  language sql as $$ insert into vault.secrets values (s, n) $$;
create table if not exists cron.jobs (name text primary key, schedule text, command text);
create or replace view cron.job as select name as jobname from cron.jobs;
create or replace function cron.unschedule(n text) returns boolean language sql as $$
  delete from cron.jobs where name = n; select true $$;
create or replace function cron.schedule(n text, s text, c text) returns bigint language sql as $$
  insert into cron.jobs values (n, s, c) on conflict (name) do update set schedule = excluded.schedule; select 1::bigint $$;
"""


def test_scheduler_starts_a_close_run_only_when_a_game_tips_soon(pg):
    sql = SCHEDULER.read_text(encoding="utf-8").replace("create extension if not exists pg_cron;", "") \
        .replace("create extension if not exists pg_net;", "")
    out = pg.psql(f"""begin; {SCHEDULER_STUBS}
        select cron.schedule('nba-full-morning', '15 16 * * *', 'old');   -- left by the first version
        {sql} {SEED}
        select vault.create_secret('test-token', 'github_actions_token');
        update games set status = 'scheduled', tipoff_utc = now() + interval '45 minutes';
        select public.start_close_if_tip_soon();
        select 'after_45:' || count(*) from net.calls;
        update games set tipoff_utc = now() + interval '20 minutes';
        select public.start_close_if_tip_soon();
        select 'after_20:' || count(*) from net.calls;
        select 'call:' || (body->'inputs'->>'mode') || ' ' || url || ' ' || (headers->>'Authorization') from net.calls;
        select 'jobs:' || string_agg(name || '=' || schedule, ',' order by name) from cron.jobs;
        set local role authenticated;
        select public.start_projections('full');
        rollback;""", check=False)
    text = out.stdout + out.stderr
    assert "after_45:0" in text and "after_20:1" in text
    assert "call:close https://api.github.com/repos/Jadarrion5/NBA-MODEL/actions/workflows/daily-projections.yml/dispatches Bearer test-token" in text
    assert "jobs:nba-close-check=15,45 * * * *,nba-full-runs=15 * * * *" in text
    assert "permission denied for function start_projections" in text   # the dashboard user cannot start runs
