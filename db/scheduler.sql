-- Run schedule for the daily projections (DECISIONS 34, 56). GitHub's own scheduler delays and
-- drops runs, so Supabase's scheduler (pg_cron) starts the "Daily projections" workflow through
-- the GitHub API instead. GitHub's schedule stays as a once-a-day backup that skips itself.
--
-- Run once in the Supabase SQL Editor. Safe to run again (jobs are replaced by name).
-- Runs start working once the token is stored (step 1); until then the calls fail harmlessly.
-- Full-run times are New York time, checked by the database, so they stay right when the clocks change.

create extension if not exists pg_cron;
create extension if not exists pg_net;

-- 1. The token, stored by the repo owner himself in the SQL Editor as a separate one-line query
--    (so nobody else sees it; Supabase Vault keeps it encrypted; never put it in this file):
--      select vault.create_secret('THE_TOKEN', 'github_actions_token');
--    A fine-grained GitHub token from the account that owns the repo, for the NBA-MODEL
--    repository only, permission "Actions: Read and write".

-- 2. Starts the workflow. mode 'full': odds for every game. mode 'close': props for the games
--    that tip off within 30 minutes, which become the closing lines for the tracker.
create or replace function public.start_projections(mode text default 'full') returns void
language plpgsql security definer set search_path = public as $$
begin
  perform net.http_post(
    url := 'https://api.github.com/repos/Jadarrion5/NBA-MODEL/actions/workflows/daily-projections.yml/dispatches',
    body := jsonb_build_object('ref', 'main', 'inputs', jsonb_build_object('mode', mode)),
    headers := jsonb_build_object(
      'Authorization', 'Bearer ' || (select decrypted_secret from vault.decrypted_secrets
                                     where name = 'github_actions_token'),
      'Accept', 'application/vnd.github+json',
      'X-GitHub-Api-Version', '2022-11-28',
      'User-Agent', 'nba-model-scheduler'
    )
  );
end $$;

-- 3. Near tip-off: a close run only when a game tips off within the next 30 minutes, so no
--    GitHub minutes or odds credits are used on hours without a tip-off.
create or replace function public.start_close_if_tip_soon() returns void
language plpgsql security definer set search_path = public as $$
begin
  if exists (select 1 from games
             where status = 'scheduled'
               and tipoff_utc > now() and tipoff_utc <= now() + interval '30 minutes') then
    perform public.start_projections('close');
  end if;
end $$;

-- 3b. Full runs at set hours New York time (11 AM and 4 PM), whatever the time of year.
create or replace function public.start_full_at_et_hours() returns void
language plpgsql security definer set search_path = public as $$
begin
  if extract(hour from now() at time zone 'America/New_York') in (11, 16) then
    perform public.start_projections('full');
  end if;
end $$;

-- Only the scheduler may call them (not the dashboard's signed-in or anonymous users).
revoke execute on function public.start_projections(text) from public, anon, authenticated;
revoke execute on function public.start_close_if_tip_soon() from public, anon, authenticated;
revoke execute on function public.start_full_at_et_hours() from public, anon, authenticated;

-- 4. The schedule.
-- Full runs: 11:15 AM and 4:15 PM New York time (after the morning and afternoon injury
-- reports). The check runs every hour at :15; the function starts a run only at 11 and 16.
select cron.unschedule(jobname) from cron.job where jobname in ('nba-full-morning', 'nba-full-afternoon');
select cron.schedule('nba-full-runs', '15 * * * *', $$ select public.start_full_at_et_hours() $$);
-- Every 30 minutes (:15 and :45): a close run if a game tips off in the next 30 minutes, so
-- each game gets one about 15 minutes before tip-off, after teams confirm their starters
-- (about 30 minutes before): 7:00 PM games at 6:45, 7:30 PM games at 7:15 (DECISIONS 58).
select cron.schedule('nba-close-check', '15,45 * * * *', $$ select public.start_close_if_tip_soon() $$);

-- To check: select * from cron.job;  last runs: select * from cron.job_run_details order by start_time desc limit 10;
-- GitHub's answer to each call: select * from net._http_response order by created desc limit 5;  (status 204 = started)
