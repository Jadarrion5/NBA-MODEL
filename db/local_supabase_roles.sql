-- LOCAL TESTING ONLY. Do not run on Supabase: these roles already exist there.
--
-- Recreates the parts of Supabase that schema.sql relies on, so row-level
-- security can be tested on a plain local Postgres:
--   anon          the dashboard's read-only key
--   authenticated a signed-in user (not used yet)
--   service_role  the pipeline's key, bypasses RLS
-- Like Supabase, all three get full table privileges on schema public and the
-- RLS policies decide what each may actually see or change.

do $$
begin
    if not exists (select 1 from pg_roles where rolname = 'anon') then
        create role anon nologin noinherit;
    end if;
    if not exists (select 1 from pg_roles where rolname = 'authenticated') then
        create role authenticated nologin noinherit;
    end if;
    if not exists (select 1 from pg_roles where rolname = 'service_role') then
        create role service_role nologin noinherit bypassrls;
    end if;
end
$$;

grant usage on schema public to anon, authenticated, service_role;
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
alter default privileges in schema public grant all on sequences to anon, authenticated, service_role;
