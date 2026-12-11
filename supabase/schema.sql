-- Smart Merchandiser Planner: database schema for Supabase (PostgreSQL).
-- Run once in Supabase: Dashboard -> SQL Editor -> New query -> paste -> Run.
-- Safe to re-run: it only creates what is missing and re-creates the policies.
--
-- Users live in Supabase Auth (auth.users). Every saved plan belongs to one user.
-- Row Level Security (RLS) makes the database itself enforce that a signed-in user can
-- only read, change or delete their own plans. Anonymous (not signed-in) access gets nothing.

create table if not exists public.plans (
    id              uuid primary key default gen_random_uuid(),
    user_id         uuid not null default auth.uid() references auth.users (id) on delete cascade,
    name            text not null check (char_length(name) between 1 and 200),
    created_at      timestamptz not null default now(),
    updated_at      timestamptz not null default now(),
    units           text not null default 'km' check (units in ('km', 'mi')),
    params          jsonb not null default '{}'::jsonb,   -- scheduler settings used for the run
    summary         jsonb not null default '{}'::jsonb,   -- headline numbers for the plan list
    input_filename  text,
    input_xlsx_b64  text,                                 -- uploaded store list (base64 .xlsx)
    output_xlsx_b64 text not null,                        -- scheduler output (base64 .xlsx)
    log_text        text,
    -- keep single rows reasonable (~7.5 MB of Excel each)
    constraint plans_input_size  check (input_xlsx_b64 is null or char_length(input_xlsx_b64) <= 10000000),
    constraint plans_output_size check (char_length(output_xlsx_b64) <= 10000000)
);

create index if not exists plans_user_created_idx on public.plans (user_id, created_at desc);

-- keep updated_at current on rename etc.
create or replace function public.plans_touch_updated_at()
returns trigger language plpgsql as $$
begin
    new.updated_at := now();
    new.user_id := old.user_id;      -- a plan can never be moved to another user
    new.created_at := old.created_at;
    return new;
end $$;

drop trigger if exists plans_touch_updated_at on public.plans;
create trigger plans_touch_updated_at
    before update on public.plans
    for each row execute function public.plans_touch_updated_at();

-- ---------- Row Level Security ----------
alter table public.plans enable row level security;

drop policy if exists "plans: read own"   on public.plans;
drop policy if exists "plans: insert own" on public.plans;
drop policy if exists "plans: update own" on public.plans;
drop policy if exists "plans: delete own" on public.plans;

create policy "plans: read own" on public.plans
    for select to authenticated using (user_id = (select auth.uid()));

create policy "plans: insert own" on public.plans
    for insert to authenticated with check (user_id = (select auth.uid()));

create policy "plans: update own" on public.plans
    for update to authenticated using (user_id = (select auth.uid()))
                                with check (user_id = (select auth.uid()));

create policy "plans: delete own" on public.plans
    for delete to authenticated using (user_id = (select auth.uid()));

revoke all on public.plans from anon;
grant select, insert, update, delete on public.plans to authenticated;
