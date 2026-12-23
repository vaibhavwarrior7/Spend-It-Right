-- Run this once in Supabase Dashboard -> SQL Editor -> New query -> Run
-- Creates all 5 tables for Spend It Right (permanent cloud storage across Render redeploys).

create table if not exists public.creators (
  creator_id text primary key,
  name text,
  followers bigint,
  band text,
  price_per_post integer,
  usual_views double precision,
  pred_views double precision,
  low_views double precision,
  high_views double precision,
  risk_tier text,
  audit_reason text,
  updated_at timestamptz default now()
);

create table if not exists public.plans (
  id bigserial primary key,
  session_id text,
  brand text,
  plan_date text,
  budget integer,
  spent integer,
  creators_count integer,
  expected_views bigint,
  low_views bigint,
  high_views bigint,
  toggles_json jsonb,
  plan_json jsonb,
  created_at timestamptz default now()
);

create table if not exists public.decisions (
  id bigserial primary key,
  session_id text,
  plan_id bigint,
  status text,
  note text,
  brand text,
  budget integer,
  spent integer,
  creators_count integer,
  expected_views bigint,
  decided_at text
);

create table if not exists public.analyzed_links (
  id bigserial primary key,
  session_id text,
  input_url text,
  channel_id text,
  channel_name text,
  source text,
  followers bigint,
  band text,
  usual_views bigint,
  expected_views bigint,
  low_views bigint,
  high_views bigint,
  momentum text,
  risk_tier text,
  result_json jsonb,
  analyzed_at timestamptz default now()
);

create table if not exists public.chat_messages (
  id bigserial primary key,
  session_id text,
  user_message text,
  ai_answer text,
  ai_mode text,
  plan_updated boolean default false,
  tokens_in integer default 0,
  tokens_out integer default 0,
  cost_inr double precision default 0,
  created_at timestamptz default now()
);
