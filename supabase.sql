create table news_checks (
  id bigint generated always as identity primary key,
  title text, content text not null, source text, url text,
  prediction text not null, confidence numeric,
  created_at timestamptz default now()
);
alter table news_checks enable row level security;  -- only the server's secret key can access
