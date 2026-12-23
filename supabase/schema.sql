-- 포토 정리 에이전트: Supabase 초기 설정
-- Supabase 대시보드 > SQL Editor > New query 에 전체를 붙여 넣고 Run 을 누르세요. 여러 번 실행해도 안전합니다.

-- 1) 사진 정보 (AI 태그, 촬영시각, GPS, 얼굴 특징)
create table if not exists public.photos (
  id          text primary key,
  name        text,
  storage_key text,
  taken_at    double precision,
  gps         jsonb,
  tags        jsonb,
  faces       jsonb,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now()
);

-- 2) 승인 저장 기록 (원본 ↔ 보정본 짝)
create table if not exists public.saved_pairs (
  id           bigint generated always as identity primary key,
  photo_id     text,
  name         text,
  original_key text not null,
  enhanced_key text not null,
  method       text,
  checks       jsonb,
  approved_at  timestamptz not null default now()
);

-- 3) 인물 등록 (얼굴 특징 벡터)
create table if not exists public.people (
  id         bigint generated always as identity primary key,
  name       text not null,
  embedding  jsonb not null,
  created_at timestamptz not null default now()
);

-- 외부(anon 키) 접근 차단: 앱 서버는 service_role 키로만 접근
alter table public.photos      enable row level security;
alter table public.saved_pairs enable row level security;
alter table public.people      enable row level security;

-- 4) 사진 파일 보관함 (비공개)
insert into storage.buckets (id, name, public)
values ('photos', 'photos', false)
on conflict (id) do nothing;
