"""기능 5-3: 자연어 테마 검색.

1) 질문에 등록 인물 이름이 있으면 얼굴 매칭으로 후보를 좁힌다.
2) 나머지 조건은 Gemini 가 사진별 태그 목록을 읽고 맞는 id 를 고른다.
3) 키가 없거나 실패하면 키워드 일치 점수로 찾는다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from . import gemini_client
from .config import Settings
from .gemini_client import GeminiUnavailable
from .people import load_people, people_in_photo
from .tagging import tags_to_text

STOPWORDS = {"사진", "사진들", "보여줘", "보여", "찾아줘", "찾아", "줘", "있는", "나온", "나오는", "찍은",
             "모두", "전부", "좀", "같은", "느낌", "분위기", "분위기의", "그리고", "또는"}
SUFFIXES = ["에서의", "에서", "으로", "이랑", "하고", "까지", "부터", "에게", "의", "이", "가", "을", "를",
            "은", "는", "에", "로", "과", "와", "랑", "인", "한", "적인", "스러운"]

SEARCH_PROMPT = """당신은 사진 검색기입니다. 사용자 요청에 맞는 사진만 고르세요.
요청: "{query}"

사진 목록 (id | 촬영일 | GPS | 태그):
{rows}

규칙: 태그·설명·GPS·촬영일을 근거로 요청 조건을 만족하는 사진만 고르세요. 애매하면 제외.
JSON으로만 답하세요: {{"ids": ["..."], "reason": "한 문장 근거"}}"""


@dataclass
class SearchResult:
    ids: list[str]
    method: str          # "gemini" | "keyword" | "people"
    note: str = ""


def _tokens(query: str) -> list[str]:
    out = []
    for raw in re.split(r"[\s,.!?]+", query):
        t = raw.strip()
        for suf in SUFFIXES:
            if len(t) > len(suf) + 1 and t.endswith(suf):
                t = t[: -len(suf)]
                break
        if t and t not in STOPWORDS and len(t) >= 1:
            out.append(t)
    return out


def _record_text(rec: dict) -> str:
    return f"{rec.get('name', '')} {tags_to_text(rec.get('tags'))}".lower()


def keyword_search(query: str, records: list[dict]) -> list[str]:
    toks = [t.lower() for t in _tokens(query)]
    scored = []
    for rec in records:
        text = _record_text(rec)
        score = sum(1 for t in toks if t in text)
        if score:
            scored.append((score, rec["id"]))
    scored.sort(key=lambda x: -x[0])
    return [pid for _, pid in scored]


def _row(rec: dict) -> str:
    date = datetime.fromtimestamp(rec["taken_at"]).strftime("%Y-%m-%d") if rec.get("taken_at") else "-"
    gps = f"{rec['gps'][0]:.4f},{rec['gps'][1]:.4f}" if rec.get("gps") else "-"
    return f"{rec['id']} | {date} | {gps} | {tags_to_text(rec.get('tags')) or rec.get('name', '')}"


def search(query: str, records: list[dict], settings: Settings, max_rows: int = 400) -> SearchResult:
    query = query.strip()
    if not query:
        return SearchResult([r["id"] for r in records], "all")

    # 1) 인물: 사용자가 사진마다 적은 이름(tags.names) + 얼굴 등록 인물
    people = load_people(settings)
    typed = {n for r in records for n in ((r.get("tags") or {}).get("names") or [])}
    named = [n for n in sorted(set(people) | typed, key=len, reverse=True) if n and n in query]
    cands = records
    if named:
        def who(r: dict) -> set[str]:
            found = set((r.get("tags") or {}).get("names") or [])
            if people and r.get("faces"):
                found |= set(people_in_photo(r["faces"], settings, people))
            return found
        cands = [r for r in records if set(named) <= who(r)]
        rest = query
        for n in named:
            rest = rest.replace(n, " ")
        if not _tokens(rest):
            return SearchResult([r["id"] for r in cands], "people", f"인물: {', '.join(named)}")
    if not cands:
        return SearchResult([], "people", f"{', '.join(named)} 이(가) 나온 사진이 없습니다.")

    # 2) Gemini
    if settings.has_gemini and any(r.get("tags") for r in cands):
        rows = "\n".join(_row(r) for r in cands[:max_rows])
        try:
            ans = gemini_client.text_json(SEARCH_PROMPT.format(query=query, rows=rows), settings)
            valid = {r["id"] for r in cands}
            ids = [i for i in (ans.get("ids") or []) if i in valid]
            return SearchResult(ids, "gemini", ans.get("reason", ""))
        except (GeminiUnavailable, AttributeError, ValueError):
            pass

    # 3) 키워드
    return SearchResult(keyword_search(query, cands), "keyword", "AI 없이 태그·파일명 키워드로 찾았습니다.")
