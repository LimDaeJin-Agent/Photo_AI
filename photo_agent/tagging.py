"""기능 5-1: Gemini 비전으로 사진 태그 생성.

설명·장소·분위기·사물 + 분류 기준(주제·환경·성별·나이·테마·계절·시간대).
분류 선택지는 categories.py 에서 가져와 프롬프트에 넣는다.
사용자가 입력한 인물 이름(names)과 얼굴 수(face_count)도 tags 안에 함께 둔다.
"""
from __future__ import annotations

from . import gemini_client
from .categories import CATEGORIES, normalize
from .config import Settings
from .gemini_client import GeminiUnavailable
from .ingest import PhotoItem, open_pil


def _choices(key: str) -> str:
    opts = dict((k, o) for k, _, o in CATEGORIES)[key]
    return "/".join(opts)


TAG_PROMPT = f"""이 사진을 분석해서 아래 JSON 형식으로만 답하세요. 값은 한국어로 짧게 쓰세요.
선택지가 주어진 항목은 반드시 선택지 중 하나만 그대로 쓰세요.
{{
 "caption": "사진 한 문장 설명",
 "place": "장소 종류 (예: 바닷가, 카페, 산, 도심, 집 안, 공원)",
 "subject": "{_choices('subject')}",
 "environment": "{_choices('environment')}",
 "gender": "{_choices('gender')}  (사진 속 사람들의 겉보기 기준)",
 "age": "{_choices('age')}  (사진 속 사람들의 겉보기 기준)",
 "theme": "{_choices('theme')}",
 "scene": ["장면 키워드 2~5개"],
 "mood": ["분위기 키워드 2~4개 (예: 따뜻한, 차분한, 활기찬, 쓸쓸한, 로맨틱한)"],
 "objects": ["눈에 띄는 사물 3~6개"],
 "people_count": 0,
 "season": "{_choices('season')}",
 "time_of_day": "{_choices('time_of_day')}",
 "colors": ["주요 색 2~3개"]
}}"""

TAG_KEYS = ["caption", "place", "subject", "environment", "gender", "age", "theme", "scene", "mood",
            "objects", "people_count", "season", "time_of_day", "colors"]
USER_KEYS = ["names", "face_count"]   # AI 가 아니라 사용자/로컬 분석이 채우는 값 (다시 태그해도 유지)


def tag_image(img, settings: Settings) -> dict | None:
    """PIL 이미지 → 태그 dict. 키가 없거나 실패하면 None."""
    try:
        raw = gemini_client.vision_json(img, TAG_PROMPT, settings)
    except (GeminiUnavailable, ValueError):
        return None
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if not isinstance(raw, dict):
        return None
    return normalize({k: raw.get(k) for k in TAG_KEYS if raw.get(k) is not None})


def tag_photo(item: PhotoItem, settings: Settings) -> dict | None:
    return tag_image(open_pil(item.path), settings)


def merge_tags(old: dict | None, new: dict | None) -> dict:
    """새 AI 태그로 바꾸되, 사용자 입력 값(이름 등)은 지키기."""
    out = dict(new or old or {})
    for k in USER_KEYS:
        if old and k in old:
            out[k] = old[k]
    return out


def has_people(tags: dict | None) -> bool:
    t = tags or {}
    try:
        n = max(int(t.get("people_count") or 0), int(t.get("face_count") or 0))
    except (TypeError, ValueError):
        n = 0
    return n > 0 or bool(t.get("names")) or (t.get("subject") == "인물")


def tags_to_text(tags: dict | None) -> str:
    """검색용 한 줄 요약."""
    if not tags:
        return ""
    parts = []
    for k in ["names"] + TAG_KEYS:
        v = tags.get(k)
        if isinstance(v, list):
            v = ", ".join(map(str, v))
        if v not in (None, "", "알수없음"):
            parts.append(f"{'인물' if k == 'names' else k}={v}")
    return "; ".join(parts)
