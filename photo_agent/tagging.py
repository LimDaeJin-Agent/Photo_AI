"""기능 5-1: Gemini 비전으로 사진 태그(장소·분위기·사물·인물 수·설명) 생성."""
from __future__ import annotations

from . import gemini_client
from .config import Settings
from .gemini_client import GeminiUnavailable
from .ingest import PhotoItem, open_pil

TAG_PROMPT = """이 사진을 분석해서 아래 JSON 형식으로만 답하세요. 값은 한국어로 짧게 쓰세요.
{
 "caption": "사진 한 문장 설명",
 "place": "장소 종류 (예: 바닷가, 카페, 산, 도심, 집 안, 공원)",
 "scene": ["장면 키워드 2~5개"],
 "mood": ["분위기 키워드 2~4개 (예: 따뜻한, 차분한, 활기찬, 쓸쓸한, 로맨틱한)"],
 "objects": ["눈에 띄는 사물 3~6개"],
 "people_count": 0,
 "season": "봄/여름/가을/겨울/알수없음",
 "time_of_day": "아침/낮/저녁/밤/알수없음",
 "colors": ["주요 색 2~3개"]
}"""

TAG_KEYS = ["caption", "place", "scene", "mood", "objects", "people_count", "season", "time_of_day", "colors"]


def tag_photo(item: PhotoItem, settings: Settings) -> dict | None:
    """태그 dict. 키가 없거나 실패하면 None."""
    try:
        raw = gemini_client.vision_json(open_pil(item.path), TAG_PROMPT, settings)
    except (GeminiUnavailable, ValueError):
        return None
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if not isinstance(raw, dict):
        return None
    return {k: raw.get(k) for k in TAG_KEYS if raw.get(k) is not None}


def tags_to_text(tags: dict | None) -> str:
    """검색용 한 줄 요약."""
    if not tags:
        return ""
    parts = []
    for k in TAG_KEYS:
        v = tags.get(k)
        if isinstance(v, list):
            v = ", ".join(map(str, v))
        if v not in (None, "", "알수없음"):
            parts.append(f"{k}={v}")
    return "; ".join(parts)
