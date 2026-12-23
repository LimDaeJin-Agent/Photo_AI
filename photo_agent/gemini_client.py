"""Gemini 호출 공통: 이미지 편집(이미지 → 이미지), 비전 JSON 응답, 텍스트 JSON 응답.

키가 없거나 호출이 실패하면 GeminiUnavailable 을 던지고, 호출한 쪽이 로컬 기능으로 대체한다.
"""
from __future__ import annotations

import io
import json
import re
import time

from PIL import Image

from .config import Settings


class GeminiUnavailable(RuntimeError):
    pass


_client_cache: dict[str, object] = {}


def _client(settings: Settings):
    if not settings.has_gemini:
        raise GeminiUnavailable("GEMINI_API_KEY 가 .env 에 없습니다.")
    return make_client(settings)


def make_client(settings: Settings):
    key = (settings.gemini_api_key, settings.gemini_base_url, settings.gemini_api_version)
    if key not in _client_cache:
        from google import genai
        from google.genai import types
        opts = {"api_version": settings.gemini_api_version}
        if settings.gemini_base_url:
            opts["base_url"] = settings.gemini_base_url
        _client_cache[key] = genai.Client(api_key=settings.gemini_api_key,
                                          http_options=types.HttpOptions(**opts))
    return _client_cache[key]


def _shrink(img: Image.Image, max_side: int) -> Image.Image:
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def _retry(fn, tries: int = 3):
    last = None
    for i in range(tries):
        try:
            return fn()
        except GeminiUnavailable:
            raise
        except Exception as e:  # 네트워크·일시 오류
            last = e
            msg = str(e)
            # 권한·모델 없음·잘못된 요청은 다시 해도 같으므로 바로 포기
            if any(s in msg for s in ("400", "401", "403", "404", "access_denied", "not available")):
                break
            time.sleep(1.5 * (i + 1))
    raise GeminiUnavailable(f"Gemini 호출 실패: {last}")


def _parse_json(text: str):
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


def edit_image(img: Image.Image, prompt: str, settings: Settings) -> Image.Image:
    """사진과 지시문을 보내 편집된 사진을 받는다."""
    from google.genai import types
    client = _client(settings)
    src = _shrink(img, settings.edit_max_side)

    def call():
        resp = client.models.generate_content(
            model=settings.image_model,
            contents=[prompt, src],
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
        for cand in resp.candidates or []:
            for part in (cand.content.parts if cand.content else []) or []:
                if part.inline_data and part.inline_data.data:
                    return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
        raise RuntimeError("응답에 이미지가 없습니다.")

    return _retry(call)


def vision_json(img: Image.Image, prompt: str, settings: Settings) -> dict:
    from google.genai import types
    client = _client(settings)
    src = _shrink(img, settings.tag_max_side)

    def call():
        resp = client.models.generate_content(
            model=settings.vision_model,
            contents=[prompt, src],
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
        )
        return _parse_json(resp.text)

    return _retry(call)


def text_json(prompt: str, settings: Settings):
    from google.genai import types
    client = _client(settings)

    def call():
        resp = client.models.generate_content(
            model=settings.vision_model,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
        )
        return _parse_json(resp.text)

    return _retry(call)
