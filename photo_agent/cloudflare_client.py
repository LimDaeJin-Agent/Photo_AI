"""Cloudflare Workers AI 로 AI 보정 (FLUX.2 [klein], 무료: 하루 10,000 Neurons ≈ 80~100장).

호출: POST https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/{MODEL}
      Authorization: Bearer {API_TOKEN}, multipart/form-data
      prompt, input_image_0 (512x512 보다 작아야 함), width, height (256~1920)
응답: {"result": {"image": "<base64>"}, "success": true}

입력이 512px 미만으로 제한되므로, 결과는 enhance.transfer_tone 으로 '색·톤 변화만' 원본 해상도에 옮긴다.
"""
from __future__ import annotations

import base64
import io

from PIL import Image

from .config import Settings
from .gemini_client import GeminiUnavailable as AIUnavailable

API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
INPUT_MAX_SIDE = 496        # "512x512 보다 작아야" → 여유를 둔 16의 배수
# 실험 결과(2026-12-23): 결과 크기를 1024 로 키우면 FLUX 가 사진을 '다시 그려' 구도·얼굴이 바뀐다
# (구조 유사도 0.49~0.76). 입력과 같은 크기로 받으면 구도가 유지된다 (0.95).


def _round16(v: float) -> int:
    return int(max(256, min(1920, (int(v) // 16) * 16)))


def input_image(img: Image.Image) -> Image.Image:
    """Cloudflare 에 보낼 크기(긴 변 496, 16의 배수)로 줄인 사진."""
    small = img.copy()
    small.thumbnail((INPUT_MAX_SIDE, INPUT_MAX_SIDE), Image.Resampling.LANCZOS)
    w, h = (small.width // 16) * 16, (small.height // 16) * 16
    return small.crop((0, 0, max(16, w), max(16, h)))


def output_size(w: int, h: int) -> tuple[int, int]:
    """결과 크기 = 입력과 같은 크기 (최소 256)."""
    return _round16(w), _round16(h)


def _png_bytes(small: Image.Image) -> bytes:
    buf = io.BytesIO()
    small.save(buf, format="PNG")
    return buf.getvalue()


def _extract_image(resp) -> Image.Image:
    ctype = resp.headers.get("content-type", "")
    if ctype.startswith("image/"):
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    data = resp.json()
    if not data.get("success", True):
        raise AIUnavailable(f"Cloudflare 오류: {data.get('errors')}")
    res = data.get("result", data)
    b64 = res.get("image") if isinstance(res, dict) else None
    if not b64:
        raise AIUnavailable("Cloudflare 응답에 이미지가 없습니다.")
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def edit_image(img: Image.Image, prompt: str, settings: Settings, timeout: float = 120.0) -> Image.Image:
    """사진과 지시문을 보내 편집된 사진을 받는다. 실패하면 AIUnavailable."""
    if not settings.has_cloudflare:
        raise AIUnavailable("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN 이 없습니다.")
    import httpx
    small = input_image(img)
    w, h = output_size(*small.size)
    url = API.format(account=settings.cloudflare_account_id, model=settings.cloudflare_image_model)
    try:
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {settings.cloudflare_api_token}"},
            data={"prompt": prompt, "width": str(w), "height": str(h)},
            files={"input_image_0": ("photo.png", _png_bytes(small), "image/png")},
            timeout=timeout,
        )
    except httpx.HTTPError as e:
        raise AIUnavailable(f"Cloudflare 연결 실패: {e}") from e
    if resp.status_code != 200:
        detail = resp.text[:300]
        if resp.status_code == 429 or "neuron" in detail.lower() or "quota" in detail.lower():
            raise AIUnavailable("오늘의 무료 사용량을 다 썼습니다 (매일 오전 9시 초기화).")
        raise AIUnavailable(f"Cloudflare 오류 {resp.status_code}: {detail}")
    return _extract_image(resp)
