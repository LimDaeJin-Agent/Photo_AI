"""보정 강도·요청 반영, Cloudflare AI 보정 연결 테스트 (Cloudflare 호출은 가짜로 대체)."""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from photo_agent import cloudflare_client
from photo_agent.config import get_settings
from photo_agent.enhance import basic_enhance, enhance, parse_style
from photo_agent.gemini_client import GeminiUnavailable
from photo_agent.ingest import bgr_to_pil, pil_to_bgr
from tests.test_modules import scene


def _flat_photo():
    img = cv2.GaussianBlur(scene(1), (0, 0), 1.0)
    return cv2.convertScaleAbs(img, alpha=0.8, beta=20)      # 물 빠진 평범한 사진


def _change(a, b):
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


def test_strength_controls_how_much_changes():
    img = _flat_photo()
    d = [_change(img, basic_enhance(img, strength=s)[0]) for s in (0.0, 0.3, 0.6, 1.0)]
    assert d[0] < d[1] < d[2] < d[3]
    assert d[2] > 8                                       # 기본값(60%)은 눈에 띄게 (피부·하이라이트 보호로 이전보다 절제)


def test_request_words_applied_without_ai():
    img = _flat_photo()
    base = basic_enhance(img, strength=0.6)[0]
    warm = basic_enhance(img, strength=0.6, request="따뜻하게")[0]
    cool = basic_enhance(img, strength=0.6, request="시원하게")[0]
    bright = basic_enhance(img, strength=0.6, request="조금 더 화사하게")[0]
    rb = lambda x: x[:, :, 2].mean() - x[:, :, 0].mean()
    assert rb(warm) > rb(base) > rb(cool)
    assert bright.mean() > base.mean() + 3
    assert parse_style("부드럽고 시원하게") == {"bright": 0, "warm": -1, "sat": 0, "sharp": -1, "contrast": 0,
                                         "skin": 0}
    assert parse_style("아기 피부처럼")["skin"] == 1


def test_ai_editor_choice():
    S = get_settings(gemini_api_key="g", cloudflare_account_id="a", cloudflare_api_token="t")
    assert S.ai_editor == "cloudflare"
    assert get_settings(gemini_api_key="g", ai_provider="gemini", cloudflare_account_id="a",
                        cloudflare_api_token="t").ai_editor == "gemini"
    assert get_settings(gemini_api_key="g").ai_editor == "gemini"
    assert get_settings().ai_editor is None


def test_cloudflare_sizes_keep_aspect_and_match_input():
    small = cloudflare_client.input_image(Image.new("RGB", (4000, 3000)))
    assert max(small.size) < 512 and small.width % 16 == 0 and small.height % 16 == 0
    assert abs(small.width / small.height - 4 / 3) < 0.02
    assert cloudflare_client.output_size(*small.size) == small.size     # 결과 = 입력 크기


class _Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text
        self.headers = {"content-type": "application/json"}
        self.content = b""

    def json(self):
        return self._payload


def _b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def CF(tmp_path):
    return get_settings(root=tmp_path, cloudflare_account_id="acc", cloudflare_api_token="tok")


def test_cloudflare_request_and_tone_transfer(CF, monkeypatch):
    sent = {}

    def fake_post(url, headers, data, files, timeout):
        sent.update(url=url, headers=headers, data=data, files=files)
        src = Image.open(io.BytesIO(files["input_image_0"][1])).convert("RGB")
        out = src.resize((int(data["width"]), int(data["height"])))
        warm = pil_to_bgr(out).astype(np.float32)
        warm[:, :, 2] += 18                                # AI 가 따뜻하게 만든 것처럼
        return _Resp(payload={"success": True, "result": {"image": _b64_png(bgr_to_pil(np.clip(warm, 0, 255).astype(np.uint8)))}})

    import httpx
    monkeypatch.setattr(httpx, "post", fake_post)
    img = scene(5, 960, 1280)
    res = enhance(img, CF, strength=0.6, extra_request="따뜻하게")
    assert res.method == "ai", res.reason
    assert res.image.shape == img.shape                     # 원본 해상도 유지
    assert "flux-2-klein-4b" in sent["url"] and "/accounts/acc/ai/run/" in sent["url"]
    assert sent["headers"]["Authorization"] == "Bearer tok"
    assert "warmer" in sent["data"]["prompt"]
    w_in, h_in = Image.open(io.BytesIO(sent["files"]["input_image_0"][1])).size
    assert max(w_in, h_in) < 512                            # Cloudflare 입력 제한
    rb = lambda x: x[:, :, 2].mean() - x[:, :, 0].mean()
    assert rb(res.image) > rb(res.basic) + 5                # AI 의 색 변화가 옮겨짐


def test_cloudflare_changed_picture_is_rejected(CF, monkeypatch):
    import httpx
    other = bgr_to_pil(scene(99))
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(payload={"result": {"image": _b64_png(other)}}))
    res = enhance(scene(5), CF)
    assert res.method == "basic" and "폐기" in res.reason


def test_cloudflare_quota_message(CF, monkeypatch):
    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(status=429, text="daily neurons exceeded"))
    with pytest.raises(GeminiUnavailable, match="무료 사용량"):
        cloudflare_client.edit_image(bgr_to_pil(scene(1)), "x", CF)
    res = enhance(scene(1), CF)
    assert res.method == "basic" and "무료 사용량" in res.reason
