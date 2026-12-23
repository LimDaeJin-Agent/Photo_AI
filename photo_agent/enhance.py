"""기능 3: 자동 보정.

A. 기본 보정 (로컬, 항상): 화이트밸런스 → 노출(감마) → 대비(CLAHE) → 노이즈 → 선명도
B. AI 보정 (Gemini, 키가 있을 때): 기본 보정본을 자연스럽게 리터칭
C. 톤 이식: AI 결과의 '색·톤 변화'만 원본 해상도에 옮겨 디테일 보존
D. 이질감 검사 (guard.py): 탈락하면 기본 보정본을 사용
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from . import gemini_client, guard
from .config import Settings
from .gemini_client import GeminiUnavailable
from .ingest import bgr_to_pil, pil_to_bgr

Progress = Callable[[float, str], None]   # (보정률 0~1, 지금 하는 단계)

AI_PROMPT = """You are a professional photo retoucher. Retouch this photo so it looks naturally better,
as if taken with a better camera in better light.
Allowed: gentle exposure and white-balance correction, natural skin tone, subtle noise reduction,
slight clarity, recovering highlight/shadow detail, pleasing but realistic colors.
Strictly forbidden: changing any face, facial expression, eyes, body shape, pose, hair style,
composition, framing, crop, aspect ratio, background objects, text, or adding/removing anything.
Do not apply filters, stylization, beauty smoothing, or HDR look. Keep it photorealistic.
Return only the edited image."""


@dataclass
class EnhanceResult:
    image: np.ndarray                 # 최종 보정본 (원본 해상도, BGR)
    basic: np.ndarray                 # 기본 보정본
    method: str                       # "ai" | "basic"
    reason: str = ""
    checks: dict = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)


# ---------------- A. 기본 보정 ----------------
def white_balance(bgr: np.ndarray, strength: float = 0.6) -> np.ndarray:
    f = bgr.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0) + 1e-6
    gains = means.mean() / means
    gains = np.clip(1 + strength * (gains - 1), 0.8, 1.25)
    return np.clip(f * gains, 0, 255).astype(np.uint8)


def auto_exposure(bgr: np.ndarray, target: float = 0.47) -> tuple[np.ndarray, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean = float(np.clip(gray.mean() / 255.0, 0.02, 0.98))
    if abs(mean - target) < 0.06:
        return bgr, 1.0
    gamma = float(np.clip(np.log(target) / np.log(mean), 0.6, 1.6))
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(bgr, lut), gamma


def local_contrast(bgr: np.ndarray, clip: float = 1.6, blend: float = 0.6) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    l = cv2.addWeighted(l2, blend, l, 1 - blend, 0)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def estimate_noise(bgr: np.ndarray) -> float:
    """Immerkaer 방식 노이즈 표준편차 추정."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray, -1, k)
    h, w = gray.shape
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)))


def denoise(bgr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 4:
        return bgr
    if bgr.shape[0] * bgr.shape[1] > 4_000_000:
        return cv2.bilateralFilter(bgr, 7, sigma * 4, 7)
    h = float(min(7.0, sigma * 0.8))
    return cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)


def unsharp(bgr: np.ndarray, amount: float = 0.5, sigma: float = 1.2) -> np.ndarray:
    blur = cv2.GaussianBlur(bgr, (0, 0), sigma)
    return cv2.addWeighted(bgr, 1 + amount, blur, -amount, 0)


def basic_enhance(bgr: np.ndarray, progress: Progress | None = None,
                  span: tuple[float, float] = (0.0, 1.0)) -> tuple[np.ndarray, list[str]]:
    """기본 보정. progress(비율 0~1, 단계 이름)는 span 구간 안에서 보고한다."""
    lo, hi = span
    report = (lambda f, msg: progress(lo + (hi - lo) * f, msg)) if progress else (lambda f, msg: None)
    steps = []
    report(0.0, "화이트밸런스 맞추는 중")
    out = white_balance(bgr)
    steps.append("화이트밸런스")
    report(0.2, "노출 조정 중")
    out, gamma = auto_exposure(out)
    if gamma != 1.0:
        steps.append(f"노출 감마 {gamma:.2f}")
    report(0.4, "대비 살리는 중")
    out = local_contrast(out)
    steps.append("대비(CLAHE)")
    report(0.6, "노이즈 확인 중")
    sigma = estimate_noise(out)
    if sigma >= 4:
        out = denoise(out, sigma)
        steps.append(f"노이즈 제거(σ≈{sigma:.1f})")
    report(0.8, "선명도 높이는 중")
    out = unsharp(out)
    steps.append("선명도")
    report(1.0, "기본 보정 완료")
    return out, steps


# ---------------- C. 톤 이식 ----------------
def transfer_tone(base: np.ndarray, ai: np.ndarray) -> np.ndarray:
    """AI 결과의 저주파(색·톤) 변화만 base 해상도에 더한다."""
    ah, aw = ai.shape[:2]
    base_small = cv2.resize(base, (aw, ah), interpolation=cv2.INTER_AREA).astype(np.float32)
    sigma = max(2.0, min(ah, aw) / 150.0)
    delta = cv2.GaussianBlur(ai.astype(np.float32), (0, 0), sigma) - cv2.GaussianBlur(base_small, (0, 0), sigma)
    delta_full = cv2.resize(delta, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.clip(base.astype(np.float32) + delta_full, 0, 255).astype(np.uint8)


# ---------------- 전체 ----------------
def _wait_with_progress(fn, progress: Progress | None, lo: float, hi: float, msg: str, tick: float = 0.25):
    """오래 걸리는 호출(fn)을 별도 스레드에서 돌리며, 끝날 때까지 lo→hi 쪽으로 천천히 다가가게 보고한다."""
    if progress is None:
        return fn()
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(fn)
        pct, start = lo, time.monotonic()
        while True:
            try:
                return fut.result(timeout=tick)
            except FutureTimeout:
                pct += (hi - pct) * 0.08          # 끝을 모르므로 목표에 점점 가까워지기만 한다
                progress(pct, f"{msg} ({time.monotonic() - start:.0f}초)")


def enhance(bgr: np.ndarray, settings: Settings, use_ai: bool = True, extra_request: str = "",
            progress: Progress | None = None) -> EnhanceResult:
    """progress(비율 0~1, 단계 이름) 로 사진 1장의 보정률을 알린다."""
    done = (lambda msg: progress(1.0, msg)) if progress else (lambda msg: None)
    ai_on = settings.has_gemini and use_ai
    basic, steps = basic_enhance(bgr, progress, (0.0, 0.3 if ai_on else 0.95))
    if not settings.has_gemini:
        done("완료 — 기본 보정")
        return EnhanceResult(basic, basic, "basic", "Gemini 키 없음 — 기본 보정만 적용", steps=steps)
    if not use_ai:
        done("완료 — 기본 보정")
        return EnhanceResult(basic, basic, "basic", "AI 보정 꺼짐 — 기본 보정만 적용", steps=steps)

    prompt = AI_PROMPT + (f"\nUser request (apply only if it does not break the rules above): {extra_request}"
                          if extra_request.strip() else "")
    try:
        ai_pil = _wait_with_progress(lambda: gemini_client.edit_image(bgr_to_pil(basic), prompt, settings),
                                     progress, 0.3, 0.85, "AI 리터칭 중")
    except GeminiUnavailable as e:
        done("완료 — 기본 보정 (AI 실패)")
        return EnhanceResult(basic, basic, "basic", f"AI 보정 실패 — 기본 보정만 적용 ({e})", steps=steps)
    ai = pil_to_bgr(ai_pil)

    if progress:
        progress(0.88, "이질감 검사 중")
    base_small = cv2.resize(basic, (ai.shape[1], ai.shape[0]), interpolation=cv2.INTER_AREA) \
        if abs(basic.shape[1] / basic.shape[0] - ai.shape[1] / ai.shape[0]) <= 0.03 else basic
    g = guard.check(base_small, ai, settings)
    if not g.passed:
        done("완료 — 기본 보정 (AI 결과 폐기)")
        return EnhanceResult(basic, basic, "basic", f"AI 결과 폐기: {g.reason}", g.checks, steps)

    if progress:
        progress(0.94, "원본 해상도로 톤 옮기는 중")
    final = transfer_tone(basic, ai)
    steps.append("AI 리터칭(톤 이식)")
    done("완료 — AI 보정")
    return EnhanceResult(final, basic, "ai", "AI 보정 적용 (이질감 검사 통과)", g.checks, steps)
