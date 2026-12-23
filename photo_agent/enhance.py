"""기능 3: 자동 보정.

A. 기본 보정 (로컬, 무료, 항상): 화이트밸런스 → 레벨 → 노출 → 대비 → 자연 채도·색온도 → 노이즈 → 선명도
   보정 강도(0~100%)와 '화사하게·따뜻하게·선명하게' 같은 요청을 반영
B. AI 보정 (Cloudflare FLUX.2 또는 Gemini, 키가 있을 때): 기본 보정본을 자연스럽게 리터칭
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

# FLUX.2 용: 짧고 구체적인 편집 지시가 더 잘 듣는다
FLUX_PROMPT = ("Professionally retouch this exact photo. Keep the same composition, framing, people, faces, "
               "expressions, poses and every object exactly as they are. Only improve lighting, exposure, "
               "white balance, color and clarity so it looks like a high-quality photo taken with a better "
               "camera. Photorealistic, natural, no stylization, no added or removed objects.")

STYLE_EN = {"bright": ("brighter and airier", "darker and moodier"),
            "warm": ("warmer golden tones", "cooler blue tones"),
            "sat": ("more vivid colors", "softer muted colors"),
            "sharp": ("crisper details", "softer gentle look"),
            "contrast": ("more contrast and depth", "lower contrast, flatter light"),
            "skin": ("smooth, soft, clear skin while keeping natural skin texture", "natural skin texture")}


def _style_hint(style: dict[str, float]) -> str:
    hints = []
    for k, v in style.items():
        if abs(v) >= 0.3 and k in STYLE_EN:
            hints.append(("slightly " if abs(v) < 0.7 else "") + STYLE_EN[k][0 if v > 0 else 1])
    return (" Make it " + ", ".join(hints) + ".") if hints else ""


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


def tone_curve(x: np.ndarray, k: float) -> np.ndarray:
    """밝기 곡선 (x: 0~1). k>0 밝게: 어두운·중간 톤을 올리고 밝은 부분은 거의 그대로 (하이라이트 보호).
    k<0 어둡게: 중간·밝은 톤을 내리고 어두운 부분은 지킨다. |k|≤2.5 에서 단조 증가."""
    if k >= 0:
        return x + k * x * (1 - x) ** 2
    return x + k * x * x * (1 - x)


def _apply_L(bgr: np.ndarray, fn, chroma_follow: float = 0.0) -> np.ndarray:
    """밝기(L)를 바꾼다. chroma_follow>0 이면 밝아진 만큼 색(a, b)도 조금 따라가게 해서
    밝게 했을 때 피부가 창백(회색빛)해지지 않게 한다. 0 이면 색은 그대로."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0
    L2 = np.clip(fn(L), 0, 1)
    if chroma_follow > 0:
        ratio = np.clip(((L2 + 0.05) / (L + 0.05)) ** chroma_follow, 0.85, 1.35)
        lab[:, :, 1] = 128 + (lab[:, :, 1] - 128) * ratio
        lab[:, :, 2] = 128 + (lab[:, :, 2] - 128) * ratio
    lab[:, :, 0] = L2 * 255.0
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def auto_exposure(bgr: np.ndarray, target: float = 0.47, tolerance: float = 0.06) -> tuple[np.ndarray, float]:
    """평균 밝기가 target 이 되도록 tone_curve 의 k 를 찾는다. 반환 (사진, k) — k=0 이면 그대로."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32) / 255.0
    small = cv2.resize(L, (0, 0), fx=0.25, fy=0.25) if min(L.shape) > 400 else L
    mean = float(small.mean())
    if abs(mean - target) < tolerance:
        return bgr, 0.0
    lo, hi = (0.0, 2.5) if mean < target else (-2.5, 0.0)
    for _ in range(25):                                   # 이분 탐색
        k = (lo + hi) / 2
        if tone_curve(small, k).mean() < target:
            lo = k
        else:
            hi = k
    k = round((lo + hi) / 2, 3)
    return _apply_L(bgr, lambda x: tone_curve(x, k), chroma_follow=0.6), k


def local_contrast(bgr: np.ndarray, clip: float = 1.6, blend: float = 0.6,
                   mask: np.ndarray | None = None) -> np.ndarray:
    """밝기(L)에 CLAHE. mask(피부) 영역은 약하게 → 피부 결이 거칠어지지 않게."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l).astype(np.float32)
    w = np.full(l.shape, blend, np.float32) if mask is None else blend * (1 - 0.8 * mask)
    l = np.clip(l2 * w + l.astype(np.float32) * (1 - w), 0, 255).astype(np.uint8)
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


def unsharp(bgr: np.ndarray, amount: float = 0.5, sigma: float = 1.2, mask: np.ndarray | None = None) -> np.ndarray:
    """밝기(L)만 선명하게. 아주 작은 차이(노이즈·피부 결)는 덜 키우고, mask(피부)에서는 약하게."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    detail = L - cv2.GaussianBlur(L, (0, 0), sigma)
    gate = np.clip((np.abs(detail) - 1.5) / 4.0, 0, 1)          # 1.5 이하 미세한 떨림은 그대로
    w = amount * gate if mask is None else amount * gate * (1 - 0.85 * mask)
    lab[:, :, 0] = np.clip(L + w * detail, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def auto_levels(bgr: np.ndarray, strength: float) -> np.ndarray:
    """밝기(L) 범위를 펼쳐 흐릿한(물 빠진) 느낌을 없앤다. 이미 밝은 사진은 위쪽을 늘리지 않아
    하이라이트(피부 빛 반사)가 하얗게 날아가지 않는다. 색(a, b)은 건드리지 않는다."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    lo, hi = np.percentile(L, (0.5, 99.7))
    hi = max(hi, 235.0) if hi > 225 else hi                     # 밝은 부분이 이미 있으면 거의 그대로
    if hi - lo < 30:
        return bgr
    stretched = np.clip((L.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
    lab[:, :, 0] = np.clip(L * (1 - strength) + stretched * strength, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def vibrance(bgr: np.ndarray, amount: float, mask: np.ndarray | None = None) -> np.ndarray:
    """채도가 낮은 색을 더 많이 올리는 '자연 채도'. mask(피부)는 거의 올리지 않아 피부가 주황색이 되지 않게."""
    if abs(amount) < 1e-3:
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1] / 255.0
    amt = amount if mask is None else amount * (1 - 0.85 * mask)
    s = np.clip(s + amt * s * (1 - s) * 1.6, 0, 1)
    hsv[:, :, 1] = s * 255
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def warmth(bgr: np.ndarray, amount: float) -> np.ndarray:
    """+ 따뜻하게(노랑·빨강 쪽), - 시원하게(파랑 쪽)."""
    if abs(amount) < 1e-3:
        return bgr
    f = bgr.astype(np.float32)
    f[:, :, 2] *= 1 + amount        # R
    f[:, :, 0] *= 1 - amount        # B
    return np.clip(f, 0, 255).astype(np.uint8)


STYLE_WORDS = {
    "bright": (["화사", "밝게", "밝은", "환하게", "환한", "bright"], ["어둡게", "어두운", "차분하게"]),
    "warm": (["따뜻", "따듯", "노을", "warm"], ["시원", "차갑", "청량", "cool"]),
    "sat": (["생생", "선명한 색", "채도", "쨍", "vivid", "화사"], ["흐리게", "빈티지", "담백", "채도 낮"]),
    "sharp": (["선명", "또렷", "sharp", "디테일"], ["부드럽", "뽀샤", "soft"]),
    "contrast": (["대비 강", "대비를 강", "입체", "강렬", "드라마틱", "콘트라스트"],
                 ["대비 약", "대비를 약", "대비를 줄", "플랫"]),
    "skin": (["아기 피부", "아기피부", "피부", "뽀얗", "매끈", "잡티", "뽀샤시"], ["피부결 살", "결 그대로"]),
}


def compute_skin_mask(bgr: np.ndarray, models_dir=None) -> np.ndarray:
    """피부 마스크를 축소본(긴 변 1024)에서 계산해 원래 크기로 키운다 (큰 사진도 빠르게)."""
    from .skin import skin_mask
    h, w = bgr.shape[:2]
    scale = min(1.0, 1024 / max(h, w))
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    m = skin_mask(small, models_dir)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1 else m


def parse_style(request: str) -> dict[str, int]:
    """보정 요청 글에서 키워드로 방향을 읽는다. 예: '조금 더 화사하고 따뜻하게' → bright+1, warm+1, sat+1.
    키워드가 없는 문장은 style_intent.interpret 가 유사도 검색으로 해석한다."""
    text = (request or "").lower()
    out = {}
    for key, (up, down) in STYLE_WORDS.items():
        v = sum(w in text for w in up) - sum(w in text for w in down)
        out[key] = int(np.clip(v, -1, 1))
    return out


def basic_enhance(bgr: np.ndarray, progress: Progress | None = None,
                  span: tuple[float, float] = (0.0, 1.0), strength: float = 0.6,
                  request: str = "", style: dict[str, float] | None = None) -> tuple[np.ndarray, list[str]]:
    """기본 보정 (로컬, 무료).

    strength 0~1: 보정 강도. 0.3 은 은은하게, 0.6 은 확실히 티 나게, 1.0 은 강하게.
    style: 보정 방향 {bright, warm, sat, sharp, contrast} (-1.5~1.5). style_intent.interpret 결과.
           없으면 request 글에서 키워드로 읽는다.
    progress(비율 0~1, 단계 이름)는 span 구간 안에서 보고한다.
    """
    lo, hi = span
    report = (lambda f, msg: progress(lo + (hi - lo) * f, msg)) if progress else (lambda f, msg: None)
    s = float(np.clip(strength, 0.0, 1.0))
    st = {"bright": 0.0, "warm": 0.0, "sat": 0.0, "sharp": 0.0, "contrast": 0.0, "skin": 0.0}
    st.update({k: float(v) for k, v in (style if style is not None else parse_style(request)).items()})
    steps = [f"강도 {round(s * 100)}%"]

    report(0.0, "피부 영역 찾는 중")
    skin = compute_skin_mask(bgr)
    if skin.max() > 0.3:
        steps.append(f"피부 보호 {round(float((skin > 0.5).mean()) * 100)}%")

    report(0.08, "화이트밸런스 맞추는 중")
    out = white_balance(bgr, strength=0.15 + 0.65 * s)
    steps.append("화이트밸런스")

    report(0.15, "밝기 범위 펼치는 중")
    out = auto_levels(out, strength=0.1 + 0.6 * s)
    steps.append("레벨")

    report(0.3, "노출 조정 중 (하이라이트 보호)")
    target = 0.47 + 0.07 * st["bright"]
    out, k_exp = auto_exposure(out, target=target, tolerance=0.06 * (1 - s) + 0.015)
    if k_exp:
        steps.append(f"노출 {k_exp:+.2f}")
    if abs(st["bright"]) >= 0.1:                    # '밝게/어둡게' 요청은 이미 적정 노출이어도 항상 반영
        kb = 0.45 * st["bright"] * (0.5 + 0.5 * s)
        out = _apply_L(out, lambda x: tone_curve(x, kb), chroma_follow=0.6)
        steps.append("밝게" if kb > 0 else "어둡게")

    report(0.45, "대비 살리는 중")
    c = st["contrast"]
    out = local_contrast(out, clip=max(1.0, (1.2 + 1.2 * s) * (1 + 0.4 * c)),
                         blend=float(np.clip(0.15 + 0.55 * s + 0.15 * c, 0.05, 1.0)), mask=skin)
    if c < -0.1:                                              # 대비 약하게: 밝기 곡선을 중간 쪽으로 살짝 모음
        k = min(0.35, 0.2 * -c)
        out = _apply_L(out, lambda x: x * (1 - k) + float(x.mean()) * k)
    steps.append("대비(CLAHE)" + (f" {c:+.1f}" if abs(c) >= 0.1 else ""))

    report(0.6, "색감 다듬는 중")
    vib = 0.02 + 0.33 * s + 0.25 * st["sat"]
    out = vibrance(out, vib, mask=skin)
    steps.append(f"자연 채도 {vib:+.2f}")
    if abs(st["warm"]) >= 0.05:
        warmed = warmth(out, 0.06 * st["warm"])
        m3 = (1 - 0.5 * skin)[:, :, None]                       # 피부는 색온도도 절반만
        out = np.clip(out * (1 - m3) + warmed * m3, 0, 255).astype(np.uint8)
        steps.append("따뜻하게" if st["warm"] > 0 else "시원하게")

    if st["skin"] > 0.05:
        report(0.66, "피부 결 다듬는 중")
        from .skin import smooth_skin
        out = smooth_skin(out, skin, st["skin"] * (0.6 + 0.6 * s))
        steps.append("아기 피부 보정")

    report(0.72, "노이즈 확인 중")
    sigma = estimate_noise(out)
    if sigma >= 4:
        k = 0.3 + 0.7 * s                                   # 강도가 낮으면 노이즈 제거도 살짝만
        out = cv2.addWeighted(denoise(out, sigma), k, out, 1 - k, 0)
        steps.append(f"노이즈 제거(σ≈{sigma:.1f})")

    report(0.86, "선명도 높이는 중")
    amount = (0.1 + 0.9 * s) * (1 + 0.5 * max(0.0, st["sharp"]))
    if st["sharp"] < -0.1:
        k = min(0.4, 0.25 * -st["sharp"])
        soft = cv2.GaussianBlur(out, (0, 0), 2.0)
        out = cv2.addWeighted(out, 1 - k, soft, k, 0)
        steps.append("부드럽게")
    else:
        out = unsharp(out, amount=amount, mask=skin)
        steps.append(f"선명도 {amount:.2f}")
    report(1.0, "기본 보정 완료")
    return out, steps


# ---------------- C. 톤 이식 ----------------
def transfer_tone(base: np.ndarray, ai: np.ndarray, sigma_frac: float = 150.0,
                  skin: np.ndarray | None = None, max_chroma: float = 8.0) -> np.ndarray:
    """AI 결과의 저주파(밝기·색) 변화만 base 해상도에 더한다 (LAB 공간).

    - 밝기(L) 변화는 그대로 옮긴다.
    - 색(a, b) 변화는 60% 만, 최대 ±max_chroma 로 제한 → AI 가 색을 과하게 바꿔도 주황·노랑으로 뜨지 않게.
    - skin(피부 마스크) 영역의 색 변화는 30% 만 → 피부색이 단순해지지 않게.
    sigma_frac 이 작을수록 더 굵은 변화만 옮긴다.
    """
    ah, aw = ai.shape[:2]
    to_lab = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2LAB).astype(np.float32)
    base_small = cv2.resize(base, (aw, ah), interpolation=cv2.INTER_AREA)
    sigma = max(2.0, min(ah, aw) / sigma_frac)
    delta = cv2.GaussianBlur(to_lab(ai), (0, 0), sigma) - cv2.GaussianBlur(to_lab(base_small), (0, 0), sigma)
    delta[:, :, 1:] = np.clip(delta[:, :, 1:] * 0.6, -max_chroma, max_chroma)
    delta_full = cv2.resize(delta, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    if skin is not None:
        delta_full[:, :, 1:] *= (1 - 0.7 * skin)[:, :, None]
    lab = to_lab(base) + delta_full
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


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


def _call_ai(editor: str, basic: np.ndarray, request: str, style: dict[str, float], settings: Settings):
    if editor == "cloudflare":
        from . import cloudflare_client
        prompt = FLUX_PROMPT + _style_hint(style)
        return cloudflare_client.edit_image(bgr_to_pil(basic), prompt, settings)
    prompt = AI_PROMPT + (f"\nUser request (apply only if it does not break the rules above): {request}"
                          if request.strip() else "") + _style_hint(style)
    return gemini_client.edit_image(bgr_to_pil(basic), prompt, settings)


def _shrink(arr: np.ndarray, long_side: int) -> np.ndarray:
    scale = long_side / max(arr.shape[:2])
    if scale >= 1:
        return arr
    return cv2.resize(arr, (int(arr.shape[1] * scale), int(arr.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def enhance(bgr: np.ndarray, settings: Settings, use_ai: bool = True, extra_request: str = "",
            progress: Progress | None = None, strength: float = 0.6,
            style: dict[str, float] | None = None) -> EnhanceResult:
    """사진 1장 보정. strength 0~1 = 보정 강도, extra_request = '화사하게' 같은 요청.
    style = 요청을 해석한 보정 방향 (style_intent.interpret). 없으면 키워드로 읽는다.
    progress(비율 0~1, 단계 이름) 로 보정률을 알린다."""
    done = (lambda msg: progress(1.0, msg)) if progress else (lambda msg: None)
    editor = settings.ai_editor
    ai_on = bool(editor) and use_ai
    style = {k: float(v) for k, v in (style if style is not None else parse_style(extra_request)).items()}
    basic, steps = basic_enhance(bgr, progress, (0.0, 0.3 if ai_on else 0.95),
                                 strength=strength, request=extra_request, style=style)
    if not editor:
        done("완료 — 기본 보정")
        return EnhanceResult(basic, basic, "basic", "AI 보정 키 없음 — 기본 보정만 적용", steps=steps)
    if not use_ai:
        done("완료 — 기본 보정")
        return EnhanceResult(basic, basic, "basic", "AI 보정 꺼짐 — 기본 보정만 적용", steps=steps)

    label = settings.ai_editor_label
    try:
        ai_pil = _wait_with_progress(lambda: _call_ai(editor, basic, extra_request, style, settings),
                                     progress, 0.3, 0.85, f"AI 리터칭 중 ({label})")
    except GeminiUnavailable as e:
        done("완료 — 기본 보정 (AI 실패)")
        return EnhanceResult(basic, basic, "basic", f"AI 보정 실패 — 기본 보정만 적용 ({e})", steps=steps)
    ai = pil_to_bgr(ai_pil)

    if progress:
        progress(0.88, "이질감 검사 중")
    base_small = cv2.resize(basic, (ai.shape[1], ai.shape[0]), interpolation=cv2.INTER_AREA) \
        if abs(basic.shape[1] / basic.shape[0] - ai.shape[1] / ai.shape[0]) <= 0.03 else basic
    # Cloudflare 는 512px 미만 사진을 받아 다시 그리므로, 그 해상도에서 구도·얼굴이 같은지만 본다
    # 실측(2026-12-23, 256px 비교): 구도 바뀐 결과 0.59~0.73, 구도 지킨 결과 0.79~0.90 → 기준 0.76
    check_side, min_g = (256, 0.76) if editor == "cloudflare" else (768, None)
    g = guard.check(_shrink(base_small, check_side), _shrink(ai, check_side), settings, min_global=min_g)
    if not g.passed:
        done("완료 — 기본 보정 (AI 결과 폐기)")
        return EnhanceResult(basic, basic, "basic", f"AI 결과 폐기: {g.reason}", g.checks, steps)

    if progress:
        progress(0.94, "원본 해상도로 톤 옮기는 중")
    # Cloudflare 결과는 작고(긴 변 496) 다시 그린 부분이 섞여 있으므로 굵은 색·톤 변화만 옮긴다
    toned = transfer_tone(basic, ai, sigma_frac=60.0 if editor == "cloudflare" else 150.0,
                          skin=compute_skin_mask(basic))
    mix = 0.5 + 0.5 * float(np.clip(strength, 0, 1))      # 강도가 낮으면 AI 효과도 덜
    final = cv2.addWeighted(toned, mix, basic, 1 - mix, 0)
    steps.append(f"AI 리터칭 {label} (톤 이식 {round(mix * 100)}%)")
    done("완료 — AI 보정")
    return EnhanceResult(final, basic, "ai", f"AI 보정 적용 — {label} (이질감 검사 통과)", g.checks, steps)
