"""보정 요청 해석: 사용자가 쓴 문장 → 보정 방향(밝기·색온도·채도·선명도·대비).

1) 키워드   : '화사하게', '따뜻하게' 같은 단어를 바로 찾는다 (빠름, 무료).
2) 임베딩   : 키워드가 없으면 예시 문장 은행(STYLE_BANK)과 의미 유사도를 비교한다 (gemini-embedding-001).
               실측(2026-12-23): 관련 문장 0.70~0.84, 무관 문장 0.54~0.71 → 기준 0.72.
3) 글자 유사도: 키가 없거나 임베딩이 실패하면 글자 2-gram 유사도로 찾는다.
해석하지 못하면 가장 가까운 예시를 '혹시 이런 뜻인가요?'로 돌려준다.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Settings

DIRECTIONS = {  # 키: (올릴 때 말, 내릴 때 말)
    "bright": ("밝게", "어둡게"),
    "warm": ("따뜻하게", "시원하게"),
    "sat": ("생생하게", "차분한 색"),
    "sharp": ("선명하게", "부드럽게"),
    "contrast": ("대비 강하게", "대비 약하게"),
    "skin": ("피부 매끈하게(아기 피부)", "피부결 그대로"),
}
ZERO = {k: 0.0 for k in DIRECTIONS}

# 예시 문장 은행: 문장 → 보정 방향 (값 -1~1)
STYLE_BANK: list[tuple[str, dict[str, float]]] = [
    ("밝고 화사하게", {"bright": 1, "sat": 0.5}),
    ("어둡고 칙칙한 사진을 밝게", {"bright": 1, "sat": 0.7}),
    ("사진이 칙칙하다", {"bright": 0.7, "sat": 0.8}),
    ("우중충한 느낌을 없애줘", {"bright": 0.8, "sat": 0.6, "warm": 0.3}),
    ("밝고 생기 있게", {"bright": 0.8, "sat": 0.7}),
    ("환하고 깨끗한 화이트톤", {"bright": 1, "sat": -0.4, "warm": -0.3}),
    ("뽀얗고 맑은 피부톤", {"bright": 0.6, "sat": -0.3, "skin": 0.8}),
    ("아기 피부처럼 뽀얗고 매끈하게", {"skin": 1, "bright": 0.4, "sat": -0.2}),
    ("잡티 없이 깨끗한 피부", {"skin": 1}),
    ("피부결을 부드럽게 정리", {"skin": 0.8}),
    ("피부 톤을 맑고 화사하게", {"skin": 0.6, "bright": 0.5}),
    ("얼굴이 번들거리고 얼룩덜룩하다", {"skin": 0.9, "contrast": -0.3}),
    ("피부가 너무 붉게 나왔다", {"skin": 0.6, "sat": -0.4, "warm": -0.3}),
    ("역광이라 얼굴이 어둡다", {"bright": 1, "contrast": -0.6}),
    ("얼굴이 너무 어둡게 나왔다", {"bright": 1, "contrast": -0.4}),
    ("그림자를 밝게 살려줘", {"bright": 0.7, "contrast": -0.7}),
    ("너무 밝아서 하얗게 날아갔다", {"bright": -0.8, "contrast": 0.3}),
    ("너무 눈부시다", {"bright": -0.7}),
    ("어둡고 무게감 있게", {"bright": -0.8, "contrast": 0.6}),
    ("분위기 있게 어둡게", {"bright": -0.7, "sat": -0.3, "contrast": 0.5}),
    ("따뜻한 저녁 햇살 분위기", {"warm": 1, "bright": 0.2, "sat": 0.4}),
    ("노을 진 느낌", {"warm": 1, "sat": 0.6}),
    ("황금빛 오후 햇살", {"warm": 1, "bright": 0.3, "sat": 0.4}),
    ("포근하고 아늑한 느낌", {"warm": 0.8, "sharp": -0.4, "contrast": -0.3}),
    ("가을 감성", {"warm": 0.8, "sat": 0.5}),
    ("크리스마스 분위기", {"warm": 0.7, "sat": 0.6}),
    ("시원하고 푸른 톤", {"warm": -1, "sat": 0.3}),
    ("청량한 여름 바다", {"warm": -0.8, "bright": 0.5, "sat": 0.6}),
    ("차갑고 도시적인 느낌", {"warm": -0.8, "sat": -0.3, "contrast": 0.5}),
    ("겨울 느낌", {"warm": -0.8, "bright": 0.3, "sat": -0.3}),
    ("새벽의 푸르스름한 분위기", {"warm": -0.7, "bright": -0.2}),
    ("누렇게 나와서 노란기를 빼줘", {"warm": -0.9}),
    ("파랗게 나와서 푸른기를 빼줘", {"warm": 0.9}),
    ("색이 쨍하고 생생하게", {"sat": 1, "contrast": 0.4}),
    ("인스타 감성", {"sat": 0.6, "bright": 0.4, "contrast": 0.3}),
    ("색감이 진하게", {"sat": 1}),
    ("색이 너무 진해서 연하게", {"sat": -0.9}),
    ("빈티지한 필름 느낌", {"sat": -0.6, "warm": 0.5, "contrast": -0.5}),
    ("필름 카메라 감성", {"sat": -0.5, "warm": 0.4, "contrast": -0.4}),
    ("레트로 감성", {"sat": -0.5, "warm": 0.6}),
    ("차분하고 담백하게", {"sat": -0.6, "contrast": -0.3}),
    ("잔잔하고 은은한 느낌", {"sat": -0.4, "contrast": -0.5, "sharp": -0.3}),
    ("영화 같은 시네마틱 느낌", {"contrast": 0.7, "sat": -0.3, "warm": -0.2}),
    ("극적이고 강렬하게", {"contrast": 1, "sat": 0.5}),
    ("또렷하고 선명하게", {"sharp": 1, "contrast": 0.3}),
    ("흐릿한 사진을 또렷하게", {"sharp": 1}),
    ("디테일을 살려줘", {"sharp": 0.9, "contrast": 0.3}),
    ("초점이 나간 것 같다", {"sharp": 1}),
    ("부드럽고 몽환적으로", {"sharp": -1, "bright": 0.3, "contrast": -0.5}),
    ("뽀샤시하게", {"sharp": -0.8, "bright": 0.6}),
    ("꿈속 같은 느낌", {"sharp": -0.9, "bright": 0.3, "contrast": -0.6}),
    ("대비를 강하게", {"contrast": 1}),
    ("밋밋해서 입체감 있게", {"contrast": 0.8, "sharp": 0.4}),
    ("대비를 약하게 부드럽게", {"contrast": -1}),
    ("자연스럽게 살짝만", {"bright": 0.2, "sat": 0.2}),
    ("음식이 맛있어 보이게", {"warm": 0.6, "sat": 0.8, "bright": 0.4}),
    ("하늘을 파랗게", {"sat": 0.7, "warm": -0.3}),
    ("풍경을 시원하게", {"sat": 0.6, "warm": -0.4, "sharp": 0.4}),
    ("인물 사진 화사하게", {"bright": 0.7, "sharp": -0.3, "warm": 0.3}),
    ("밤 사진 노이즈 없이 밝게", {"bright": 0.8, "sharp": -0.3}),
    ("실내 조명이 누렇다", {"warm": -0.8, "bright": 0.3}),
    ("흐린 날 사진을 맑게", {"bright": 0.6, "sat": 0.6, "contrast": 0.4}),
]

STRONG = ["많이", "아주", "훨씬", "확", "완전", "엄청", "매우", "더더", "강하게"]
WEAK = ["조금", "살짝", "약간", "은은", "살포시", "티 안 나게"]

EMB_MODEL = "gemini-embedding-001"
EMB_THRESHOLD = 0.72
FUZZY_THRESHOLD = 0.34


@dataclass
class Interpretation:
    text: str
    style: dict[str, float] = field(default_factory=lambda: dict(ZERO))
    method: str = "none"            # keyword | embedding | fuzzy | none | empty
    understood: bool = False
    matches: list[tuple[str, float]] = field(default_factory=list)
    note: str = ""

    def summary(self) -> str:
        parts = []
        for k, v in self.style.items():
            if abs(v) >= 0.15:
                word = DIRECTIONS[k][0 if v > 0 else 1]
                parts.append(f"{word} {'↑' * (2 if abs(v) > 1.05 else 1)}")
        return ", ".join(parts) or "변화 없음"


# ---------------- 1) 키워드 ----------------
def _modifier(text: str) -> float:
    if any(w in text for w in STRONG):
        return 1.5
    if any(w in text for w in WEAK):
        return 0.5
    return 1.0


def keyword_style(text: str) -> dict[str, float]:
    from .enhance import parse_style
    return {k: float(v) for k, v in parse_style(text).items()}


# ---------------- 2) 임베딩 ----------------
def _embed(texts: list[str], settings: Settings) -> np.ndarray:
    """정규화된 임베딩 (n, d). 중계 서비스는 OpenAI 방식 /v1/embeddings, Google 직접 연결은 SDK."""
    if settings.gemini_base_url:
        import httpx
        r = httpx.post(settings.gemini_base_url.rstrip("/") + "/v1/embeddings",
                       headers={"Authorization": f"Bearer {settings.gemini_api_key}"},
                       json={"model": EMB_MODEL, "input": texts}, timeout=60)
        r.raise_for_status()
        vecs = [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d.get("index", 0))]
    else:
        from .gemini_client import make_client
        res = make_client(settings).models.embed_content(model=EMB_MODEL, contents=texts)
        vecs = [e.values for e in res.embeddings]
    v = np.asarray(vecs, dtype=np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


_bank_cache: dict[str, np.ndarray] = {}


def _bank_vectors(settings: Settings) -> np.ndarray:
    """예시 문장 은행 임베딩. 메모리 → data/ 파일 → 새로 계산 순으로 재사용."""
    phrases = [p for p, _ in STYLE_BANK]
    key = hashlib.sha1(("|".join(phrases) + EMB_MODEL).encode()).hexdigest()[:12]
    if key in _bank_cache:
        return _bank_cache[key]
    path = Path(settings.data_dir) / f"style_bank_{key}.npy"
    if path.exists():
        vecs = np.load(path)
    else:
        vecs = _embed(phrases, settings)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
    _bank_cache[key] = vecs
    return vecs


def _combine(scored: list[tuple[int, float]], margin: float) -> tuple[dict[str, float], list[tuple[str, float]]]:
    """가장 비슷한 예시와 그에 가까운 것(최대 3개)을 점수로 가중 평균."""
    best = scored[0][1]
    top = [(i, s) for i, s in scored[:3] if s >= best - margin]
    style = dict(ZERO)
    wsum = sum(s for _, s in top)
    for i, s in top:
        for k, v in STYLE_BANK[i][1].items():
            style[k] += v * s / wsum
    return style, [(STYLE_BANK[i][0], round(s, 3)) for i, s in top]


def embedding_match(text: str, settings: Settings) -> tuple[list[tuple[int, float]], str]:
    q = _embed([text], settings)[0]
    sims = _bank_vectors(settings) @ q
    order = np.argsort(-sims)
    return [(int(i), float(sims[i])) for i in order[:5]], "embedding"


# ---------------- 3) 글자 유사도 ----------------
def _grams(s: str) -> Counter:
    s = re.sub(r"\s+", "", s)
    return Counter(s[i:i + 2] for i in range(max(1, len(s) - 1)))


def fuzzy_match(text: str) -> list[tuple[int, float]]:
    q = _grams(text)
    out = []
    for i, (p, _) in enumerate(STYLE_BANK):
        g = _grams(p)
        inter = sum((q & g).values())
        denom = (sum(q.values()) * sum(g.values())) ** 0.5 or 1
        out.append((i, inter / denom))
    return sorted(out, key=lambda x: -x[1])[:5]


# ---------------- 전체 ----------------
def interpret(text: str, settings: Settings) -> Interpretation:
    text = (text or "").strip()
    if not text:
        return Interpretation(text, method="empty", understood=True, note="요청 없음 — 기본 보정")
    mod = _modifier(text)

    kw = keyword_style(text)
    if any(kw.values()):
        style = {k: float(np.clip(v * mod, -1.5, 1.5)) for k, v in kw.items()}
        return Interpretation(text, style, "keyword", True, note="키워드로 이해했습니다")

    scored, method, err = [], "fuzzy", ""
    if settings.has_gemini:
        try:
            scored, method = embedding_match(text, settings)
        except Exception as e:  # 네트워크·권한 문제 → 글자 유사도로
            err = str(e)[:80]
    if not scored:
        scored, method = fuzzy_match(text), "fuzzy"
    threshold = EMB_THRESHOLD if method == "embedding" else FUZZY_THRESHOLD
    best = scored[0][1]
    if best < threshold:
        near = [(STYLE_BANK[i][0], round(s, 3)) for i, s in scored[:3]]
        return Interpretation(text, dict(ZERO), "none", False, near,
                              note=f"요청을 이해하지 못했습니다 (가장 가까운 유사도 {best:.2f} < 기준 {threshold})"
                                   + (f" · 임베딩 오류: {err}" if err else ""))
    style, matches = _combine(scored, margin=0.03 if method == "embedding" else 0.05)
    style = {k: float(np.clip(v * mod, -1.5, 1.5)) for k, v in style.items()}
    label = "의미 유사도 검색" if method == "embedding" else "글자 유사도 검색"
    return Interpretation(text, style, method, True, matches, note=f"{label}로 이해했습니다")


def to_json(it: Interpretation) -> str:
    return json.dumps(it.__dict__, ensure_ascii=False)
