"""이질감 검사: AI 결과가 원본의 구도·얼굴을 바꿨는지 확인한다.

밝기·색이 바뀌는 것은 보정의 목적이므로, SSIM 중 '구조' 항만 비교한다.
(구조 항 s = (σxy + C) / (σx σy + C) : 밝기·대비 변화에는 둔감, 형태 변화에 민감)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .config import Settings
from .faces import cosine, detect_faces, face_embeddings, has_identity_model


@dataclass
class GuardResult:
    passed: bool
    reason: str = ""
    checks: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def structure_similarity(a: np.ndarray, b: np.ndarray, max_side: int = 512) -> float:
    """두 BGR 이미지(같은 크기)의 구조 유사도 평균 (0~1)."""
    if a.shape[:2] != b.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    scale = max_side / max(a.shape[:2])
    if scale < 1:
        size = (int(a.shape[1] * scale), int(a.shape[0] * scale))
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx = np.maximum(blur(x * x) - mx * mx, 0)
    vy = np.maximum(blur(y * y) - my * my, 0)
    cxy = blur(x * y) - mx * my
    c = (0.03 * 255) ** 2 / 2
    s = (cxy + c) / (np.sqrt(vx * vy) + c)
    # 거의 평평한 영역(하늘 등)은 구조 항이 저절로 1 에 가까워져 '같다'로 잘못 세므로 제외.
    # 기준을 안정화 상수 c 의 2배로 둬서, 작은 크기로 비교해도 실제 윤곽이 있는 곳만 본다.
    mask = (vx + vy) > 2 * c
    return float(np.clip(s[mask].mean() if mask.any() else s.mean(), 0, 1))


def check(original: np.ndarray, candidate: np.ndarray, settings: Settings,
          min_global: float | None = None) -> GuardResult:
    """original 과 candidate 는 같은 크기의 BGR 이미지. min_global 로 전체 구조 기준을 바꿀 수 있다."""
    min_g = settings.min_global_ssim if min_global is None else min_global
    oh, ow = original.shape[:2]
    ch, cw = candidate.shape[:2]
    if abs(ow / oh - cw / ch) > 0.03:
        return GuardResult(False, "AI가 사진 비율(구도)을 바꿈", {"aspect": [ow / oh, cw / ch]})
    if (ch, cw) != (oh, ow):
        candidate = cv2.resize(candidate, (ow, oh), interpolation=cv2.INTER_CUBIC)

    checks: dict = {}
    g = structure_similarity(original, candidate)
    checks["global_structure"] = round(g, 3)
    if g < min_g:
        return GuardResult(False, f"전체 구도·형태 변화가 큼 ({g:.2f} < {min_g})", checks)

    faces = detect_faces(original, settings.models_dir)
    face_scores = []
    for f in faces:
        x, y, w, h = f.box
        pad = int(0.15 * w)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(ow, x + w + pad), min(oh, y + h + pad)
        face_scores.append(structure_similarity(original[y0:y1, x0:x1], candidate[y0:y1, x0:x1], 256))
    if face_scores:
        worst = min(face_scores)
        checks["face_structure_min"] = round(worst, 3)
        if worst < settings.min_face_ssim:
            return GuardResult(False, f"얼굴 형태 변화가 큼 ({worst:.2f} < {settings.min_face_ssim})", checks)

    if faces and has_identity_model(settings.models_dir):
        ea = face_embeddings(original, settings.models_dir)
        eb = face_embeddings(candidate, settings.models_dir)
        if ea and eb:
            sims = [max(cosine(a, b) for b in eb) for a in ea]
            checks["identity_min"] = round(min(sims), 3)
            if min(sims) < settings.min_face_identity:
                return GuardResult(False, f"다른 사람처럼 보일 위험 ({min(sims):.2f})", checks)

    return GuardResult(True, "통과", checks)
