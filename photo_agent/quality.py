"""기능 2: 품질 점수와 대표 사진 선정.

원시 지표를 사진마다 계산한 뒤, 같은 그룹 안에서 0~1 로 정규화해 가중합한다.
얼굴이 없는 그룹은 얼굴·눈 가중치를 나머지 지표에 비례 재분배한다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .config import Settings
from .faces import detect_faces
from .grouping import Group


@dataclass
class RawMetrics:
    sharpness: float        # 라플라시안 분산 (log)
    exposure: float         # 0~1, 높을수록 좋음
    contrast: float         # 밝기 표준편차
    face: float | None      # 얼굴 영역 선명도 (log), 얼굴 없으면 None
    eyes: float | None      # 눈 뜬 얼굴 비율, 판단 불가면 None
    n_faces: int = 0


@dataclass
class QualityScore:
    total: float
    parts: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _lap_var(gray: np.ndarray) -> float:
    return float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var()))


def raw_metrics(bgr: np.ndarray, settings: Settings) -> RawMetrics:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clip_hi = float(np.mean(gray >= 250))
    clip_lo = float(np.mean(gray <= 5))
    mean = float(gray.mean()) / 255.0
    exposure = max(0.0, 1.0 - 2.0 * abs(mean - 0.48) - 3.0 * (clip_hi + clip_lo))
    faces = detect_faces(bgr, settings.models_dir)
    face_sharp, eyes = None, None
    if faces:
        vals = []
        for f in faces:
            x, y, w, h = f.box
            vals.append(_lap_var(gray[y:y + h, x:x + w]))
        face_sharp = float(np.mean(vals))
        judged = [f.eyes_open for f in faces if f.eyes_open is not None]
        eyes = float(np.mean(judged)) if judged else None
    return RawMetrics(sharpness=_lap_var(gray), exposure=exposure, contrast=float(gray.std()),
                      face=face_sharp, eyes=eyes, n_faces=len(faces))


def _norm(values: list[float | None]) -> list[float | None]:
    present = [v for v in values if v is not None]
    if not present:
        return [None] * len(values)
    lo, hi = min(present), max(present)
    if hi - lo < 1e-9:
        return [None if v is None else 1.0 for v in values]
    return [None if v is None else (v - lo) / (hi - lo) for v in values]


def score_group(ids: list[str], metrics: dict[str, RawMetrics], settings: Settings) -> dict[str, QualityScore]:
    w = dict(settings.quality_weights)
    keys = ["sharpness", "exposure", "contrast", "face", "eyes"]
    cols = {k: _norm([getattr(metrics[i], k) for i in ids]) for k in keys}
    # exposure 는 절대값 의미가 있으므로 정규화 대신 원값 사용
    cols["exposure"] = [metrics[i].exposure for i in ids]

    out: dict[str, QualityScore] = {}
    for idx, pid in enumerate(ids):
        parts = {k: cols[k][idx] for k in keys if cols[k][idx] is not None}
        wsum = sum(w[k] for k in parts) or 1.0
        total = sum(w[k] * parts[k] for k in parts) / wsum
        m = metrics[pid]
        reasons = []
        if len(ids) > 1:
            if parts.get("sharpness", 0) >= 0.8:
                reasons.append("흔들림 적음")
            elif parts.get("sharpness", 1) <= 0.2:
                reasons.append("흔들림/초점 흐림")
        if m.exposure < 0.5:
            reasons.append("너무 어둡거나 밝음")
        if m.eyes is not None and m.eyes < 1.0:
            reasons.append("눈 감음 의심")
        if m.n_faces:
            reasons.append(f"얼굴 {m.n_faces}명")
        out[pid] = QualityScore(total=round(float(total), 4),
                                parts={k: round(float(v), 3) for k, v in parts.items()},
                                reasons=reasons, metrics=asdict(m))
    return out


def pick_representatives(groups: list[Group], metrics: dict[str, RawMetrics], settings: Settings) -> list[Group]:
    for g in groups:
        g.scores = score_group(g.members, metrics, settings)
        g.representative = max(g.members, key=lambda i: g.scores[i].total)
    return groups
