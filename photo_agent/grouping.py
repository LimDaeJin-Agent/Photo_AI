"""기능 1: 비슷한 중복 사진 그룹화.

특징 = pHash(구도·형태) + HSV 색 히스토그램(색 분위기) + 촬영시각.
거리 = w*(pHash 해밍/64) + (1-w)*(1 - 히스토그램 상관)
평균 연결: 그룹 안 모든 사진과의 평균 거리가 임계값 이하면 합류.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Settings
from .ingest import PhotoItem, load_bgr


@dataclass
class Features:
    phash: np.ndarray   # bool[64]
    hist: np.ndarray    # float32 HSV 히스토그램
    taken_at: float | None


@dataclass
class Group:
    id: int
    members: list[str] = field(default_factory=list)   # PhotoItem.id
    representative: str | None = None
    scores: dict = field(default_factory=dict)          # id -> QualityScore


def phash(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    med = np.median(dct.flatten()[1:])
    return (dct > med).flatten()


def color_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h).flatten().astype(np.float32)


def extract_features(item: PhotoItem, bgr: np.ndarray | None = None) -> Features:
    if bgr is None:
        bgr = load_bgr(item.path, max_side=512)
    return Features(phash=phash(bgr), hist=color_hist(bgr), taken_at=item.taken_at)


def distance(a: Features, b: Features, phash_weight: float = 0.7) -> float:
    ham = np.count_nonzero(a.phash != b.phash) / 64.0
    corr = float(cv2.compareHist(a.hist, b.hist, cv2.HISTCMP_CORREL))
    return phash_weight * ham + (1 - phash_weight) * (1 - max(0.0, corr))


def _time_ok(f: Features, members: list[Features], window: float) -> bool:
    times = [m.taken_at for m in members if m.taken_at is not None]
    if f.taken_at is None or not times:
        return True
    return min(abs(f.taken_at - t) for t in times) <= window


def group_photos(items: list[PhotoItem], settings: Settings,
                 features: dict[str, Features] | None = None,
                 threshold: float | None = None) -> list[Group]:
    """사진들을 그룹으로 나눈다. 큰 그룹이 앞에 오도록 정렬해 반환."""
    thr = settings.group_threshold if threshold is None else threshold
    feats = features or {it.id: extract_features(it) for it in items}
    order = sorted(items, key=lambda it: (it.taken_at is None, it.taken_at or 0))

    groups: list[list[str]] = []
    for it in order:
        f = feats[it.id]
        best, best_d = None, None
        for gi, mem in enumerate(groups):
            mf = [feats[m] for m in mem]
            if not _time_ok(f, mf, settings.group_time_window_sec):
                continue
            d = float(np.mean([distance(f, x, settings.phash_weight) for x in mf]))
            if best_d is None or d < best_d:
                best, best_d = gi, d
        if best is not None and best_d <= thr:
            groups[best].append(it.id)
        else:
            groups.append([it.id])

    groups.sort(key=len, reverse=True)
    return [Group(id=i, members=g) for i, g in enumerate(groups)]
