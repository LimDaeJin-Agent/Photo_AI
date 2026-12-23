"""여러 기능을 묶은 실행 흐름. 화면(app.py)과 명령줄이 함께 쓴다.

analyze(): 업로드 사진 → 특징 → 그룹(기능1) → 품질·대표(기능2) → 태그·얼굴(기능5 준비) → index 저장
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import people, tagging
from .config import Settings
from .grouping import Group, extract_features, group_photos
from .ingest import PhotoItem, load_bgr
from .photo_index import PhotoIndex
from .quality import RawMetrics, pick_representatives, raw_metrics


@dataclass
class Analysis:
    items: dict[str, PhotoItem]
    groups: list[Group]
    metrics: dict[str, RawMetrics]


def _noop(*_):
    pass


def analyze(items: list[PhotoItem], settings: Settings, threshold: float | None = None,
            do_tags: bool = True, progress: Callable[[float, str], None] = _noop) -> Analysis:
    by_id = {it.id: it for it in items}
    feats, metrics = {}, {}
    n = max(1, len(items))
    for i, it in enumerate(items):
        progress(0.6 * i / n, f"사진 분석 중 {i + 1}/{n}: {it.name}")
        bgr = load_bgr(it.path, max_side=settings.analysis_max_side)
        feats[it.id] = extract_features(it, bgr)
        metrics[it.id] = raw_metrics(bgr, settings)

    progress(0.6, "비슷한 사진 묶는 중")
    groups = group_photos(items, settings, features=feats, threshold=threshold)
    pick_representatives(groups, metrics, settings)

    index = PhotoIndex(settings)
    for it in items:
        index.upsert(it.id, path=it.path, name=it.name, taken_at=it.taken_at,
                     gps=list(it.gps) if it.gps else None)
    if settings.use_cloud:
        from . import cloud
        progress(0.65, "사진을 Supabase 에 보관 중")
        for it in items:
            if not index.get(it.id).get("storage_key"):
                ext = Path(it.path).suffix.lower()
                key = cloud.upload(settings, f"uploads/{it.id}{ext}", Path(it.path).read_bytes(), ext)
                index.upsert(it.id, storage_key=key)

    need_tags = [it for it in items if do_tags and settings.has_gemini and not index.get(it.id).get("tags")]
    if need_tags:
        progress(0.7, f"AI 태그 생성 중 ({len(need_tags)}장)")
        with ThreadPoolExecutor(max_workers=4) as ex:
            for it, tags in zip(need_tags, ex.map(lambda x: tagging.tag_photo(x, settings), need_tags)):
                if tags:
                    index.upsert(it.id, tags=tags)

    if people.available(settings):
        progress(0.9, "얼굴 특징 추출 중")
        for it in items:
            if "faces" not in index.get(it.id):
                index.upsert(it.id, faces=people.photo_embeddings(it.path, settings))

    index.save()
    progress(1.0, "완료")
    return Analysis(items=by_id, groups=groups, metrics=metrics)
