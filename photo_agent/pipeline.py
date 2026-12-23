"""여러 기능을 묶은 실행 흐름. 화면(app.py)과 명령줄이 함께 쓴다.

analyze(): 업로드 사진 → 특징 → 그룹(기능1) → 품질·대표(기능2) → 태그·얼굴(기능5 준비) → index 저장
"""
from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from . import people, tagging
from .categories import needs_retag
from .config import Settings
from .grouping import Group, extract_features, group_photos
from .ingest import PhotoItem, load_bgr
from .photo_index import PhotoIndex, record_image_bytes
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
        tags = dict(index.get(it.id).get("tags") or {})
        tags["face_count"] = metrics[it.id].n_faces      # 로컬 얼굴 검출 수 (인물 탭에서 사용)
        index.upsert(it.id, path=it.path, name=it.name, taken_at=it.taken_at,
                     gps=list(it.gps) if it.gps else None, tags=tags)
    if settings.use_cloud:
        from . import cloud
        progress(0.65, "사진을 Supabase 에 보관 중")
        for it in items:
            if not index.get(it.id).get("storage_key"):
                ext = Path(it.path).suffix.lower()
                key = cloud.upload(settings, f"uploads/{it.id}{ext}", Path(it.path).read_bytes(), ext)
                index.upsert(it.id, storage_key=key)

    need_tags = [it for it in items if do_tags and settings.has_gemini and needs_retag(index.get(it.id))]
    if need_tags:
        progress(0.7, f"AI 태그·분류 생성 중 ({len(need_tags)}장)")
        with ThreadPoolExecutor(max_workers=4) as ex:
            for it, tags in zip(need_tags, ex.map(lambda x: tagging.tag_photo(x, settings), need_tags)):
                if tags:
                    index.upsert(it.id, tags=tagging.merge_tags(index.get(it.id).get("tags"), tags))

    if people.available(settings):
        progress(0.9, "얼굴 특징 추출 중")
        for it in items:
            if "faces" not in index.get(it.id):
                index.upsert(it.id, faces=people.photo_embeddings(it.path, settings))

    index.save()
    progress(1.0, "완료")
    return Analysis(items=by_id, groups=groups, metrics=metrics)


def retag_old(settings: Settings, progress: Callable[[float, str], None] = _noop) -> int:
    """예전에 분석해 새 분류 항목이 없는 사진들을 다시 태그한다. 다시 태그한 장수 반환."""
    if not settings.has_gemini:
        return 0
    index = PhotoIndex(settings)
    todo = [r for r in index.all() if needs_retag(r)]
    for i, rec in enumerate(todo):
        progress(i / max(1, len(todo)), f"분류 다시 만드는 중 {i + 1}/{len(todo)}")
        data = record_image_bytes(rec, settings)
        if not data:
            continue
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        tags = tagging.tag_image(img, settings)
        if tags:
            index.upsert(rec["id"], tags=tagging.merge_tags(rec.get("tags"), tags))
    index.save()
    progress(1.0, "완료")
    return len(todo)


def set_names(pid: str, names: list[str], settings: Settings, index: PhotoIndex | None = None) -> None:
    """사진에 찍힌 사람 이름(사용자 입력)을 저장한다."""
    index = index or PhotoIndex(settings)
    tags = dict(index.get(pid).get("tags") or {})
    tags["names"] = [n for n in (x.strip() for x in names) if n]
    index.upsert(pid, tags=tags)
    index.save()


def split_names(text: str) -> list[str]:
    return [n.strip() for n in re.split(r"[,，、/]+", text or "") if n.strip()]
