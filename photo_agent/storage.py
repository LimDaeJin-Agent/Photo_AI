"""기능 4: 승인 저장.

saved/original/<이름>.<확장자>        원본 바이트 그대로 (EXIF 보존)
saved/enhanced/<이름>_enhanced.jpg    보정본 (원본 EXIF 복사)
saved/manifest.jsonl                  짝 기록
"""
from __future__ import annotations

import io
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePath, PurePosixPath

import numpy as np

from .config import Settings
from .ingest import PhotoItem, bgr_to_pil, raw_exif_bytes, save_bgr


@dataclass
class SavedPair:
    original: PurePath   # PC: 파일 경로 / 인터넷: Supabase Storage 키
    enhanced: PurePath


def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    i = 1
    while True:
        cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not cand.exists():
            return cand
        i += 1


def _encode_jpeg(arr: np.ndarray, exif: bytes | None) -> bytes:
    buf = io.BytesIO()
    kwargs = {"quality": 95, "subsampling": 0}
    if exif:
        kwargs["exif"] = exif
    bgr_to_pil(arr).save(buf, format="JPEG", **kwargs)
    return buf.getvalue()


def _save_cloud(item: PhotoItem, enhanced: np.ndarray, settings: Settings,
                method: str, checks: dict | None) -> SavedPair:
    from . import cloud
    src = Path(item.path)
    ext = src.suffix.lower()
    day = datetime.now().strftime("%Y-%m-%d")
    # Supabase Storage 키는 한글을 받지 않으므로 영문·숫자만 남기고, 원래 이름은 DB(name)에 둔다
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(item.name).stem).strip("_") or "photo"
    base = f"{stem[:60]}_{item.id[:8]}"
    orig_key = cloud.upload(settings, f"original/{day}/{base}{ext}", src.read_bytes(), ext)
    enh_key = cloud.upload(settings, f"enhanced/{day}/{base}_enhanced.jpg",
                           _encode_jpeg(enhanced, raw_exif_bytes(src)), ".jpg")
    cloud.table(settings, "saved_pairs").insert({
        "photo_id": item.id, "name": item.name, "original_key": orig_key, "enhanced_key": enh_key,
        "method": method, "checks": checks or {},
    }).execute()
    return SavedPair(PurePosixPath(orig_key), PurePosixPath(enh_key))


def save_approved(item: PhotoItem, enhanced: np.ndarray, settings: Settings,
                  method: str = "", checks: dict | None = None) -> SavedPair:
    if settings.use_cloud:
        return _save_cloud(item, enhanced, settings, method, checks)
    src = Path(item.path)
    stem = Path(item.name).stem
    orig_dest = _unique(settings.original_dir / f"{stem}{src.suffix.lower()}")
    shutil.copy2(src, orig_dest)
    enh_dest = _unique(settings.enhanced_dir / f"{orig_dest.stem}_enhanced.jpg")
    save_bgr(enhanced, enh_dest, exif=raw_exif_bytes(src), quality=95)

    record = {
        "photo_id": item.id, "name": item.name,
        "original": str(orig_dest), "enhanced": str(enh_dest),
        "method": method, "checks": checks or {},
        "approved_at": datetime.now().isoformat(timespec="seconds"),
    }
    settings.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(settings.manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return SavedPair(orig_dest, enh_dest)


def list_saved(settings: Settings) -> list[dict]:
    """승인 저장 기록 (최신 순). 'original'/'enhanced' 는 PC 경로 또는 Supabase Storage 키."""
    if settings.use_cloud:
        from . import cloud
        rows = cloud.table(settings, "saved_pairs").select("*").order("approved_at", desc=True).execute().data or []
        for r in rows:
            r.setdefault("original", r.get("original_key"))
            r.setdefault("enhanced", r.get("enhanced_key"))
        return rows
    if not settings.manifest_path.exists():
        return []
    with open(settings.manifest_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if Path(r.get("enhanced", "")).exists() or Path(r.get("original", "")).exists()]
    return sorted(rows, key=lambda r: r.get("approved_at", ""), reverse=True)


def read_saved(settings: Settings, ref: str) -> bytes | None:
    """저장된 사진 파일 바이트 (PC 경로 또는 Supabase 키)."""
    if not ref:
        return None
    if settings.use_cloud:
        from . import cloud
        try:
            return cloud.download(settings, ref)
        except Exception:
            return None
    p = Path(ref)
    return p.read_bytes() if p.exists() else None


def saved_link(settings: Settings, ref: str, expires_sec: int = 3600) -> str | None:
    """인터넷 모드: 1시간 동안 유효한 내려받기 주소. PC 모드에서는 None."""
    if not (settings.use_cloud and ref):
        return None
    from . import cloud
    try:
        res = cloud.bucket(settings).create_signed_url(ref, expires_sec, {"download": True})
        return res.get("signedURL") or res.get("signedUrl") or res.get("signed_url")
    except Exception:
        return None
