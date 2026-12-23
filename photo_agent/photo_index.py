"""사진 정보 저장소: 사진 id → 경로, EXIF, AI 태그, 얼굴 특징.

- PC 모드: data/index.json
- 인터넷 모드(Supabase 설정 시): photos 테이블
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings

_lock = threading.Lock()
CLOUD_COLUMNS = ("id", "name", "storage_key", "taken_at", "gps", "tags", "faces")


class PhotoIndex:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.cloud = settings.use_cloud
        self.path: Path = settings.index_path
        self.data: dict[str, dict] = {}
        self._dirty: set[str] = set()
        if self.cloud:
            from . import cloud
            rows = cloud.table(settings, "photos").select(",".join(CLOUD_COLUMNS)).execute().data or []
            self.data = {r["id"]: r for r in rows}
        elif self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.data = {}

    def get(self, pid: str) -> dict:
        return self.data.get(pid, {})

    def upsert(self, pid: str, **fields) -> dict:
        rec = self.data.setdefault(pid, {"id": pid})
        rec.update({k: v for k, v in fields.items() if v is not None})
        self._dirty.add(pid)
        return rec

    def save(self) -> None:
        if self.cloud:
            if not self._dirty:
                return
            from . import cloud
            now = datetime.now(timezone.utc).isoformat()
            rows = [{**{k: self.data[p].get(k) for k in CLOUD_COLUMNS}, "updated_at": now} for p in self._dirty]
            cloud.table(self.settings, "photos").upsert(rows).execute()
            self._dirty.clear()
            return
        with _lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)
            self._dirty.clear()

    def all(self) -> list[dict]:
        if self.cloud:
            return [r for r in self.data.values() if r.get("storage_key")]
        return [r for r in self.data.values() if Path(r.get("path", "")).exists()]


def record_image_bytes(rec: dict, settings: Settings) -> bytes | None:
    """검색 화면에 보여줄 사진 바이트 (PC 파일 → 없으면 Supabase 에서 내려받기)."""
    p = rec.get("path")
    if p and Path(p).exists():
        return Path(p).read_bytes()
    if settings.use_cloud and rec.get("storage_key"):
        from . import cloud
        try:
            return cloud.download(settings, rec["storage_key"])
        except Exception:
            return None
    return None
