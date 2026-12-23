"""Supabase 모드 테스트: 실제 Supabase 대신 메모리 가짜(fake)로 저장 흐름을 확인한다."""
from __future__ import annotations

import pytest

from photo_agent import cloud
from photo_agent.config import get_settings
from photo_agent.enhance import basic_enhance
from photo_agent.ingest import ingest_path, load_bgr, save_bgr
from photo_agent.people import load_people
from photo_agent.photo_index import PhotoIndex, record_image_bytes
from photo_agent.pipeline import analyze
from photo_agent.storage import list_saved, save_approved
from tests.test_modules import scene


class _Q:
    def __init__(self, db, name):
        self.db, self.name, self.op, self.payload = db, name, "select", None

    def select(self, *_): self.op = "select"; return self
    def limit(self, *_): return self
    def order(self, *_, **__): return self
    def upsert(self, rows): self.op, self.payload = "upsert", rows; return self
    def insert(self, row): self.op, self.payload = "insert", row; return self

    def execute(self):
        rows = self.db.setdefault(self.name, [])
        if self.op == "upsert":
            for r in self.payload:
                rows[:] = [x for x in rows if x.get("id") != r["id"]] + [dict(r)]
        elif self.op == "insert":
            rows.append(dict(self.payload))
        return type("R", (), {"data": [dict(r) for r in rows]})()


@pytest.fixture
def S(tmp_path, monkeypatch):
    db, files = {}, {}
    monkeypatch.setattr(cloud, "table", lambda s, name: _Q(db, name))
    monkeypatch.setattr(cloud, "upload", lambda s, key, data, ext=".jpg": files.__setitem__(key, data) or key)
    monkeypatch.setattr(cloud, "download", lambda s, key: files[key])
    s = get_settings(root=tmp_path, gemini_api_key="", supabase_url="https://x.supabase.co",
                     supabase_key="k")
    s._db, s._files = db, files
    return s


def test_cloud_analyze_and_save(S):
    p = S.root / "in" / "가족 여행.jpg"
    save_bgr(scene(11), p)
    item = ingest_path(p, S)
    analyze([item], S)

    rows = S._db["photos"]
    assert rows[0]["id"] == item.id and rows[0]["storage_key"] == f"uploads/{item.id}.jpg"
    assert "path" not in rows[0]                       # PC 경로는 DB 에 올리지 않음
    assert f"uploads/{item.id}.jpg" in S._files

    rec = PhotoIndex(S).all()[0]                        # 서버 재시작 후처럼 DB 에서 다시 읽기
    assert record_image_bytes(rec, S) == S._files[rec["storage_key"]]

    enh, _ = basic_enhance(load_bgr(item.path))
    pair = save_approved(item, enh, S, method="basic")
    assert str(pair.original).startswith("original/") and str(pair.enhanced).startswith("enhanced/")
    assert pair.enhanced.name.endswith("_enhanced.jpg")
    assert all(ord(c) < 128 for c in str(pair.original))  # 한글 파일명 → 영문 키
    saved = list_saved(S)
    assert saved[0]["name"] == "가족 여행.jpg"
    assert not (S.original_dir / "가족 여행.jpg").exists()  # PC 폴더에는 저장하지 않음


def test_cloud_people_roundtrip(S):
    S._db["people"] = [{"name": "엄마", "embedding": [1.0, 0.0]}, {"name": "엄마", "embedding": [0.9, 0.1]}]
    assert len(load_people(S)["엄마"]) == 2
