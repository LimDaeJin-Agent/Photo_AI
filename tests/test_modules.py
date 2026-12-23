"""기능 모듈 테스트 (API 키 없이 동작). 실행: .venv\\Scripts\\python.exe -m pytest -q"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from photo_agent import guard, search
from photo_agent.config import get_settings
from photo_agent.enhance import basic_enhance, enhance, transfer_tone
from photo_agent.ingest import ingest_path, load_bgr, save_bgr
from photo_agent.pipeline import analyze
from photo_agent.storage import list_saved, save_approved


def scene(seed: int, h: int = 480, w: int = 640) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = rng.integers(40, 200, 3)
    for _ in range(12):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        if rng.random() < 0.5:
            cv2.circle(img, p, int(rng.integers(20, 90)), c, -1)
        else:
            cv2.rectangle(img, p, (p[0] + int(rng.integers(30, 160)), p[1] + int(rng.integers(30, 160))), c, -1)
    tex = rng.normal(0, 6, img.shape)
    return np.clip(img + tex, 0, 255).astype(np.uint8)


@pytest.fixture
def S(tmp_path):
    return get_settings(root=tmp_path, gemini_api_key="", supabase_url="", supabase_key="", app_password="")


def write(S, name, arr):
    p = S.root / "in" / name
    save_bgr(arr, p)
    return ingest_path(p, S)


def test_grouping_and_representative(S):
    a = scene(1)
    a_blur = cv2.GaussianBlur(a, (0, 0), 3)
    a_bright = cv2.convertScaleAbs(a, alpha=1.0, beta=12)
    a_shift = np.roll(a, 6, axis=1)
    b = scene(2)
    items = [write(S, n, x) for n, x in
             [("a1.jpg", a), ("a2.jpg", a_blur), ("a3.jpg", a_bright), ("a4.jpg", a_shift), ("b.jpg", b)]]
    res = analyze(items, S)
    sizes = sorted(len(g.members) for g in res.groups)
    assert sizes == [1, 4]
    big = next(g for g in res.groups if len(g.members) == 4)
    blur_id = items[1].id
    assert big.representative != blur_id
    assert big.scores[blur_id].total == min(s.total for s in big.scores.values())
    assert any("흐림" in r for r in big.scores[blur_id].reasons)


def test_basic_enhance_brightens_dark_photo():
    dark = (scene(3).astype(np.float32) * 0.35).astype(np.uint8)
    out, steps = basic_enhance(dark)
    assert out.shape == dark.shape
    assert out.mean() > dark.mean() + 15
    assert any("노출" in s for s in steps)


def test_enhance_without_key_falls_back(S):
    res = enhance(scene(4), S, use_ai=True)
    assert res.method == "basic" and "키 없음" in res.reason


def test_guard_accepts_tone_change_rejects_new_content(S):
    a = scene(5)
    toned = cv2.convertScaleAbs(a, alpha=1.15, beta=10)
    assert guard.check(a, toned, S).passed
    assert not guard.check(a, scene(6), S).passed
    wide = cv2.resize(a, (800, 480))
    assert not guard.check(a, wide, S).passed


def test_transfer_tone_keeps_resolution_and_detail():
    base = scene(7, 960, 1280)
    ai_small = cv2.convertScaleAbs(cv2.resize(base, (640, 480), interpolation=cv2.INTER_AREA), alpha=1.0, beta=20)
    out = transfer_tone(base, ai_small)
    assert out.shape == base.shape
    assert 15 < out.mean() - base.mean() < 25
    # 디테일 유지: 고주파 성분이 원본과 거의 같다
    hp = lambda x: x.astype(np.float32) - cv2.GaussianBlur(x.astype(np.float32), (0, 0), 2)
    assert np.abs(hp(out) - hp(base)).mean() < 2.0


def test_save_approved_pairs(S):
    it = write(S, "여행.jpg", scene(8))
    enh, _ = basic_enhance(load_bgr(it.path))
    p1 = save_approved(it, enh, S, method="basic")
    p2 = save_approved(it, enh, S, method="basic")
    assert p1.original.exists() and p1.enhanced.exists()
    assert p1.original.parent == S.original_dir and p1.enhanced.parent == S.enhanced_dir
    assert p1.enhanced.name == "여행_enhanced.jpg"
    assert p2.original.name == "여행_1.jpg"
    assert len(list_saved(S)) == 2


def test_keyword_search_without_key(S):
    recs = [
        {"id": "1", "name": "a.jpg", "tags": {"place": "바닷가", "mood": ["따뜻한", "평화로운"]}},
        {"id": "2", "name": "b.jpg", "tags": {"place": "산", "mood": ["차분한"]}},
        {"id": "3", "name": "c.jpg", "tags": {"place": "도심", "mood": ["따뜻한"]}},
    ]
    r = search.search("바닷가에서 찍은 따뜻한 분위기 사진 보여줘", recs, S)
    assert r.method == "keyword"
    assert r.ids[0] == "1" and "2" not in r.ids


def test_people_search_filters_by_face(S, monkeypatch):
    S.people_path.write_text(json.dumps({"엄마": [[1.0, 0.0]]}), encoding="utf-8")
    recs = [{"id": "1", "faces": [[0.99, 0.05]]}, {"id": "2", "faces": [[0.0, 1.0]]}, {"id": "3"}]
    r = search.search("엄마 나온 사진", recs, S)
    assert r.method == "people" and r.ids == ["1"]
