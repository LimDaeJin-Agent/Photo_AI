"""보정 게이지, 분류 드롭다운, 인물 이름 기능 테스트 (API 키 없이)."""
from __future__ import annotations

from photo_agent import search
from photo_agent.categories import ALL, matches, needs_retag, normalize, options_for
from photo_agent.config import get_settings
from photo_agent.enhance import enhance
from photo_agent.ingest import ingest_path, save_bgr
from photo_agent.photo_index import PhotoIndex
from photo_agent.pipeline import analyze, set_names, split_names
from photo_agent.tagging import has_people, merge_tags
from tests.test_modules import scene


def S_(tmp_path):
    return get_settings(root=tmp_path, gemini_api_key="", supabase_url="", supabase_key="", app_password="")


def test_enhance_reports_progress_up_to_100(tmp_path):
    seen = []
    enhance(scene(1), S_(tmp_path), progress=lambda f, m: seen.append((f, m)))
    fracs = [f for f, _ in seen]
    assert fracs[0] == 0.0 and fracs[-1] == 1.0
    assert all(b >= a for a, b in zip(fracs, fracs[1:]))      # 줄어들지 않음
    assert len(seen) >= 6 and "완료" in seen[-1][1]


def test_normalize_maps_to_fixed_options():
    t = normalize({"subject": "인물 사진", "environment": "바다 물가", "gender": "남녀함께",
                   "age": "젊은 층", "theme": "여행", "season": "한여름"})
    assert t["subject"] == "인물"
    assert t["environment"] == "바다·물가"
    assert t["gender"] == "남녀 함께"
    assert t["age"] == "사람 없음" or t["age"] in ("아동", "청소년", "청년", "중년", "노년", "여러 연령")
    assert t["theme"] == "여행"
    assert t["season"] == "여름"


def test_matches_and_dynamic_mood_options():
    recs = [{"id": "1", "tags": {"subject": "인물", "theme": "여행", "mood": ["따뜻한", "활기찬"]}},
            {"id": "2", "tags": {"subject": "풍경", "theme": "여행", "mood": ["차분한"]}}]
    assert [r["id"] for r in recs if matches(r, {"subject": "인물", "theme": ALL})] == ["1"]
    assert [r["id"] for r in recs if matches(r, {"mood": "차분한"})] == ["2"]
    assert set(options_for("mood", recs)) == {"따뜻한", "활기찬", "차분한"}
    assert needs_retag({"tags": {"caption": "옛 태그"}}) and not needs_retag(
        {"tags": {k: "x" for k in ("subject", "environment", "gender", "age", "theme", "season", "time_of_day")}})


def test_saved_list_newest_first_and_readable(tmp_path):
    from photo_agent.enhance import basic_enhance
    from photo_agent.ingest import load_bgr
    from photo_agent.storage import list_saved, read_saved, save_approved
    S = S_(tmp_path)
    items = []
    for n in ("첫번째.jpg", "두번째.jpg"):
        p = S.root / "in" / n
        save_bgr(scene(len(n)), p)
        items.append(ingest_path(p, S))
    for it in items:
        save_approved(it, basic_enhance(load_bgr(it.path))[0], S, method="basic")
    rows = list_saved(S)
    assert [r["name"] for r in rows][0] in ("첫번째.jpg", "두번째.jpg") and len(rows) == 2
    assert rows[0]["approved_at"] >= rows[1]["approved_at"]
    assert read_saved(S, rows[0]["enhanced"])[:2] == b"\xff\xd8"   # JPEG
    assert read_saved(S, "없는/파일.jpg") is None


def test_app_all_photos_tab_renders(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from photo_agent.enhance import basic_enhance
    from photo_agent.ingest import load_bgr
    from photo_agent.storage import save_approved
    for k, v in {"PHOTO_ROOT": str(tmp_path), "SUPABASE_URL": "", "SUPABASE_SERVICE_KEY": "",
                 "APP_PASSWORD": "", "GEMINI_API_KEY": ""}.items():
        monkeypatch.setenv(k, v)
    S = S_(tmp_path)
    p = S.root / "in" / "여행사진.jpg"
    save_bgr(scene(9), p)
    it = ingest_path(p, S)
    save_approved(it, basic_enhance(load_bgr(it.path))[0], S, method="basic")

    app = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception
    assert any("저장한 사진 1쌍" in m.value for m in at.markdown)
    assert any("여행사진.jpg" in c.value for c in at.caption)
    at.radio(key="all_view").set_value("나란히").run()
    assert not at.exception


def test_names_saved_kept_on_retag_and_searchable(tmp_path):
    S = S_(tmp_path)
    p = S.root / "in" / "a.jpg"
    save_bgr(scene(3), p)
    item = ingest_path(p, S)
    analyze([item], S)
    assert "face_count" in PhotoIndex(S).get(item.id)["tags"]

    set_names(item.id, split_names("엄마, 아빠 / 민수"), S)
    rec = PhotoIndex(S).get(item.id)
    assert rec["tags"]["names"] == ["엄마", "아빠", "민수"]
    assert has_people(rec["tags"])
    assert merge_tags(rec["tags"], {"subject": "풍경"})["names"] == ["엄마", "아빠", "민수"]

    other = {"id": "zz", "tags": {"names": ["삼촌"]}}
    r = search.search("엄마 나온 사진", [rec, other], S)
    assert r.method == "people" and r.ids == [item.id]
