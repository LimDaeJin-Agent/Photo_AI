"""보정 요청 해석 테스트: 키워드 → 의미 유사도(가짜 임베딩) → 글자 유사도 → 이해 못함."""
from __future__ import annotations

import numpy as np

from photo_agent import style_intent as si
from photo_agent.config import get_settings
from photo_agent.enhance import basic_enhance
from tests.test_modules import scene


def S_(tmp_path, **kw):
    return get_settings(root=tmp_path, **kw)


def test_keyword_first_with_modifiers(tmp_path):
    it = si.interpret("조금만 따뜻하게", S_(tmp_path))
    assert it.method == "keyword" and it.understood
    assert it.style["warm"] == 0.5                       # '조금' → 절반
    strong = si.interpret("훨씬 밝게", S_(tmp_path))
    assert strong.style["bright"] == 1.5


def test_fuzzy_when_no_key(tmp_path):
    it = si.interpret("필름카메라 감성으로 해줘", S_(tmp_path))      # 키워드 없음, 키 없음
    assert it.method == "fuzzy" and it.understood
    assert it.matches[0][0] in ("필름 카메라 감성", "빈티지한 필름 느낌")
    assert it.style["sat"] < 0 and it.style["warm"] > 0


def test_not_understood_gives_suggestions(tmp_path):
    it = si.interpret("고양이 사료 추천", S_(tmp_path))
    assert not it.understood and it.method == "none"
    assert len(it.matches) == 3 and all(v == 0 for v in it.style.values())


def test_embedding_search_used_when_key(tmp_path, monkeypatch):
    """가짜 임베딩: '노을' 문장은 '노을 진 느낌' 예시와 가깝게 만든다."""
    phrases = [p for p, _ in si.STYLE_BANK]
    dim = len(phrases) + 1

    def fake_embed(texts, settings):
        out = []
        for t in texts:
            v = np.zeros(dim, np.float32)
            if t in phrases:
                v[phrases.index(t)] = 1.0
            elif "해 질" in t:                          # 사용자 문장 → '노을 진 느낌'과 유사도 약 0.95
                v[phrases.index("노을 진 느낌")] = 0.95
                v[phrases.index("황금빛 오후 햇살")] = 0.3
            else:
                v[-1] = 1.0
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    monkeypatch.setattr(si, "_embed", fake_embed)
    si._bank_cache.clear()
    S = S_(tmp_path, gemini_api_key="k")
    it = si.interpret("해 질 무렵 분위기로", S)
    assert it.method == "embedding" and it.understood
    assert it.matches[0][0] == "노을 진 느낌" and it.matches[0][1] > 0.9
    assert it.style["warm"] > 0.8
    assert list((tmp_path / "data").glob("style_bank_*.npy"))      # 예시 임베딩 저장 (재사용)

    other = si.interpret("내일 날씨 알려줘", S)                    # 무관한 문장 → 이해 못함
    assert not other.understood


def test_embedding_failure_falls_back_to_fuzzy(tmp_path, monkeypatch):
    def boom(texts, settings):
        raise RuntimeError("network down")
    monkeypatch.setattr(si, "_embed", boom)
    si._bank_cache.clear()
    it = si.interpret("필름카메라 감성", S_(tmp_path, gemini_api_key="k"))
    assert it.method == "fuzzy" and it.understood


def test_style_changes_result_contrast():
    img = scene(3)
    base = basic_enhance(img, strength=0.6, style={})[0]
    hi = basic_enhance(img, strength=0.6, style={"contrast": 1.0})[0]
    lo = basic_enhance(img, strength=0.6, style={"contrast": -1.0})[0]
    assert hi.std() > base.std() > lo.std()


def test_app_apply_button_without_photos(tmp_path, monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("PHOTO_ROOT", str(tmp_path))
    app = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=60).run()
    at.text_input(key="req_text").set_value("필름카메라 감성").run()
    assert any("이해한 내용" in s.value for s in at.success)
    btn = next(b for b in at.button if b.label == "적용")
    btn.click().run()
    assert not at.exception
    assert any("보정 요청을 저장했습니다" in i.value for i in at.info)
