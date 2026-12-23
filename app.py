"""포토 정리 에이전트 화면 (Streamlit).

실행:  실행.bat  또는  .venv\\Scripts\\python.exe -m streamlit run app.py
"""
from __future__ import annotations

import hmac
import html
import io
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image


def _reload_if_code_changed() -> None:
    """GitHub 에서 새 코드가 들어오면 app.py 만 새로 읽히고 photo_agent 모듈은 예전 것이 남는다.
    photo_agent 파일 수정 시각이 바뀌었으면 예전 모듈을 지워 새로 불러오게 한다."""
    import sys
    pkg = Path(__file__).resolve().parent / "photo_agent"
    stamp = max((p.stat().st_mtime for p in pkg.glob("*.py")), default=0.0)
    loaded = sys.modules.get("photo_agent")
    if loaded is not None and getattr(loaded, "_code_stamp", None) != stamp:
        for name in [m for m in sys.modules if m == "photo_agent" or m.startswith("photo_agent.")]:
            del sys.modules[name]
    import photo_agent
    photo_agent._code_stamp = stamp


_reload_if_code_changed()

from photo_agent import people  # noqa: E402
from photo_agent.config import SUPPORTED_EXT, get_settings
from photo_agent.enhance import enhance
from photo_agent.ingest import PhotoItem, ingest_bytes, load_bgr
from photo_agent.photo_index import PhotoIndex, record_image_bytes
from photo_agent.categories import ALL, CATEGORIES, matches, needs_retag, options_for
from photo_agent.pipeline import analyze, retag_old, split_names
from photo_agent.search import search
from photo_agent.storage import list_saved, read_saved, save_approved, saved_link
from photo_agent.style_intent import Interpretation, interpret
from photo_agent.tagging import has_people, tags_to_text

st.set_page_config(page_title="포토 정리 에이전트", page_icon="📷", layout="wide")


def _load_secrets_into_env() -> None:
    """Streamlit Cloud 의 Secrets 값을 환경변수로 옮긴다 (PC 에서는 .env 를 쓴다)."""
    try:
        items = dict(st.secrets)
    except Exception:
        return
    for k, v in items.items():
        if isinstance(v, (str, int, float)) and not os.getenv(k):
            os.environ[k] = str(v)


_load_secrets_into_env()
S = get_settings()
ss = st.session_state


def _password_gate() -> None:
    if not S.app_password or ss.get("authed"):
        return
    st.title("📷 포토 정리 에이전트")
    with st.form("login"):
        pw = st.text_input("접속 비밀번호", type="password")
        ok = st.form_submit_button("들어가기", type="primary")
    if ok:
        if hmac.compare_digest(pw.encode(), S.app_password.encode()):
            ss.authed = True
            st.rerun()
        st.error("비밀번호가 맞지 않습니다.")
    st.stop()


_password_gate()
ss.setdefault("analysis", None)
ss.setdefault("enhanced", {})     # pid -> EnhanceResult
ss.setdefault("decided", {})      # pid -> "saved" | "skipped"
ss.setdefault("skipped_files", [])
ss.setdefault("saved_files", {})   # pid -> 보정본 JPEG 바이트 (내려받기용)


@st.cache_data(show_spinner=False, max_entries=2000)
def thumb(path: str, side: int = 360) -> Image.Image:
    img = Image.open(path)
    from PIL import ImageOps
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((side, side))
    return img


@st.cache_data(show_spinner=False, max_entries=2000)
def record_thumb(pid: str, storage_key: str | None, path: str | None, side: int = 360) -> Image.Image | None:
    data = record_image_bytes({"path": path, "storage_key": storage_key}, S)
    if not data:
        return None
    from PIL import ImageOps
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((side, side))
    return img


@st.cache_data(show_spinner="요청 해석 중…", max_entries=300)
def understand(text: str) -> Interpretation:
    return interpret(text, S)


def current_style() -> dict | None:
    text = ss.get("req_text", "")
    return understand(text).style if text.strip() else None


@st.cache_data(show_spinner=False, ttl=60)
def load_records() -> list[dict]:
    return PhotoIndex(S).all()


@st.cache_data(show_spinner=False, ttl=60)
def load_saved() -> list[dict]:
    return list_saved(S)


@st.cache_data(show_spinner=False, max_entries=500)
def saved_thumb(ref: str, side: int = 480) -> Image.Image | None:
    data = read_saved(S, ref)
    if not data:
        return None
    from PIL import ImageOps
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((side, side))
    return img


def encode_jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    show_bgr(arr, side=100_000).save(buf, format="JPEG", quality=95, subsampling=0)
    return buf.getvalue()


def show_bgr(arr: np.ndarray, side: int = 1400) -> Image.Image:
    img = Image.fromarray(np.ascontiguousarray(arr[:, :, ::-1]))
    img.thumbnail((side, side))
    return img


# ---------------- 사이드바 ----------------
with st.sidebar:
    st.header("설정")
    if S.ai_editor:
        st.success(f"AI 보정: {S.ai_editor_label}")
    else:
        st.warning("AI 보정 키 없음 — 기본 보정만 합니다.\n\n"
                   "무료 AI 보정은 CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN 을 넣으면 켜집니다.")
    if S.has_gemini:
        st.caption(f"태그·검색: Gemini {S.vision_model}")
    else:
        st.caption("태그·검색: Gemini 키 없음 (키워드 검색만)")
    threshold = st.slider("묶음 민감도 (높을수록 더 많이 묶음)", 0.10, 0.40, S.group_threshold, 0.01)
    strength = st.slider("보정 강도", 0, 100, 60, 5,
                         help="30 은 은은하게, 60 은 확실히 티 나게, 100 은 강하게") / 100
    use_ai = st.toggle(f"AI 보정 사용", value=bool(S.ai_editor), disabled=not S.ai_editor)
    rq1, rq2 = st.columns([3, 1], vertical_alignment="bottom")
    extra = rq1.text_input("보정 요청 (선택)", placeholder="예: 노을 진 느낌으로", key="req_text",
                           help="'화사하게·따뜻하게' 같은 단어는 바로, '사진이 칙칙해'·'필름 카메라 감성' 같은 "
                                "문장은 의미 유사도 검색으로 해석해 반영합니다. AI 가 없어도 기본 보정에 적용됩니다.")
    if rq2.button("적용", type="primary", width="stretch", disabled=not extra.strip()):
        ss.applied_text = extra
        ss.apply_pending = True
    if extra.strip():
        it = understand(extra)
        if ss.get("applied_text") != extra:
            st.caption("[적용]을 누르면 이 요청으로 사진을 다시 보정합니다.")
        if it.understood:
            st.success(f"이해한 내용: {it.summary()}")
            detail = it.note
            if it.matches:
                detail += " — " + ", ".join(f"'{p}' {s:.2f}" for p, s in it.matches)
            st.caption(detail)
        else:
            st.warning(it.note)
            if it.matches:
                st.caption("혹시 이런 뜻인가요? " + " / ".join(f"'{p}'" for p, _ in it.matches)
                           + "\n\n이렇게 더 구체적으로 써 보세요: 밝게, 따뜻하게, 시원하게, 생생하게, 선명하게, 부드럽게")
    if S.use_cloud:
        st.caption(f"저장 위치: Supabase Storage `{S.supabase_bucket}` 버킷\n\n"
                   "원본: `original/날짜/`\n\n보정본: `enhanced/날짜/`")
    else:
        st.caption(f"저장 위치\n\n원본: `{S.original_dir}`\n\n보정본: `{S.enhanced_dir}`")
    if S.app_password and st.button("잠그기"):
        ss.authed = False
        st.rerun()

tab1, tab2, tab3, tab4 = st.tabs(["① 정리하기", "② 찾아보기", "③ 인물 등록", "④ 전체 사진"])


GAUGE_CSS = """
<style>
.pg-wrap{margin:6px 0 14px}
.pg-head{display:flex;justify-content:space-between;font-size:0.92rem;margin-bottom:4px}
.pg-head b{font-variant-numeric:tabular-nums}
.pg-track{height:18px;border-radius:9px;background:#ECEFF3;overflow:hidden}
.pg-fill{height:100%;border-radius:9px;transition:width .15s linear;
  background-image:linear-gradient(45deg,rgba(255,255,255,.25) 25%,transparent 25%,transparent 50%,
  rgba(255,255,255,.25) 50%,rgba(255,255,255,.25) 75%,transparent 75%,transparent);
  background-size:24px 24px;animation:pg-move 0.8s linear infinite}
.pg-done{animation:none}
.pg-msg{font-size:0.8rem;color:#6B7280;margin-top:3px}
@keyframes pg-move{from{background-position:0 0}to{background-position:24px 0}}
</style>
"""


class Gauge:
    """애니메이션 게이지: 목표값까지 1%씩 차오르며, 줄무늬가 흐른다."""

    def __init__(self, title: str, color: str):
        self.title, self.color, self.cur = title, color, 0.0
        self.ph = st.empty()
        self._draw(0.0, "대기 중")

    def _draw(self, v: float, msg: str) -> None:
        pct = int(round(v * 100))
        done = " pg-done" if pct >= 100 else ""
        self.ph.markdown(
            f'<div class="pg-wrap"><div class="pg-head"><span>{self.title}</span><b>{pct}%</b></div>'
            f'<div class="pg-track"><div class="pg-fill{done}" style="width:{pct}%;background-color:{self.color}">'
            f'</div></div><div class="pg-msg">{html.escape(msg)}</div></div>', unsafe_allow_html=True)

    def set(self, target: float, msg: str, animate: bool = True) -> None:
        target = max(0.0, min(1.0, target))
        if animate and target > self.cur:
            n = max(1, min(15, int((target - self.cur) * 100)))
            for k in range(1, n + 1):
                self._draw(self.cur + (target - self.cur) * k / n, msg)
                time.sleep(0.01)
        self.cur = target
        self._draw(target, msg)

    def reset(self) -> None:
        self.cur = 0.0


def run_enhance(pids: list[str]) -> None:
    a = ss.analysis
    st.markdown(GAUGE_CSS, unsafe_allow_html=True)
    holder = st.empty()
    with holder.container(border=True):
        st.markdown("**보정 진행 상황**")
        total = Gauge("전체 진행", "#3B82F6")
        photo = Gauge("현재 사진 보정률", "#10B981")
    n = len(pids)
    for i, pid in enumerate(pids):
        item: PhotoItem = a.items[pid]
        photo.reset()

        def on_progress(f: float, msg: str, i=i, item=item) -> None:
            photo.set(f, f"{item.name} — {msg}")
            total.set((i + f) / n, f"{i + 1} / {n}장 보정 중", animate=False)

        on_progress(0.0, "시작")
        ss.enhanced[pid] = enhance(load_bgr(item.path), S, use_ai=use_ai, extra_request=extra,
                                   progress=on_progress, strength=strength, style=current_style())
        ss.decided.pop(pid, None)
    total.set(1.0, f"{n}장 보정 완료")
    time.sleep(0.6)
    holder.empty()


# ---------------- ① 정리하기 ----------------
with tab1:
    files = st.file_uploader("사진을 여러 장 올려 주세요", accept_multiple_files=True,
                             type=[e.lstrip(".") for e in SUPPORTED_EXT])
    if st.button("🔍 분석 시작", type="primary", disabled=not files):
        items, skipped = [], []
        for f in files:
            try:
                items.append(ingest_bytes(f.name, f.getvalue(), S))
            except ValueError as e:
                skipped.append(str(e))
        uniq = list({it.id: it for it in items}.values())
        bar = st.progress(0.0, "시작")
        ss.analysis = analyze(uniq, S, threshold=threshold, progress=lambda p, m: bar.progress(min(p, 1.0), m))
        bar.empty()
        load_records.clear()
        ss.enhanced, ss.decided, ss.skipped_files, ss.saved_files = {}, {}, skipped, {}

    a = ss.analysis
    if ss.get("apply_pending") and not a:
        ss.apply_pending = False
        st.info("보정 요청을 저장했습니다. 사진을 올리고 [분석 시작] 후 보정하면 이 요청이 적용됩니다.")
    if a:
        if ss.pop("apply_pending", False):
            # 비교 중인(아직 승인 안 한) 사진이 있으면 그 사진들을, 없으면 대표 사진들을 다시 보정
            targets = [pid for pid in ss.enhanced if pid not in ss.decided] or [g.representative for g in a.groups]
            st.toast(f"'{ss.get('applied_text', '')}' 요청으로 {len(targets)}장 보정합니다")
            run_enhance(targets)
        for msg in ss.skipped_files:
            st.warning(f"건너뜀 — {msg}")
        dup = sum(len(g.members) for g in a.groups if len(g.members) > 1)
        c1, c2, c3 = st.columns(3)
        c1.metric("사진", len(a.items))
        c2.metric("묶음", len(a.groups))
        c3.metric("중복 묶음에 속한 사진", dup)

        b1, b2 = st.columns(2)
        if b1.button("⭐ 대표 사진 모두 보정"):
            run_enhance([g.representative for g in a.groups])
        if b2.button("모든 사진 보정"):
            run_enhance(list(a.items))

        st.subheader("1·2단계: 묶음과 대표 사진")
        for g in a.groups:
            title = f"묶음 {g.id + 1} — {len(g.members)}장" + ("" if len(g.members) > 1 else " (중복 없음)")
            with st.expander(title, expanded=len(g.members) > 1):
                ranked = sorted(g.members, key=lambda i: -g.scores[i].total)
                cols = st.columns(min(5, len(ranked)))
                for k, pid in enumerate(ranked):
                    it, sc = a.items[pid], g.scores[pid]
                    with cols[k % len(cols)]:
                        star = "⭐ 대표  " if pid == g.representative else ""
                        st.image(thumb(it.path), width="stretch")
                        st.markdown(f"**{star}{sc.total:.2f}점**  \n{it.name}")
                        if sc.reasons:
                            st.caption(" · ".join(sc.reasons))
                        cc1, cc2 = st.columns(2)
                        if pid != g.representative and cc1.button("대표로", key=f"rep_{pid}"):
                            g.representative = pid
                            st.rerun()
                        if cc2.button("보정", key=f"enh_{pid}"):
                            run_enhance([pid])

        pending = [pid for pid in ss.enhanced if pid not in ss.decided]
        done = [pid for pid in ss.enhanced if pid in ss.decided]
        if ss.enhanced:
            st.subheader("3·4단계: 원본 | 보정본 비교")
        for pid in pending:
            it, res = a.items[pid], ss.enhanced[pid]
            st.markdown(f"#### {it.name}")
            (st.success if res.method == "ai" else st.info)(res.reason)
            st.caption("적용: " + " → ".join(res.steps) + (f"  |  검사: {res.checks}" if res.checks else ""))
            left, right = st.columns(2)
            left.image(thumb(it.path, 1400), caption="원본", width="stretch")
            right.image(show_bgr(res.image), caption="보정본", width="stretch")
            x1, x2, x3 = st.columns(3)
            if x1.button("✅ 승인 저장", key=f"ok_{pid}", type="primary", width="stretch"):
                pair = save_approved(it, res.image, S, method=res.method, checks=res.checks)
                ss.decided[pid] = f"저장됨: {pair.original.name} / {pair.enhanced.name}"
                ss.saved_files[pid] = encode_jpeg(res.image)
                load_records.clear()
                load_saved.clear()
                st.rerun()
            if x2.button("🔄 다시 보정", key=f"re_{pid}", width="stretch"):
                run_enhance([pid])
                st.rerun()
            if x3.button("건너뛰기", key=f"skip_{pid}", width="stretch"):
                ss.decided[pid] = "건너뜀"
                st.rerun()
            st.divider()
        for pid in done:
            it = a.items[pid]
            d1, d2, d3 = st.columns([3, 1, 1])
            d1.caption(f"{it.name} — {ss.decided[pid]}")
            if pid in ss.saved_files:
                d2.download_button("원본 받기", Path(it.path).read_bytes(), file_name=it.name,
                                   key=f"dlo_{pid}", width="stretch")
                d3.download_button("보정본 받기", ss.saved_files[pid],
                                   file_name=f"{Path(it.name).stem}_enhanced.jpg", mime="image/jpeg",
                                   key=f"dle_{pid}", width="stretch")


def photo_grid(recs: list[dict], ncol: int = 4) -> None:
    cols = st.columns(ncol)
    for k, r in enumerate(recs):
        with cols[k % ncol]:
            img = record_thumb(r["id"], r.get("storage_key"), r.get("path"))
            if img is not None:
                st.image(img, width="stretch")
            tags = r.get("tags") or {}
            st.caption(tags.get("caption") or r.get("name", ""))
            chips = [str(tags[k2]) for k2 in ("subject", "environment", "theme") if tags.get(k2)]
            if tags.get("names"):
                chips.insert(0, "👤 " + ", ".join(tags["names"]))
            if chips:
                st.caption(" · ".join(chips))
            with st.popover("태그"):
                st.write(tags_to_text(tags) or "태그 없음")


# ---------------- ② 찾아보기 ----------------
with tab2:
    records = load_records()
    old = [r for r in records if needs_retag(r)]
    head1, head2 = st.columns([3, 1])
    head1.caption(f"검색 대상: 지금까지 분석한 사진 {len(records)}장")
    if old and S.has_gemini and head2.button(f"분류 없는 사진 {len(old)}장 분류하기", width="stretch"):
        bar = st.progress(0.0, "시작")
        retag_old(S, progress=lambda p, m: bar.progress(min(p, 1.0), m))
        bar.empty()
        load_records.clear()
        st.rerun()

    st.markdown("**분류 기준으로 고르기**")
    sel: dict[str, str] = {}
    cat_cols = st.columns(4)
    for k, (key, label, _) in enumerate(CATEGORIES):
        opts = [ALL] + options_for(key, records)
        sel[key] = cat_cols[k % 4].selectbox(label, opts, key=f"cat_{key}")
    active = {k: v for k, v in sel.items() if v != ALL}
    filtered = [r for r in records if matches(r, active)]

    q = st.text_input("말로 더 좁히기 (선택)",
                      placeholder="예: 바다에서 찍은 따뜻한 분위기 사진 / 엄마 나온 사진")
    if st.button("찾기", type="primary"):
        ss.search_q = q.strip()
    query = ss.get("search_q", "")

    if query:
        res = search(query, filtered, S)
        label = {"gemini": "AI 검색", "keyword": "키워드 검색", "people": "인물 검색", "all": "전체"}[res.method]
        recs = {r["id"]: r for r in filtered}
        shown = [recs[i] for i in res.ids if i in recs]
        st.write(f"**{len(shown)}장** 찾음 — \"{query}\" ({label}) {res.note}")
    else:
        shown = filtered
        cond = ", ".join(f"{dict((k, l) for k, l, _ in CATEGORIES)[k]}={v}" for k, v in active.items())
        st.write(f"**{len(shown)}장**" + (f" — {cond}" if cond else " — 전체"))
    photo_grid(shown)


# ---------------- ③ 인물 등록 ----------------
with tab3:
    st.markdown("#### 사진 속 사람 이름 적기")
    st.caption("사람이 찍힌 사진만 모았습니다. 사진 아래 칸에 찍힌 사람 이름을 적고 [이름 저장]을 누르세요. "
               "여러 명이면 쉼표로 구분합니다 (예: 엄마, 아빠). 저장한 이름은 ② 찾아보기에서 검색됩니다.")
    all_recs = load_records()
    person_recs = [r for r in all_recs if has_people(r.get("tags"))]
    if not person_recs:
        st.info("아직 사람이 찍힌 사진이 없습니다. ① 정리하기에서 사진을 올리고 분석해 주세요.")
    else:
        with st.form("names_form"):
            ncol = 4
            cols = st.columns(ncol)
            inputs: dict[str, str] = {}
            for k, r in enumerate(person_recs):
                with cols[k % ncol]:
                    img = record_thumb(r["id"], r.get("storage_key"), r.get("path"))
                    if img is not None:
                        st.image(img, width="stretch")
                    now = ", ".join((r.get("tags") or {}).get("names") or [])
                    inputs[r["id"]] = st.text_input("이름", value=now, key=f"names_{r['id']}",
                                                    placeholder="예: 엄마, 아빠", label_visibility="collapsed")
            saved = st.form_submit_button("💾 이름 저장", type="primary")
        if saved:
            index = PhotoIndex(S)
            changed = 0
            for r in person_recs:
                new = split_names(inputs[r["id"]])
                if new != ((r.get("tags") or {}).get("names") or []):
                    tags = dict(index.get(r["id"]).get("tags") or {})
                    tags["names"] = new
                    index.upsert(r["id"], tags=tags)
                    changed += 1
            index.save()
            load_records.clear()
            st.success(f"{changed}장의 이름을 저장했습니다." if changed else "바뀐 이름이 없습니다.")

    st.divider()
    with st.expander("얼굴 자동 인식으로 인물 등록 (선택, 얼굴 모델 필요)"):
        if not people.available(S):
            st.info(
                "얼굴 자동 인식을 쓰려면 얼굴 모델 파일 2개를 `models` 폴더에 넣어 주세요.\n\n"
                "- face_detection_yunet_2023mar.onnx\n- face_recognition_sface_2021dec.onnx\n\n"
                "github.com/opencv/opencv_zoo 저장소의 models 폴더에서 받을 수 있습니다. "
                "모델이 없어도 위에서 사진마다 이름을 적으면 이름 검색이 됩니다."
            )
        else:
            name = st.text_input("이름 (예: 엄마)")
            ref = st.file_uploader("얼굴이 1명만 나온 사진", type=["jpg", "jpeg", "png"], key="ref")
            if st.button("등록", disabled=not (name and ref)):
                with tempfile.NamedTemporaryFile(suffix=Path(ref.name).suffix, delete=False) as tmp:
                    tmp.write(ref.getvalue())
                try:
                    n = people.register_person(name, tmp.name, S)
                    st.success(f"{name} 등록 완료 (얼굴 {n}장)")
                except (ValueError, RuntimeError) as e:
                    st.error(str(e))
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            st.write("등록된 인물:", ", ".join(people.load_people(S)) or "없음")


# ---------------- ④ 전체 사진 ----------------
@st.cache_data(show_spinner=False, ttl=1800)
def cached_link(ref: str) -> str | None:
    return saved_link(S, ref)


def _download(col, label: str, ref: str, file_name: str, key: str) -> None:
    if S.use_cloud:
        url = cached_link(ref)
        if url:
            col.link_button(label, url, width="stretch")
        else:
            col.button(label, disabled=True, key=key, width="stretch")
    else:
        data = read_saved(S, ref)
        col.download_button(label, data or b"", file_name=file_name, key=key,
                            disabled=data is None, width="stretch")


with tab4:
    saved = load_saved()
    top1, top2, top3, top4 = st.columns([2, 2, 2, 1])
    top1.markdown(f"#### 저장한 사진 {len(saved)}쌍")
    view = top2.radio("보기", ["보정본", "원본", "나란히"], horizontal=True, key="all_view")
    order = top3.radio("정렬", ["최신순", "오래된순"], horizontal=True, key="all_order")
    if top4.button("새로고침", width="stretch"):
        load_saved.clear()
        st.rerun()
    name_q = st.text_input("파일 이름으로 찾기 (선택)", key="all_name", placeholder="예: 여행")

    rows = saved if order == "최신순" else list(reversed(saved))
    if name_q.strip():
        rows = [r for r in rows if name_q.strip().lower() in (r.get("name") or "").lower()]

    if not rows:
        st.info("아직 승인 저장한 사진이 없습니다. ① 정리하기에서 보정 후 [승인 저장]을 누르면 여기에 모입니다."
                if not saved else "조건에 맞는 사진이 없습니다.")
    else:
        per_page = 12
        pages = (len(rows) - 1) // per_page + 1
        page = st.number_input(f"페이지 (전체 {pages}쪽)", 1, pages, 1, key="all_page") if pages > 1 else 1
        chunk = rows[(page - 1) * per_page: page * per_page]

        ncol = 2 if view == "나란히" else 4
        cols = st.columns(ncol)
        for k, r in enumerate(chunk):
            with cols[k % ncol]:
                with st.container(border=True):
                    if view == "나란히":
                        c1, c2 = st.columns(2)
                        for c, ref, cap in ((c1, r["original"], "원본"), (c2, r["enhanced"], "보정본")):
                            img = saved_thumb(ref)
                            if img is not None:
                                c.image(img, caption=cap, width="stretch")
                    else:
                        img = saved_thumb(r["enhanced"] if view == "보정본" else r["original"])
                        if img is not None:
                            st.image(img, width="stretch")
                        else:
                            st.caption("(사진을 불러올 수 없음)")
                    when = str(r.get("approved_at") or "")[:16].replace("T", " ")
                    how = "AI 보정" if r.get("method") == "ai" else "기본 보정"
                    st.caption(f"**{r.get('name', '')}**  \n{when} · {how}")
                    stem = Path(r.get("name") or "photo").stem
                    d1, d2 = st.columns(2)
                    _download(d1, "원본", r["original"], r.get("name") or Path(r["original"]).name,
                              f"all_o_{k}_{page}")
                    _download(d2, "보정본", r["enhanced"], f"{stem}_enhanced.jpg", f"all_e_{k}_{page}")
