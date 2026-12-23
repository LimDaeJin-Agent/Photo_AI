"""사진 분류 기준 (찾아보기 탭의 드롭다운).

고정 선택지가 있는 항목은 AI 에게 선택지 중에서만 고르게 하고, 벗어난 답은 '기타'로 맞춘다.
분위기(mood)는 자유 단어라 드롭다운 선택지를 저장된 태그에서 만든다.
성별·나이는 사진 속 '겉보기' 추정값이다.
"""
from __future__ import annotations

# 태그 키, 화면 이름, 선택지 (None = 저장된 값에서 선택지 생성)
CATEGORIES: list[tuple[str, str, list[str] | None]] = [
    ("subject", "주제", ["인물", "풍경", "음식", "동물", "건축물", "사물", "행사", "문서·화면", "기타"]),
    ("environment", "환경", ["실내", "도심", "자연", "바다·물가", "산", "공원", "기타"]),
    ("gender", "성별", ["남성", "여성", "남녀 함께", "사람 없음"]),
    ("age", "나이", ["아동", "청소년", "청년", "중년", "노년", "여러 연령", "사람 없음"]),
    ("theme", "테마", ["여행", "가족", "일상", "음식", "축제·행사", "업무", "스포츠·운동", "반려동물", "기타"]),
    ("mood", "분위기", None),
    ("season", "계절", ["봄", "여름", "가을", "겨울", "알수없음"]),
    ("time_of_day", "시간대", ["아침", "낮", "저녁", "밤", "알수없음"]),
]
CATEGORY_KEYS = [k for k, _, _ in CATEGORIES]
FIXED_KEYS = [k for k, _, opts in CATEGORIES if opts]
ALL = "전체"


def options_for(key: str, records: list[dict]) -> list[str]:
    """드롭다운 선택지. 고정 목록 + (분위기처럼) 실제 저장된 값."""
    fixed = dict((k, o) for k, _, o in CATEGORIES)[key]
    if fixed:
        return fixed
    seen: dict[str, int] = {}
    for r in records:
        for v in _values(r.get("tags"), key):
            seen[v] = seen.get(v, 0) + 1
    return [v for v, _ in sorted(seen.items(), key=lambda x: (-x[1], x[0]))]


def _values(tags: dict | None, key: str) -> list[str]:
    v = (tags or {}).get(key)
    if v is None:
        return []
    return [str(x).strip() for x in v] if isinstance(v, list) else [str(v).strip()]


def _canon(s: str) -> str:
    return s.replace("·", "").replace(" ", "").replace("/", "").replace(",", "")


def normalize(tags: dict) -> dict:
    """AI 답을 선택지에 맞춘다 (공백·표기 차이 보정, 목록 밖이면 '기타'/'알수없음')."""
    out = dict(tags)
    for key, _, opts in CATEGORIES:
        if not opts or key not in out:
            continue
        vals = _values(out, key)
        fixed = []
        for v in vals:
            cv = _canon(v)
            hit = next((o for o in opts if _canon(o) == cv), None)
            if hit is None and cv:
                hit = next((o for o in opts if cv in _canon(o) or _canon(o) in cv), None)
            fallback = "기타" if "기타" in opts else ("알수없음" if "알수없음" in opts else opts[-1])
            fixed.append(hit or fallback)
        out[key] = fixed[0] if fixed else out[key]
    return out


def matches(record: dict, selections: dict[str, str]) -> bool:
    """선택한 모든 조건을 만족하면 True ('전체'는 조건 없음)."""
    tags = record.get("tags") or {}
    for key, want in selections.items():
        if not want or want == ALL:
            continue
        if want not in _values(tags, key):
            return False
    return True


def needs_retag(record: dict) -> bool:
    """새 분류 항목(주제·환경·성별·나이·테마)이 없는 옛 태그인지."""
    tags = record.get("tags")
    return not tags or any(k not in tags for k in FIXED_KEYS)
