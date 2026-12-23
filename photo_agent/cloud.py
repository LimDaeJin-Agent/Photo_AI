"""Supabase 연결 (인터넷 배포용).

- Storage 버킷(기본 'photos', 비공개):
    uploads/<사진id><확장자>            업로드 원본 (검색 화면용)
    original/<날짜>/<이름>_<id8>.<확장자>  승인된 원본
    enhanced/<날짜>/<이름>_<id8>_enhanced.jpg  승인된 보정본
- DB 테이블: photos(사진 정보·태그), saved_pairs(승인 기록), people(인물 얼굴 특징)
  테이블 만들기: supabase/schema.sql 을 Supabase SQL Editor 에서 실행

서버에서만 service_role 키를 쓰고, 테이블은 RLS 로 외부 접근을 막는다.
"""
from __future__ import annotations

from functools import lru_cache

from .config import Settings

CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
                 ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff"}


@lru_cache(maxsize=2)
def _client(url: str, key: str):
    from supabase import create_client
    return create_client(url, key)


def client(settings: Settings):
    if not settings.use_cloud:
        raise RuntimeError("SUPABASE_URL / SUPABASE_SERVICE_KEY 가 설정되지 않았습니다.")
    return _client(settings.supabase_url, settings.supabase_key)


def table(settings: Settings, name: str):
    return client(settings).table(name)


def bucket(settings: Settings):
    return client(settings).storage.from_(settings.supabase_bucket)


def upload(settings: Settings, key: str, data: bytes, ext: str = ".jpg") -> str:
    bucket(settings).upload(key, data, {"content-type": CONTENT_TYPES.get(ext.lower(), "application/octet-stream"),
                                        "upsert": "true"})
    return key


def download(settings: Settings, key: str) -> bytes:
    return bucket(settings).download(key)


def exists(settings: Settings, key: str) -> bool:
    try:
        return bool(bucket(settings).exists(key))
    except Exception:
        return False


def check(settings: Settings) -> dict:
    """연결 점검: 테이블 3개와 버킷 접근 여부."""
    out = {}
    for t in ("photos", "saved_pairs", "people"):
        try:
            table(settings, t).select("*").limit(1).execute()
            out[t] = "OK"
        except Exception as e:
            out[t] = f"실패: {str(e)[:120]}"
    try:
        client(settings).storage.get_bucket(settings.supabase_bucket)
        out["bucket:" + settings.supabase_bucket] = "OK"
    except Exception as e:
        out["bucket:" + settings.supabase_bucket] = f"실패: {str(e)[:120]}"
    return out


if __name__ == "__main__":
    from .config import get_settings
    for k, v in check(get_settings()).items():
        print(f"{k:20s} {v}")
