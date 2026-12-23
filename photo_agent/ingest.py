"""업로드 저장, 이미지 읽기/쓰기, EXIF(촬영시각·GPS) 추출.

윈도우 한글 경로에서 cv2.imread 가 실패하므로 입출력은 Pillow 로 하고,
처리용으로는 numpy BGR(uint8) 배열을 쓴다.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageOps

from .config import SUPPORTED_EXT, Settings


@dataclass
class PhotoItem:
    id: str                 # 파일 내용 해시 앞 16자
    path: str               # data/uploads 안의 사본 경로
    name: str               # 사용자가 올린 원래 파일명
    width: int
    height: int
    taken_at: float | None = None          # 유닉스 시각
    gps: tuple[float, float] | None = None  # (위도, 경도)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- 이미지 입출력 ----------
def open_pil(path: str | Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # 회전 정보 반영
    return img.convert("RGB")


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(img.convert("RGB"))[:, :, ::-1])


def bgr_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(arr[:, :, ::-1]))


def load_bgr(path: str | Path, max_side: int | None = None) -> np.ndarray:
    img = open_pil(path)
    if max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return pil_to_bgr(img)


def save_bgr(arr: np.ndarray, path: str | Path, exif: bytes | None = None, quality: int = 95) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"quality": quality, "subsampling": 0} if path.suffix.lower() in {".jpg", ".jpeg"} else {}
    if exif:
        kwargs["exif"] = exif
    bgr_to_pil(arr).save(path, **kwargs)
    return path


# ---------- EXIF ----------
_TAGS = {v: k for k, v in ExifTags.TAGS.items()}


def _to_deg(value) -> float:
    d, m, s = (float(x) for x in value)
    return d + m / 60 + s / 3600


def read_exif(path: str | Path) -> tuple[float | None, tuple[float, float] | None]:
    """(촬영시각, GPS) 반환. 없으면 None."""
    try:
        img = Image.open(path)
        exif = img.getexif()
    except Exception:
        return None, None
    taken = None
    raw = exif.get_ifd(ExifTags.IFD.Exif).get(_TAGS["DateTimeOriginal"]) or exif.get(_TAGS["DateTime"])
    if raw:
        try:
            taken = datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S").timestamp()
        except ValueError:
            taken = None
    gps = None
    g = exif.get_ifd(ExifTags.IFD.GPSInfo)
    try:
        if g and 2 in g and 4 in g:
            lat, lon = _to_deg(g[2]), _to_deg(g[4])
            if g.get(1) == "S":
                lat = -lat
            if g.get(3) == "W":
                lon = -lon
            gps = (round(lat, 6), round(lon, 6))
    except Exception:
        gps = None
    return taken, gps


def raw_exif_bytes(path: str | Path) -> bytes | None:
    """보정본에 복사할 EXIF (회전 태그는 이미 반영했으므로 1로 초기화)."""
    try:
        exif = Image.open(path).getexif()
        exif[_TAGS["Orientation"]] = 1
        return exif.tobytes()
    except Exception:
        return None


# ---------- 업로드 ----------
def _safe_name(name: str) -> str:
    stem = re.sub(r"[^\w\-. 가-힣]", "_", Path(name).stem).strip() or "photo"
    return stem[:80]


def ingest_bytes(name: str, data: bytes, settings: Settings) -> PhotoItem:
    """업로드 바이트를 data/uploads 에 저장하고 PhotoItem 을 만든다. 형식이 틀리면 ValueError."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"지원하지 않는 형식: {name}")
    pid = hashlib.sha1(data).hexdigest()[:16]
    dest = settings.uploads_dir / f"{pid}_{_safe_name(name)}{ext}"
    if not dest.exists():
        dest.write_bytes(data)
    try:
        img = open_pil(dest)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise ValueError(f"이미지를 열 수 없음: {name}") from e
    taken, gps = read_exif(dest)
    return PhotoItem(id=pid, path=str(dest), name=name, width=img.width, height=img.height,
                     taken_at=taken, gps=gps)


def ingest_path(path: str | Path, settings: Settings) -> PhotoItem:
    path = Path(path)
    return ingest_bytes(path.name, path.read_bytes(), settings)
