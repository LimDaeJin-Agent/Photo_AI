"""얼굴 검출·눈 검출·얼굴 특징(임베딩). 품질 점수, 이질감 검사, 인물 검색이 함께 쓴다.

- 기본: OpenCV 내장 Haar 검출기 (추가 다운로드 불필요)
- 선택: models/ 폴더에 아래 파일이 있으면 더 정확한 모델 사용
    face_detection_yunet_2023mar.onnx   (얼굴 검출)
    face_recognition_sface_2021dec.onnx (얼굴 특징 → 인물 매칭)
  두 파일은 github.com/opencv/opencv_zoo 의 models/ 에서 받을 수 있다.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"


@dataclass
class Face:
    box: tuple[int, int, int, int]   # x, y, w, h
    eyes_open: bool | None           # None = 판단 불가
    raw: np.ndarray | None = None    # YuNet 결과 행 (SFace 정렬용)


@lru_cache(maxsize=1)
def _haar():
    base = Path(cv2.data.haarcascades)
    face = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
    eye = cv2.CascadeClassifier(str(base / "haarcascade_eye_tree_eyeglasses.xml"))
    return face, eye


@lru_cache(maxsize=4)
def _yunet(models_dir: str):
    p = Path(models_dir) / YUNET_FILE
    if not p.exists():
        return None
    return cv2.FaceDetectorYN.create(str(p), "", (320, 320), 0.8, 0.3, 50)


@lru_cache(maxsize=4)
def _sface(models_dir: str):
    p = Path(models_dir) / SFACE_FILE
    if not p.exists():
        return None
    return cv2.FaceRecognizerSF.create(str(p), "")


def has_identity_model(models_dir: str | Path) -> bool:
    return (Path(models_dir) / YUNET_FILE).exists() and (Path(models_dir) / SFACE_FILE).exists()


def _eyes_open(gray: np.ndarray, box) -> bool | None:
    x, y, w, h = box
    if w < 60:
        return None  # 너무 작으면 판단하지 않음
    upper = gray[y: y + int(h * 0.55), x: x + w]
    _, eye = _haar()
    eyes = eye.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=6, minSize=(max(8, w // 10),) * 2)
    return len(eyes) >= 2


def detect_faces(bgr: np.ndarray, models_dir: str | Path | None = None) -> list[Face]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    det = _yunet(str(models_dir)) if models_dir else None
    faces: list[Face] = []
    if det is not None:
        h, w = bgr.shape[:2]
        det.setInputSize((w, h))
        _, rows = det.detect(bgr)
        for r in rows if rows is not None else []:
            box = tuple(int(max(0, v)) for v in r[:4])
            faces.append(Face(box=box, eyes_open=_eyes_open(gray, box), raw=r))
        return faces
    face_c, _ = _haar()
    min_side = max(24, min(gray.shape[:2]) // 20)
    for box in face_c.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side)):
        box = tuple(int(v) for v in box)
        faces.append(Face(box=box, eyes_open=_eyes_open(gray, box)))
    return faces


def face_embeddings(bgr: np.ndarray, models_dir: str | Path) -> list[np.ndarray]:
    """얼굴마다 정규화된 특징 벡터. 모델이 없으면 빈 리스트."""
    rec = _sface(str(models_dir))
    if rec is None or _yunet(str(models_dir)) is None:
        return []
    out = []
    for f in detect_faces(bgr, models_dir):
        aligned = rec.alignCrop(bgr, f.raw)
        v = rec.feature(aligned).flatten().astype(np.float32)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))
