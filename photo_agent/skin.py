"""피부 영역 찾기와 '아기 피부' 보정.

skin_mask: 얼굴(검출되면)에서 피부색을 배워 같은 색 영역(얼굴·목·팔)을 0~1 부드러운 마스크로 돌려준다.
           얼굴이 없으면 일반 피부색 범위(YCrCb)만 약하게 쓴다. 나무 바닥처럼 피부와 비슷한 색이
           섞이지 않도록 얼굴 피부색과의 거리(마할라노비스)로 거른다.
smooth_skin: 피부 영역만 결을 남기고 잡티·얼룩을 매끈하게 + 살짝 뽀얗게 (주파수 분리 방식).
"""
from __future__ import annotations

import cv2
import numpy as np

from .faces import detect_faces


def _generic_rule(ycrcb: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    v = hsv[:, :, 2]
    return ((cr >= 135) & (cr <= 180) & (cb >= 85) & (cb <= 135) & (v >= 50)).astype(np.float32)


def skin_mask(bgr: np.ndarray, models_dir=None, faces=None) -> np.ndarray:
    """피부일 가능성 0~1 (float32, 같은 크기)."""
    h, w = bgr.shape[:2]
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    rule = _generic_rule(ycrcb, hsv)
    faces = detect_faces(bgr, models_dir) if faces is None else faces

    if faces:
        # 얼굴 가운데(눈·입 피함)에서 피부색 분포를 배운다. 특징 = (Cr, Cb, 채도S)
        # 채도를 넣는 이유: 나무 바닥·벽처럼 색상(Cr, Cb)은 피부와 비슷해도 더 진한 색을 걸러내기 위해.
        feat = np.dstack([ycrcb[:, :, 1], ycrcb[:, :, 2], hsv[:, :, 1]]).astype(np.float32)
        samples = []
        for f in faces:
            x, y, fw, fh = f.box
            sl = (slice(y + int(fh * 0.45), y + int(fh * 0.75)), slice(x + int(fw * 0.2), x + int(fw * 0.8)))
            pts = feat[sl].reshape(-1, 3)[rule[sl].reshape(-1) > 0]
            if len(pts) > 30:
                samples.append(pts)
        if samples:
            pts = np.concatenate(samples)
            mean = pts.mean(axis=0)
            cov = np.cov(pts.T) + np.diag([2.0, 2.0, 20.0])
            inv = np.linalg.inv(cov)
            d = feat.reshape(-1, 3) - mean
            m2 = np.einsum("ij,jk,ik->i", d, inv, d).reshape(h, w)
            mask = np.exp(-m2 / (2 * 2.0 ** 2)) * rule        # 얼굴 피부색에 가까울수록 1
            # 얼굴 안쪽이 1 에 가깝도록 정규화 (보호·보정이 얼굴에 확실히 걸리게)
            ref = [mask[y + fh // 3: y + fh * 3 // 4, x + fw // 4: x + fw * 3 // 4] for (x, y, fw, fh) in
                   (f.box for f in faces)]
            top = float(np.percentile(np.concatenate([r.reshape(-1) for r in ref]), 75)) if ref else 1.0
            mask = np.clip(mask / max(top, 0.2), 0, 1)
        else:
            mask = rule * 0.5
    else:
        mask = rule * 0.5                                        # 얼굴이 없으면 약하게만 보호

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sigma = max(1.5, min(h, w) / 250)
    return np.clip(cv2.GaussianBlur(mask, (0, 0), sigma), 0, 1).astype(np.float32)


def smooth_skin(bgr: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    """amount 0~1.5: 피부만 매끈하고 뽀얗게. 고운 결(모공 수준)은 일부 남겨 '플라스틱 피부'를 막는다."""
    if amount <= 0.01 or mask.max() < 0.05:
        return bgr
    a = float(np.clip(amount, 0, 1.5))
    h, w = bgr.shape[:2]
    img = bgr.astype(np.float32)
    # 1) 얼룩·잡티(중간 크기)는 가장자리를 지키는 필터로 매끈하게
    space = max(3.0, min(h, w) / 90)
    smooth = cv2.bilateralFilter(bgr, d=0, sigmaColor=22 + 14 * a, sigmaSpace=space)
    smooth = cv2.bilateralFilter(smooth, d=0, sigmaColor=14 + 8 * a, sigmaSpace=space / 2).astype(np.float32)
    # 2) 아주 고운 결(1px 수준)은 다시 조금 더해 자연스럽게 (플라스틱 피부 방지)
    fine = img - cv2.GaussianBlur(img, (0, 0), 0.8)
    m = (mask * min(1.0, 0.6 + 0.35 * a))[:, :, None]
    out = img + m * (smooth - img) + m * 0.25 * fine
    # 3) 아기 피부 톤: 살짝 밝고, 붉은기·채도는 조금 낮게
    lab = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    mm = mask * a
    lab[:, :, 0] += 5.0 * mm
    lab[:, :, 1] = 128 + (lab[:, :, 1] - 128) * (1 - 0.12 * mm)
    lab[:, :, 2] = 128 + (lab[:, :, 2] - 128) * (1 - 0.15 * mm)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
