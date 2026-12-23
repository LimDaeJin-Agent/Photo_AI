"""하이라이트 보호 곡선, 피부 보호, 아기 피부 보정 테스트."""
from __future__ import annotations

import cv2
import numpy as np

from photo_agent.enhance import auto_exposure, tone_curve, transfer_tone
from photo_agent.faces import Face
from photo_agent.skin import skin_mask, smooth_skin


def test_tone_curve_protects_highlights_and_is_monotonic():
    x = np.linspace(0, 1, 256)
    for k in (0.5, 1.5, 2.5, -1.0, -2.5):
        y = tone_curve(x, k)
        assert np.all(np.diff(y) >= -1e-9)                      # 순서 뒤집힘 없음
    up = tone_curve(x, 1.5)
    assert up[64] - x[64] > 0.15                                # 어두운·중간 톤은 크게 올라가고
    assert up[245] - x[245] < 0.01                              # 밝은 부분은 거의 그대로


def test_brightening_keeps_highlights_and_color():
    img = np.full((200, 200, 3), (60, 80, 120), np.uint8)       # 어두운 피부색 계열
    img[80:120, 80:120] = (235, 240, 248)                       # 빛 반사(하이라이트)
    out, k = auto_exposure(img, target=0.55)
    assert k > 0
    assert out[100, 100].max() < 252                            # 하이라이트가 하얗게 날아가지 않음
    hsv0 = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[10, 10, 1]
    hsv1 = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[10, 10, 1]
    assert hsv1 > hsv0 * 0.75                                   # 밝게 해도 창백해지지 않음


def _face_photo():
    rng = np.random.default_rng(0)
    img = np.zeros((300, 300, 3), np.uint8)
    img[:] = (40, 140, 60)                                      # 초록 배경
    img[200:, :] = (60, 150, 215)                               # 나무 바닥 (주황·진한색)
    cv2.circle(img, (150, 110), 60, (140, 165, 215), -1)        # 얼굴 피부색
    noise = rng.normal(0, 9, img.shape)                         # 잡티·얼룩
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def test_skin_mask_follows_face_color_not_floor():
    img = _face_photo()
    m = skin_mask(img, faces=[Face(box=(95, 55, 110, 110), eyes_open=None)])
    assert m[110, 150] > 0.6                                    # 얼굴
    assert m[260, 150] < 0.3                                    # 나무 바닥은 피부 아님
    assert m[20, 20] < 0.1                                      # 배경


def test_smooth_skin_reduces_blotches_only_on_skin():
    img = _face_photo()
    m = skin_mask(img, faces=[Face(box=(95, 55, 110, 110), eyes_open=None)])
    out = smooth_skin(img, m, 1.0)
    blotch = lambda x: float(np.mean([x[90:130, 130:170, c].astype(float).std() for c in range(3)]))
    face0, face1 = blotch(img), blotch(out)
    assert face1 < face0 * 0.75                                 # 얼굴 얼룩 감소
    bg_diff = np.abs(out[10:50, 10:50].astype(int) - img[10:50, 10:50].astype(int)).mean()
    assert bg_diff < 1.0                                        # 배경은 그대로
    assert out[90:130, 130:170].mean() > img[90:130, 130:170].mean()   # 살짝 뽀얗게


def test_transfer_tone_limits_ai_color_shift():
    base = np.full((120, 160, 3), (120, 140, 180), np.uint8)
    ai = base.copy().astype(np.int16)
    ai[:, :, 2] += 60                                           # AI 가 붉게(주황) 과하게 바꿈
    ai[:, :, 0] -= 40
    ai = np.clip(ai, 0, 255).astype(np.uint8)
    out = transfer_tone(base, ai)
    lab = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2LAB).astype(float)
    shift = np.abs(lab(out)[:, :, 1:] - lab(base)[:, :, 1:]).max()
    full = np.abs(lab(ai)[:, :, 1:] - lab(base)[:, :, 1:]).max()
    assert shift <= 8.5 < full                                 # 색 변화는 최대 ±8 로 제한
