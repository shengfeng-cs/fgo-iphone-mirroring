"""剧情里的选项，和主线的强制编队。都在国服 iPhone 画面上实测过边框颜色 / 按钮位置。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DIR = Path(__file__).resolve().parent / "templates" / "story"


def find_choices(img: np.ndarray) -> list[tuple[float, float]]:
    """剧情选项的中心点（从上到下）。每个选项是一条横框：上边一条浅青线，下边一条蓝线，中间压暗。"""
    hsv = cv2.cvtColor(img[60:440, 262:938], cv2.COLOR_BGR2HSV).astype(np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    top = ((h >= 84) & (h <= 106) & (s >= 35) & (s <= 115) & (v >= 200)).mean(axis=1) >= 0.85
    bottom = ((h >= 105) & (h <= 116) & (s >= 115) & (s <= 185) & (v >= 145) & (v <= 205)).mean(axis=1) >= 0.85
    out, y = [], 0
    while y < len(top):
        if top[y]:
            ends = [k for k in range(y + 40, min(y + 130, len(top))) if bottom[k]]
            if ends:
                out.append(((262 + 938) / 2, 60 + (y + ends[0]) / 2))
                y = ends[0]
        y += 1
    return out


# ---------------- 模板 ----------------
_tpl: dict[str, np.ndarray | None] = {}
SCALES = (0.94, 0.97, 1.0, 1.03, 1.06)


def _score(img: np.ndarray, name: str, box: tuple[int, int, int, int], scales=(1.0,)) -> tuple[float, tuple[float, float]]:
    """在 box=(x0,y0,x1,y1) 里找模板，返回 (分数, 中心点)。"""
    if name not in _tpl:
        _tpl[name] = cv2.imread(str(DIR / f"{name}.png"), cv2.IMREAD_COLOR)
    t, best = _tpl[name], (0.0, (0.0, 0.0))
    if t is None:
        return best
    x0, y0, x1, y1 = box
    roi = img[y0:y1, x0:x1]
    for f in scales:
        q = t if f == 1.0 else cv2.resize(t, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        if roi.shape[0] < q.shape[0] or roi.shape[1] < q.shape[1]:
            continue
        _, s, _, (x, y) = cv2.minMaxLoc(np.nan_to_num(cv2.matchTemplate(roi, q, cv2.TM_CCOEFF_NORMED)))
        if s > best[0]:
            best = (float(s), (x0 + x + q.shape[1] / 2, y0 + y + q.shape[0] / 2))
    return best


def is_talking(img: np.ndarray) -> bool:
    """剧情对话框（右下角的「记录」按钮）。"""
    return _score(img, "talk", (1005, 440, 1080, 505))[0] >= 0.8


def has_guest(img: np.ndarray) -> bool:
    """助战列表里有剧情指定的「客将从者」。"""
    return _score(img, "guest", (140, 170, 520, 585), SCALES)[0] >= 0.85


def start_button(img: np.ndarray) -> tuple[float, float] | None:
    """特殊关卡确认框的「开始」/「任务开始」。"""
    s, pt = max(_score(img, n, (580, 400, 920, 545), SCALES) for n in ("start_simple", "start_no_battle"))
    return pt if s >= 0.88 else None


# ---------------- 强制编队 ----------------
SLOTS = (218, 369, 520, 682, 833, 984)  # 六个位置的中心 x
AUTO_BTN, AUTO_YES, AUTO_NO = (325, 538), (817, 472), (382, 472)


def _yellow(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (((hsv[..., 0] >= 18) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 180) & (hsv[..., 2] >= 110)) * 255).astype(np.float32)


def restricted_empty(img: np.ndarray) -> list[int]:
    """带黄字「编队限制」、而且还空着的位置（1~6）。空位的底是纯灰色，放了从者就有颜色。"""
    if "restricted" not in _tpl:
        _tpl["restricted"] = cv2.imread(str(DIR / "restricted.png"), cv2.IMREAD_COLOR)
    if _tpl["restricted"] is None:
        return []
    t, out = _yellow(_tpl["restricted"]), []
    for i, x in enumerate(SLOTS):
        slot = img[135:490, x - 72:x + 72]
        if cv2.cvtColor(slot[60:110, 20:124], cv2.COLOR_BGR2HSV)[..., 1].mean() > 25:
            continue
        Y, best = _yellow(slot), 0.0
        if (Y > 0).sum() < 60:
            continue
        for f in SCALES:
            q = cv2.resize(t, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            best = max(best, float(np.nan_to_num(cv2.matchTemplate(Y, q, cv2.TM_CCOEFF_NORMED)).max()))
        if best >= 0.6:
            out.append(i + 1)
    return out


def auto_dialog(img: np.ndarray) -> bool:
    return _score(img, "auto_dialog", (480, 115, 720, 190))[0] >= 0.85


def decide_button(img: np.ndarray) -> tuple[float, float] | None:
    s, pt = _score(img, "party_decide", (900, 440, 1180, 590), SCALES)
    return pt if s >= 0.85 else None
