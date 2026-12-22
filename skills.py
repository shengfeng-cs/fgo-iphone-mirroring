"""自动放技能用到的识别（都在国服 iPhone 的指令阶段画面上实测）：
- 冷却：技能图标下沿出现「剩余 N」白字（模板 skill_cd），灰度匹配：冷却中 0.73~1.0，可用 ≤0.47
- 空技能槽：点下去会打开从者详情窗口（不是技能），关掉并记住这个槽
- 宝具槽：从者下方的橙色进度条，亮的部分占比 ≈ NP%（100% 以上算 1.0）
- 助战：立绘右上角的「+助战」标签（模板 support_portrait，实测 0.87，其他 ≤0.46）
"""
from __future__ import annotations

import cv2
import numpy as np

from cards import _crop


def _white(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (((hsv[..., 1] < 70) & (hsv[..., 2] > 190)) * 255).astype(np.float32)


def on_cooldown(img: np.ndarray, regions: dict, key: str, vision) -> bool:
    """灰度模板匹配「剩余」：实测冷却中 0.73~1.0，可用 ≤0.47。"""
    if not vision.has("skill_cd"):
        return False
    roi = _crop(img, regions["skill_cd"][key])
    tpl = vision.tpls["skill_cd"]
    if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
        return False
    g = cv2.matchTemplate(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY), cv2.TM_CCOEFF_NORMED)
    return float(np.nan_to_num(g).max()) >= 0.6


def np_fill(img: np.ndarray, regions: dict) -> list[float]:
    out = []
    for r in regions["np_bar"]:
        band = cv2.cvtColor(_crop(img, r), cv2.COLOR_BGR2HSV)
        if band.size == 0:
            out.append(0.0)
            continue
        lit = ((band[..., 1] > 120) & (band[..., 2] > 120)).any(axis=0)
        out.append(float(lit.mean()))
    return out


def support_slot(img: np.ndarray, regions: dict, vision) -> int | None:
    if not vision.has("support_portrait"):
        return None
    best, slot = 0.0, None
    for i, r in enumerate(regions["portrait_tag"]):
        roi = _crop(img, r)
        tpl = vision.tpls["support_portrait"]
        if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
            continue
        s = float(cv2.minMaxLoc(cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED))[1])
        if s > best:
            best, slot = s, i + 1
    return slot if best >= 0.75 else None


def pick_target(img: np.ndarray, regions: dict, vision, policy) -> int:
    """技能要选目标时选谁：policy 为 1~3 就固定；"auto" = 除助战外宝具槽最高的从者。"""
    if str(policy) in ("1", "2", "3"):
        return int(policy)
    fills = np_fill(img, regions)
    sup = support_slot(img, regions, vision)
    candidates = [i for i in (1, 2, 3) if i != sup] or [1, 2, 3]
    return max(candidates, key=lambda i: (round(fills[i - 1], 2), -i))
