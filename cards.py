"""指令卡识别与智能选卡。

识别（区域来自 FGA，见 layout.regions）：
- 颜色：卡面下方标签区的饱和色占比（红 Buster / 蓝 Arts / 绿 Quick）
- 同一从者：卡面立绘两两做相关性比对，相似的归为一组（用于 Brave Chain）
- 克制 / 被克：可选模板 card_weak / card_resist，在卡面上方区域里找

选卡（参考 FGA 的卡牌优先级与连携处理，以及常见攻略）：
- 每张卡按优先级打分，默认 WB,WA,WQ,B,A,Q,RB,RA,RQ（W=克制，R=被克）
- 不放宝具、要选 3 张卡时，枚举所有组合，给连携加分：
  Mighty（红蓝绿各一）、Brave（同一从者 3 张，多一次 EX 攻击）、同色连携
- 首卡：可指定优先红 / 蓝 / 绿（首卡加成：红=伤害，蓝=NP，绿=暴击星）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, permutations
from pathlib import Path

import cv2
import numpy as np

COLOR_NAMES = {"B": "红", "A": "蓝", "Q": "绿", "?": "?", None: "?"}
CHAIN_NAMES = {"mighty": "Mighty 连携", "brave": "Brave Chain", "buster": "红连", "arts": "蓝连", "quick": "绿连"}
DEFAULT_PRIORITY = ["WB", "WA", "WQ", "B", "A", "Q", "RB", "RA", "RQ"]
DEFAULT_CHAINS = ["mighty", "brave", "buster", "arts"]
# 克制 / 被克标记会闪烁，实测有标记 0.62~1.0、没有标记 ≤0.46，取中间
AFFINITY_THRESHOLD = 0.55
# 暴击伤害翻倍，克制也是翻倍：100% 暴击加的分 = 默认优先级里「克制」和「普通」的差距（WB-B = WA-A = WQ-Q = 3）
CRIT_BONUS = 3.0
# FGO 伤害公式里的卡牌倍率：第 1 / 2 / 3 张
CARD_DAMAGE = {"B": (1.5, 1.8, 2.1), "A": (1.0, 1.2, 1.4), "Q": (0.8, 0.96, 1.12)}


@dataclass
class Card:
    index: int                      # 1~5
    color: str | None = None        # B / A / Q / None
    confidence: float = 0.0
    affinity: str = ""              # W / R / ""
    group: int = 0                  # 同组 = 同一从者
    support: bool = False           # 助战从者的卡（右上角「+助战」）
    stunned: bool = False           # 「无法行动」：选了也不会出手，还会打断连携
    crit: int = 0                   # 暴击率 0~100
    scores: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.affinity}{self.color}" if self.color else ""

    def label(self) -> str:
        aff = {"W": "克", "R": "被克"}.get(self.affinity, "")
        who = f"从者{chr(64 + self.group) if self.group else '?'}" + ("·助战" if self.support else "")
        return f"卡{self.index}({COLOR_NAMES[self.color]}{aff}·{who}{f'·暴{self.crit}%' if self.crit else ''}{'·无法行动' if self.stunned else ''})"


def _crop(img: np.ndarray, rect) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = rect
    x0, x1 = max(0, round(x0 * w)), min(w, round(x1 * w))
    y0, y1 = max(0, round(y0 * h)), min(h, round(y1 * h))
    return img[y0:y1, x0:x1]


def classify_color(roi: np.ndarray) -> tuple[str | None, float, dict]:
    if roi.size == 0:
        return None, 0.0, {}
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hch, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    vivid = (s >= 130) & (v > 70)
    total = hch.size
    counts = {
        "B": float(np.count_nonzero(vivid & ((hch <= 8) | (hch >= 175)))) / total,
        "Q": float(np.count_nonzero(vivid & (hch >= 40) & (hch <= 85))) / total,
        "A": float(np.count_nonzero(vivid & (hch >= 98) & (hch <= 125))) / total,
    }
    best = max(counts, key=counts.get)
    ranked = sorted(counts.values(), reverse=True)
    conf = ranked[0]
    # 实测 75 张卡：主色占比 ≥0.37，是第二名的 11 倍以上。红色只取正红：粉色头发（伊丽莎白）不能算红
    if conf < 0.2 or ranked[0] < ranked[1] * 3:
        return None, conf, counts
    return best, conf, counts


def group_by_servant(img: np.ndarray, regions: dict, threshold: float) -> tuple[list[int], np.ndarray]:
    """同一从者的指令卡立绘相同（只是卡色背景不同）。拿每张卡的脸部去别的卡的稍大范围里找，
    允许几像素错位；相似度取双向平均。顶部 30% 不比（会被增益图标挡住）。
    实测同一从者 ≥0.87，不同从者 ≤0.72。"""
    faces = []
    for r in regions["card_art"]:
        f = cv2.cvtColor(_crop(img, r), cv2.COLOR_BGR2GRAY).astype(np.float32)
        faces.append(f[round(f.shape[0] * 0.3):-4, 4:-4])
    areas = [cv2.cvtColor(_crop(img, r), cv2.COLOR_BGR2GRAY).astype(np.float32) for r in regions["card_art_search"]]
    n = len(faces)
    sim = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i == j or faces[i].size == 0 or areas[j].size == 0:
                continue
            if faces[i].shape[0] > areas[j].shape[0] or faces[i].shape[1] > areas[j].shape[1]:
                continue
            if faces[i].std() < 1 or areas[j].std() < 1:
                continue
            sim[i, j] = float(cv2.matchTemplate(areas[j], faces[i], cv2.TM_CCOEFF_NORMED).max())
    sim = (sim + sim.T) / 2
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                parent[find(i)] = find(j)
    roots: dict[int, int] = {}
    groups = []
    for i in range(n):
        groups.append(roots.setdefault(find(i), len(roots) + 1))
    return groups, sim


def card_area(regions: dict):
    """所有指令卡（立绘 + 卡色标签）合起来的区域。"""
    rs = regions["card_art"] + regions["card_type"]
    return min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)


def still_selecting(card_img: np.ndarray, now: np.ndarray, regions: dict, threshold: float = 0.6) -> bool:
    """和刚点 Attack 后的选卡画面比：指令卡区域基本没变 → 还在选卡；变化很大 → 已经出手。"""
    rect = card_area(regions)

    def sig(img):
        g = cv2.cvtColor(_crop(img, rect), cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (96, 40), interpolation=cv2.INTER_AREA).astype(np.float32)

    a, b = sig(card_img), sig(now)
    if a.std() < 1 or b.std() < 1:
        return False
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]) >= threshold


_CRIT_TPL: dict[int, np.ndarray] = {}


def read_crit(img: np.ndarray, rect) -> int:
    """卡面上方的暴击率（10%~100%），没有显示返回 0。只认首位数字的位置，100% 看更左边有没有「1」。
    实测 62 张：10~90 留一法全对（得分 ≥0.75，没数字的 ≤0.43）；100% 左侧「1」≥0.66，其他 ≤0.30。"""
    if not _CRIT_TPL:
        for p in (Path(__file__).resolve().parent / "templates" / "crit").glob("*.png"):
            _CRIT_TPL[int(p.stem)] = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    k = img.shape[1] / 1200
    cx, top = round((rect[0] + rect[2]) / 2 * img.shape[1]), round(rect[1] * img.shape[0] - 44 * k)
    if not _CRIT_TPL or top < 0 or cx < 60:
        return 0
    hsv = cv2.cvtColor(img[top:top + 28, cx - 58:cx - 7], cv2.COLOR_BGR2HSV).astype(np.float32)
    white = (np.clip((hsv[..., 2] - 90) / 110, 0, 1) * (hsv[..., 1] < 80) * 255).astype(np.float32)

    def best(roi, t) -> float:
        return float(np.nan_to_num(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)).max())

    if best(white[:, :32], _CRIT_TPL[10]) >= 0.5:
        return 100
    score, value = max((best(white[:, 19:], t), v) for v, t in _CRIT_TPL.items())
    return value if score >= 0.6 else 0


def np_owner(img: np.ndarray, regions: dict, cards: list[Card], slot: int, vision=None) -> int:
    """第 slot 张宝具卡（1~3）属于哪个从者，返回指令卡的分组号，手牌里没有这个从者就返回 0。
    比对脸部，并要求「+助战」标签一致。实测同一从者 ≥0.63，不同从者 ≤0.49。"""
    h, w = img.shape[:2]
    x0, y0, x1, _ = regions["np_card"][slot - 1]
    cx, top = round((x0 + x1) / 2 * w), round(y0 * h)
    area = cv2.cvtColor(img[max(0, top - 13):top + 83, max(0, cx - 62):cx + 64], cv2.COLOR_BGR2GRAY)
    support = None
    if vision is not None and vision.has("support_tag"):
        support = vision.score(img[max(0, top - 12):top + 28, cx - 10:cx + 90], "support_tag")[0] >= 0.6
    best = (0.0, 0)
    for c in cards:
        if support is not None and c.support != support:
            continue
        face = cv2.cvtColor(_crop(img, regions["card_art"][c.index - 1]), cv2.COLOR_BGR2GRAY)[4:-24, 6:-5]
        for k in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15):
            t = cv2.resize(face, None, fx=k, fy=k)
            if t.shape[0] <= area.shape[0] and t.shape[1] <= area.shape[1]:
                best = max(best, (float(cv2.matchTemplate(area, t, cv2.TM_CCOEFF_NORMED).max()), c.group))
    return best[1] if best[0] >= 0.57 else 0


def frame_pixels(img: np.ndarray, rect) -> np.ndarray:
    """只取卡面左右两侧的边框条（避开中间的从者立绘），实测主色占 76%~95%。
    立绘本身颜色很杂（比如希耶尔整张图偏蓝），用整张卡会把绿卡 / 红卡认错。"""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    yb = y0 + h * 0.62
    rois = [_crop(img, (x0 + w * 0.03, y0, x0 + w * 0.14, yb)), _crop(img, (x1 - w * 0.14, y0, x1 - w * 0.03, yb))]
    px = [r.reshape(-1, 3) for r in rois if r.size]
    return np.concatenate(px).reshape(-1, 1, 3) if px else np.zeros((0, 1, 3), np.uint8)


def parse_cards(img: np.ndarray, regions: dict, vision=None, group_threshold: float = 0.8) -> list[Card]:
    cards = []
    for i, rect in enumerate(regions["card_type"]):
        color, conf, counts = classify_color(frame_pixels(img, rect))
        c = Card(crit=read_crit(img, rect), index=i + 1, color=color, confidence=round(conf, 3), scores={k: round(v, 3) for k, v in counts.items()})
        if vision is not None:
            aff = _crop(img, regions["card_affinity"][i])
            for name, mark in (("card_weak", "W"), ("card_resist", "R")):
                if vision.has(name) and aff.size:
                    s, _ = vision.score(aff, name)
                    if s >= AFFINITY_THRESHOLD:
                        c.affinity = mark
                        break
            if vision.has("card_stun"):  # 卡面中部的「无法行动」：实测 ≥0.85，别的画面 ≤0.45
                x0, y0, x1, y1 = rect
                w, h = x1 - x0, y1 - y0
                roi = _crop(img, (x0 - w * 0.22, y0 + h * 0.2, x1 + w * 0.26, y0 + h * 0.6))
                c.stunned = roi.size > 0 and vision.score(roi, "card_stun")[0] >= 0.6
        cards.append(c)
    groups, _ = group_by_servant(img, regions, group_threshold)
    # 助战的卡右上角有「+助战」标签：和自己队里的同名从者（立绘一样）分开
    if vision is not None and vision.has("support_tag") and "support_tag" in regions:
        for c in cards:
            roi = _crop(img, regions["support_tag"][c.index - 1])
            if roi.size:
                c.support = vision.score(roi, "support_tag")[0] >= 0.5  # 实测有 ≥0.63，没有 ≤0.36
    keys: dict[tuple, int] = {}
    for c, g in zip(cards, groups):
        c.group = keys.setdefault((g, c.support), len(keys) + 1)
    return cards


def np_color(img: np.ndarray, splash) -> str:
    """宝具颜色：只看卡名下方正中的特效，避开从者立绘（希耶尔的蓝头发会把红宝具搅成认不出）。认不出返回 "?"。"""
    ranked = sorted(classify_color(_crop(img, splash))[2].items(), key=lambda kv: kv[1], reverse=True)
    return ranked[0][0] if ranked and ranked[0][1] >= 0.1 and ranked[0][1] >= ranked[1][1] * 3 else "?"


def np_ready(img: np.ndarray, regions: dict) -> list[str | None]:
    """宝具充满时，选卡界面上方会出现宝具卡（浅色卡框）。
    返回每个宝具的颜色 B/A/Q；出现了但看不出颜色返回 "?"；没出现返回 None。
    卡框会被增益图标、「+助战」标签、头发挡住一部分，所以看三条边的平均：
    实测出现时平均 ≥0.51（最低的一条 0.32），没出现时都是 0。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cream = ((hsv[..., 1] < 90) & (hsv[..., 2] > 170)).astype(np.float32)
    out: list[str | None] = []
    for rect, splash in zip(regions["np_card"], regions["np_splash"]):
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        strips = [
            (x0, y0 + h * 0.035, x0 + w * 0.053, y0 + h * 0.455),          # 左边框
            (x1 - w * 0.053, y0 + h * 0.035, x1, y0 + h * 0.455),          # 右边框
            (x0 + w * 0.06, y0, x1 - w * 0.06, y0 + h * 0.025),            # 上边框
        ]
        fracs = [float(_crop(cream, r).mean()) if _crop(cream, r).size else 0.0 for r in strips]
        if sum(fracs) / 3 < 0.35 or min(fracs) < 0.15:
            out.append(None)
            continue
        out.append(np_color(img, splash))
    return out


def is_card_screen(cards: list[Card]) -> bool:
    """5 张卡里至少 4 张认出了颜色，就当作在选卡界面。"""
    return sum(c.color is not None for c in cards) >= 4


@dataclass
class Pick:
    order: list[int]       # 按点击顺序的卡号（前 need 张是选中的，后面是备用）
    need: int
    chain: str = ""
    brave: bool = False
    reason: str = ""


def damage_order(combo, np_colors: list, chain: str) -> list[Card]:
    """选好的卡怎么排伤害最高：越靠后倍率越大，首卡是红卡（或 Mighty 连携）全员 +0.5。宝具占前面的位置。"""
    n = len(np_colors)

    def damage(order) -> float:
        lead = np_colors[0] if n else (order[0].color if order else None)
        first = 0.5 if lead == "B" or chain == "mighty" else 0.0
        total = 0.0
        for i, c in enumerate(order):
            if not c.color:
                continue
            aff = {"W": 2.0, "R": 0.5}.get(c.affinity, 1.0)
            total += (CARD_DAMAGE[c.color][min(2, n + i)] + first) * aff * (1 + c.crit / 100)
        return total

    able = [c for c in combo if not c.stunned]  # 动不了的卡放最后，不占首卡
    return (list(max(permutations(able), key=damage)) if able else []) + [c for c in combo if c.stunned]


def pick_cards(cards: list[Card], n_np: int, strategy: dict, np_colors: list[str | None] | None = None,
               np_groups: list[int] | None = None) -> Pick:
    """选卡。np_colors / np_groups：要放的宝具的颜色和所属从者（分组号，0 = 不知道）。"""
    priority = [p.strip().upper() for p in strategy.get("priority", DEFAULT_PRIORITY) if p.strip()]
    chains = strategy.get("chains", DEFAULT_CHAINS)
    first = strategy.get("first_card", "auto")
    need = max(0, 3 - n_np)

    use_crit = strategy.get("use_crit", True)

    def value(c: Card) -> float:
        return base(c) + (CRIT_BONUS * c.crit / 100 if use_crit and not c.stunned else 0.0)

    def base(c: Card) -> float:
        if c.stunned:
            return -20.0  # 动不了的从者：除非没别的卡，否则不选
        if not c.color:
            return 0.0
        k = c.key
        if k in priority:
            return float(len(priority) - priority.index(k))
        if c.color in priority:
            return float(len(priority) - priority.index(c.color))
        return 0.5

    # 连携权重：列表越靠前越重要（10, 8, 6, ...）
    weight = {name: 10.0 - 2 * i for i, name in enumerate(chains)}
    best = None
    for combo in combinations(cards, need) if need else [()]:
        score = sum(value(c) for c in combo)
        chain, brave = "", False
        colors = list(np_colors or [None] * n_np) + [c.color for c in combo]
        able = not any(c.stunned for c in combo)  # 有动不了的卡，连携不成立
        if len(colors) == 3 and able:
            if None not in colors:
                if len(set(colors)) == 1:
                    chain = {"B": "buster", "A": "arts", "Q": "quick"}[colors[0]]
                elif set(colors) == {"B", "A", "Q"}:
                    chain = "mighty"
        if need and able:  # 宝具 + 同一从者的卡，凑满 3 张也是 Brave Chain
            owners = list(np_groups or [0] * n_np) + [c.group for c in combo]
            brave = len(owners) == 3 and len(set(owners)) == 1 and owners[0] != 0
        bonus = weight.get(chain, 0.0) if chain else 0.0
        if brave:
            bonus += weight.get("brave", 0.0)
        total = score + bonus
        if best is None or total > best[0]:
            best = (total, combo, chain if chain in weight else "", brave and "brave" in weight)
    _, combo, chain, brave = best
    chosen = sorted(combo, key=value, reverse=True)
    if first == "auto" and priority and priority[0].endswith("B"):  # 伤害优先：按伤害公式排顺序
        chosen = damage_order(chosen, list(np_colors or [None] * n_np), chain)
    if first in ("B", "A", "Q") and n_np == 0:
        lead = [c for c in chosen if c.color == first]
        if lead:
            chosen.remove(lead[0])
            chosen.insert(0, lead[0])
    rest = sorted((c for c in cards if c not in chosen), key=value, reverse=True)
    parts = [CHAIN_NAMES[chain]] if chain else []
    if brave:
        parts.append(CHAIN_NAMES["brave"])
    reason = " + ".join(parts) or "按优先级"
    return Pick(order=[c.index for c in chosen + rest], need=need, chain=chain, brave=brave, reason=reason)


def draw_cards(img: np.ndarray, regions: dict, cards: list[Card], pick: Pick | None = None) -> np.ndarray:
    """调试图：标出颜色、分组、点击顺序。"""
    out = img.copy()
    h, w = out.shape[:2]
    bgr = {"B": (60, 60, 230), "A": (230, 120, 40), "Q": (60, 190, 60), None: (160, 160, 160)}
    for c in cards:
        for key, color in (("card_type", bgr[c.color]), ("card_art", (255, 255, 255))):
            x0, y0, x1, y1 = regions[key][c.index - 1]
            cv2.rectangle(out, (round(x0 * w), round(y0 * h)), (round(x1 * w), round(y1 * h)), color, 2)
        x0, y0, _, _ = regions["card_art"][c.index - 1]
        tag = f"{c.color or '?'}{c.affinity} G{c.group}" + (f" {c.crit}%" if c.crit else "")
        if pick and c.index in pick.order[:pick.need]:
            tag = f"#{pick.order.index(c.index) + 1} " + tag
        org = (round(x0 * w) + 4, round(y0 * h) + 18)
        cv2.putText(out, tag, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, tag, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for rect in regions.get("np_card", []) + regions.get("stage", []):
        x0, y0, x1, y1 = rect
        cv2.rectangle(out, (round(x0 * w), round(y0 * h)), (round(x1 * w), round(y1 * h)), (0, 215, 255), 1)
    return out


def overlap(a: np.ndarray, b: np.ndarray, r: int = 2) -> float:
    """两张二值图白色部分的重合度（IoU），在 ±r 像素内平移取最大值，容忍轻微偏移。
    同一个数字 ≈ 1.0，不同数字一般 < 0.7。"""
    A = a > 0
    best = 0.0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            B = np.roll(np.roll(b > 0, dy, 0), dx, 1)
            union = np.count_nonzero(A | B)
            best = max(best, 1.0 if union == 0 else np.count_nonzero(A & B) / union)
    return best


class StageTracker:
    """右上角「战斗场次 n/m」。先直接读数字 n（模板 templates/stage/1~3，指令阶段和压暗的选卡界面都认得）；
    读不出来（4 波以上）再用 FGA 的办法：和上一回合的截图比，变了就是进入了下一波。"""

    def __init__(self, rect) -> None:
        self.rect = rect
        self.digits = {}
        for p in (Path(__file__).resolve().parent / "templates" / "stage").glob("*.png"):
            t = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if t is not None and p.stem.isdigit():
                self.digits[int(p.stem)] = t
        self.snap: np.ndarray | None = None
        self.wave = 0
        self.total = 0  # 一共几波，0 = 没读出来
        self.resync = False

    def reset(self) -> None:
        self.snap, self.wave, self.total, self.resync = None, 0, 0, False

    @property
    def last(self) -> bool | None:
        """是不是最后一波；读不出来返回 None。"""
        return self.wave >= self.total if self.wave and self.total else None

    def skip(self) -> None:
        """选卡界面顶部被压暗，数字看不清：不比较，下次在指令阶段重新拍快照（不算换波）。"""
        self.wave = max(self.wave, 1)
        self.resync = True

    def read(self, img: np.ndarray) -> int | None:
        """直接读当前波次。实测正确的 0.92~1.0，第二名 ≤0.70。"""
        return self._read(img, -0.45, 1.6)

    def read_total(self, img: np.ndarray) -> int | None:
        """「n/m」里的 m。实测正确的 0.87~0.98，第二名 ≤0.73。"""
        return self._read(img, 1.3, 3.4)

    def _read(self, img: np.ndarray, left: float, right: float) -> int | None:
        x0, y0, x1, y1 = self.rect
        w, h = x1 - x0, y1 - y0
        roi = cv2.cvtColor(_crop(img, (x0 + w * left, y0 - h * 0.25, x0 + w * right, y1 + h * 0.3)), cv2.COLOR_BGR2GRAY)
        s = []
        for n, t in self.digits.items():
            if roi.shape[0] >= t.shape[0] and roi.shape[1] >= t.shape[1] and roi.std() > 1:
                s.append((float(np.nan_to_num(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED)).max()), n))
        s.sort(reverse=True)
        if len(s) > 1 and s[0][0] >= 0.85 and s[0][0] - s[1][0] >= 0.12:
            return s[0][1]
        return None

    def _digits(self, img: np.ndarray) -> np.ndarray:
        roi = _crop(img, self.rect)
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(g, 170, 255, cv2.THRESH_BINARY)  # 只留白色数字
        return th

    def update(self, img: np.ndarray) -> bool:
        """返回 True 表示进入了新的一波（包括第一波）。"""
        cur = self._digits(img)
        n = self.read(img)
        self.total = self.read_total(img) or self.total
        if n is not None:
            self.snap, self.resync = cur, False
            changed, self.wave = n != self.wave, n
            return changed
        if cur.size == 0:
            return False
        if self.resync:
            self.snap, self.resync = cur, False
            return False
        if self.snap is None or self.snap.shape != cur.shape:
            self.snap = cur
            self.wave += 1
            return True
        if cur.std() < 1 and self.snap.std() < 1:  # 都是空白，判断不了
            return False
        if overlap(cur, self.snap) < 0.8:
            self.snap = cur
            self.wave += 1
            return True
        return False
