"""从主界面自动进入刷本关卡：迦勒底之门 → 每日任务 → 指定关卡（或「上次执行」的关卡）。

模板在 templates/quest/ 下，都是在国服 iPhone 画面上实测截的：
- nav_chaldea_gate / nav_daily：主界面的「迦勒底之门」、门里的「每日任务」入口
- kind_*：关卡名里的固定文字（搜集种火 / 修炼场 …）
- lv_1~lv_5：难度的第一个字（初 / 中 / 上 / 超 / 极）
- last_run：「上次执行」标签
关卡名是白字、底色随职阶变（红 / 绿 / 蓝…），所以关卡文字只比白色像素。
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

QUEST_DIR = Path(__file__).resolve().parent / "templates" / "quest"
LEVELS = {0: "最低难度", 1: "初级", 2: "中级", 3: "上级", 4: "超级", 5: "极级"}
KINDS_FILE = QUEST_DIR / "kinds.json"


def load_kinds() -> dict[str, str]:
    """关卡种类：templates/quest/kind_<id>.png + kinds.json 里的名字。网页「模板」页可以截新的种类。"""
    import json
    labels = json.loads(KINDS_FILE.read_text(encoding="utf-8")) if KINDS_FILE.exists() else {}
    return {p.stem[5:]: labels.get(p.stem[5:], p.stem[5:]) for p in sorted(QUEST_DIR.glob("kind_*.png"))}


def save_kind(kind_id: str, label: str, img: np.ndarray) -> None:
    import json
    QUEST_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(QUEST_DIR / f"kind_{kind_id}.png"), img)
    labels = json.loads(KINDS_FILE.read_text(encoding="utf-8")) if KINDS_FILE.exists() else {}
    labels[kind_id] = label
    KINDS_FILE.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")


def delete_kind(kind_id: str) -> None:
    import json
    (QUEST_DIR / f"kind_{kind_id}.png").unlink(missing_ok=True)
    if KINDS_FILE.exists():
        labels = json.loads(KINDS_FILE.read_text(encoding="utf-8"))
        labels.pop(kind_id, None)
        KINDS_FILE.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
VISIBLE_Y = (110, 520)  # 归一化图（宽 1200）里，关卡行标题完整可见的范围


def gold(img: np.ndarray) -> np.ndarray:
    """「下一个」标记的金黄色字。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (((hsv[..., 0] >= 15) & (hsv[..., 0] <= 32) & (hsv[..., 1] >= 150) & (hsv[..., 2] >= 110)) * 255).astype(np.float32)


STORY_DIR = QUEST_DIR.parent / "story"


def white(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (((hsv[..., 1] < 70) & (hsv[..., 2] > 190)) * 255).astype(np.float32)


def _best(res: np.ndarray) -> tuple[float, tuple[int, int]]:
    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
    _, s, _, loc = cv2.minMaxLoc(res)
    return float(s), loc


class QuestNavigator:
    def __init__(self, bot) -> None:
        self.bot = bot
        self.tpl: dict[str, np.ndarray] = {}
        for p in QUEST_DIR.glob("*.png"):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                self.tpl[p.stem] = img
        self.white = {k: white(v) for k, v in self.tpl.items() if k.startswith(("kind_", "lv_"))}

        nxt = cv2.imread(str(STORY_DIR / "next.png"), cv2.IMREAD_COLOR)
        self.next_marker = gold(nxt) if nxt is not None else None

    @property
    def cfg(self) -> dict:
        return self.bot.cfg.get("quest", {})

    def describe(self) -> str:
        c = self.cfg
        if c.get("mode", "daily") == "last":
            return "「上次执行」的关卡"
        if c.get("mode") == "story":
            return "主线（跟着「下一个」推进）"
        kinds = load_kinds()
        return f"每日任务 · {kinds.get(c.get('kind', 'ember'), c.get('kind'))} · {LEVELS.get(int(c.get('level', 3)), '?')}"

    # ---------- 识别 ----------
    def find(self, img: np.ndarray, name: str, threshold: float = 0.85):
        """普通（彩色）模板匹配，返回匹配框的像素坐标或 None。"""
        t = self.tpl.get(name)
        if t is None:
            return None
        s, (x, y) = _best(cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED))
        return (x, y, x + t.shape[1], y + t.shape[0]) if s >= threshold else None

    def find_target(self, img: np.ndarray):
        """在当前画面里找目标关卡，返回要点击的像素坐标或 None。"""
        if self.cfg.get("mode", "daily") == "last":
            box = self.find(img, "last_run", 0.8)
            if box and VISIBLE_Y[0] - 40 <= box[1] <= VISIBLE_Y[1]:
                return box[0] + 200, box[1] + 45
            return None
        kind = self.white.get(f"kind_{self.cfg.get('kind', 'ember')}")
        if kind is None:
            return None
        level = int(self.cfg.get("level", 3))
        want = f"lv_{level}"
        W = white(img)
        res = np.nan_to_num(cv2.matchTemplate(W, kind, cv2.TM_CCOEFF_NORMED))
        rows = []
        while True:
            s, (x, y) = _best(res)
            if s < 0.68:  # 实测：真的这种关卡 ≥0.75，别的行 ≤0.60
                break
            res[max(0, y - 20):y + 20, :] = 0  # 同一行只取一次
            if VISIBLE_Y[0] <= y <= VISIBLE_Y[1]:
                rows.append((y, x))
        for y, x in sorted(rows):  # 从上往下
            if level == 0:  # 任意难度：最上面那一个
                return x + 40, y + 40
            band = W[max(0, y - 6):y + 24, x + 20:x + 320]  # 同一行、关卡名后面的难度字
            scores = {k: _best(cv2.matchTemplate(band, self.white[k], cv2.TM_CCOEFF_NORMED))[0]
                      for k in self.white if k.startswith("lv_") and band.shape[0] >= self.white[k].shape[0]
                      and band.shape[1] >= self.white[k].shape[1]}
            if not scores:
                continue
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            best, second = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
            if best[0] == want and best[1] >= 0.7 and best[1] - second >= 0.08:
                return x + 40, y + 40
        return None

    # ---------- 操作 ----------
    def _tap_px(self, x: float, y: float, img: np.ndarray, label: str) -> None:
        h, w = img.shape[:2]
        self.bot.tap((x / w, y / h), label)

    def _swipe(self, down: bool) -> None:
        from mirror import drag
        y0, y1 = (470 / 603, 230 / 603) if down else (230 / 603, 470 / 603)
        if not self.bot.dry:
            drag(self.bot.mirror, 860 / 1200, y0, 860 / 1200, y1, duration=0.45)
        self.bot.sleep(1.0)

    def _moved(self, a: np.ndarray, b: np.ndarray) -> bool:
        return float(cv2.absdiff(a, b)[110:520, 630:1090].mean()) >= 3

    def navigate(self) -> bool:
        """在主界面 / 关卡列表上，一路点到目标关卡。成功点到关卡返回 True。
        列表里找不到时：先滑到顶，再一页页往下找，滑到底还没有就算失败。"""
        from fgo import log
        log(f"自动选关：{self.describe()}")
        phase, swipes, backs, in_daily = "top", 0, 0, False
        # 任意难度：先滑到顶再往下找，选到的就是最低难度（列表从低到高排），不受当前滚动位置影响
        need_top = self.cfg.get("mode", "daily") == "daily" and int(self.cfg.get("level", 3)) == 0
        img = self.bot.shot()
        for _ in range(60):
            home = self.find(img, "nav_home")
            if home:  # 在章节地图上（比如刚推完主线）：先回主界面
                self._tap_px((home[0] + home[2]) / 2, (home[1] + home[3]) / 2, img, "管理室（回主界面）")
                self.bot.sleep(3.0)
                img, phase, swipes = self.bot.shot(), "top", 0
                continue
            pt = None if (need_top and phase == "top") else self.find_target(img)
            if pt:
                self._tap_px(*pt, img, "目标关卡")
                self.bot.sleep(2.5)
                return True
            for name, label in (("nav_daily", "每日任务"), ("nav_chaldea_gate", "迦勒底之门")):
                box = self.find(img, name)
                if box:
                    self._tap_px((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, img, label)
                    self.bot.sleep(2.5)
                    phase, swipes, in_daily = "top", 0, name == "nav_daily"
                    break
            else:
                self._swipe(down=(phase == "scan"))
                swipes += 1
                cur = self.bot.shot()
                if not self._moved(img, cur) or swipes > 12:
                    if phase == "top":
                        phase, swipes = "scan", 0  # 到顶了，开始往下找
                    elif in_daily or backs >= 3:
                        break  # 每日任务翻到底了还没找到
                    else:  # 不知道在哪个列表里：退回上一层再找
                        backs += 1
                        self._tap_px(145, 82, cur, "返回上一层")
                        self.bot.sleep(2.5)
                        cur, phase, swipes = self.bot.shot(), "top", 0
                img = cur
                continue
            img = self.bot.shot()
        log(f"  ⚠️ 没找到 {self.describe()}")
        return False

    # ---------- 主线：跟着「下一个」标记走 ----------
    def find_story_next(self, img: np.ndarray):
        """找金色的「下一个」标记，返回要点的位置（标记正下方 85px：主界面是章节横幅、地图上是关卡点、列表里是关卡行）。
        实测：有标记 0.79~1.0，其他画面 ≤0.44。"""
        if self.next_marker is None:
            return None
        G = gold(img)
        best = (0.0, None)
        for f in np.arange(0.75, 1.3, 0.05):
            t = cv2.resize(self.next_marker, None, fx=f, fy=f)
            if t.shape[0] >= G.shape[0] or t.shape[1] >= G.shape[1]:
                continue
            s, (x, y) = _best(cv2.matchTemplate(G, t, cv2.TM_CCOEFF_NORMED))
            if s > best[0]:
                best = (s, (x + t.shape[1] / 2, y + t.shape[0] / 2))
        if best[0] < 0.65:
            return None
        x, y = best[1]
        return x, min(y + 85, img.shape[0] - 30)

    def navigate_story(self) -> bool:
        """主界面 → 下一个章节 → 地图上的「下一个」关卡点 → 关卡列表里的「下一个」关卡。进入关卡返回 True。"""
        from fgo import log
        log(f"自动选关：{self.describe()}")
        down, swipes, backs = True, 0, 0
        for _ in range(25):
            img = self.bot.shot()
            if self.bot.vision.find(img, "quest_start_confirm"):
                self.bot.tap_quest_start(img)  # 「是否开始关卡？」→ 开始
                return True
            if self.bot.vision.find(img, "ap_low"):
                return True  # 体力不够：交给主循环处理
            if not self.bot.vision.find(img, "menu"):
                return True  # 已经离开地图 / 列表（进了助战选择、剧情或者战斗）
            pt = self.find_story_next(img)
            if pt:
                self._tap_px(*pt, img, "下一个（主线）")
                self.bot.sleep(2.5)
                swipes = 0
                continue
            if self.find(img, "nav_chaldea_gate"):
                # 主界面：「下一个」章节可能在列表下面，滑一滑
                before = img
                self._swipe(down)
                swipes += 1
                if not self._moved(before, self.bot.shot()):
                    down = not down
                if swipes > 8:
                    break
                continue
            # 地图或关卡列表里没有「下一个」：退回上一层（左上角「关闭」/「管理室」）
            backs += 1
            if backs > 3:
                break
            self._tap_px(145, 82, img, "返回上一层")
            self.bot.sleep(2.5)
        log("  ⚠️ 没找到主线的「下一个」：可能主线已经推完，或者需要手动处理（剧情选项、特殊编队等）")
        return False
