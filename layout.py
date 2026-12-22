"""FGO 界面坐标：照搬 Fate-Grand-Automata (FGA) 的坐标体系。

FGA 把游戏画面换算成高 1440 的「脚本空间」：
- 不宽于 18:9 的屏幕：游戏区是居中的 16:9（2560×1440），两侧/上下是边框；
- 宽于 18:9（iPhone 刘海屏都是）：游戏铺满全屏，脚本空间宽 = 1440 × 宽高比，
  界面元素分别贴左边 / 中线 / 右边排布；
- 宽于 21:9：两侧出现蓝边，游戏区宽 3360。

坐标写成 (锚点, x, y)：
  L  = 从左边算      C = 从中线算      R = 从右边算
  RB = 从右边和底边算（y 为负数）
来源：FGA scripts/locations/*.kt
"""
from __future__ import annotations

from dataclasses import dataclass

SCRIPT_H = 1440
CARD_CENTERS = (-1024, -508, 5, 516, 1035)  # 5 张指令卡中心（相对中线），实测
NP_CENTERS = (-454, 7, 466)                 # 3 张宝具卡中心，实测（FGA 是 -470/0/474）


@dataclass
class Layout:
    # 游戏区在窗口中的位置（窗口比例 0~1）
    x0: float
    y0: float
    x1: float
    y1: float
    window_aspect: float  # 窗口截图的 宽/高

    def __post_init__(self) -> None:
        # 用「窗口宽 = 1」的单位计算，窗口高 = 1 / window_aspect
        wh = 1.0 / self.window_aspect
        sx, sy = self.x0, self.y0 * wh
        sw, sh = (self.x1 - self.x0), (self.y1 - self.y0) * wh
        self.screen_aspect = sw / sh
        if self.screen_aspect > 21 / 9:  # 超宽：两侧蓝边，游戏区 3360×1440
            scale = sh / SCRIPT_H
            gw = 3360 * scale
            gx, gy, gh = sx + (sw - gw) / 2, sy, sh
        elif self.screen_aspect > 18 / 9:  # 宽屏：铺满
            scale = sh / SCRIPT_H
            gx, gy, gw, gh = sx, sy, sw, sh
        else:  # 16:9 左右：居中 2560×1440
            scale = min(sw / 2560, sh / SCRIPT_H)
            gw, gh = 2560 * scale, SCRIPT_H * scale
            gx, gy = sx + (sw - gw) / 2, sy + (sh - gh) / 2
        self.wide = self.screen_aspect > 18 / 9
        self.scale = scale
        self.gx, self.gy = gx, gy
        self.script_w = gw / scale
        self._wh = wh

    def to_frac(self, anchor: str, x: float, y: float) -> tuple[float, float]:
        """脚本坐标 → 窗口比例坐标。"""
        if anchor == "L":
            px = x
        elif anchor == "C":
            px = self.script_w / 2 + x
        elif anchor in ("R", "RB"):
            px = self.script_w + x
        else:
            raise ValueError(anchor)
        py = SCRIPT_H + y if anchor == "RB" else y
        wx = self.gx + px * self.scale
        wy = self.gy + py * self.scale
        return wx, wy / self._wh

    def to_frac_rect(self, anchor: str, x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
        """脚本坐标的矩形 → 窗口比例 (x0, y0, x1, y1)。"""
        x0, y0 = self.to_frac(anchor, x, y)
        x1, y1 = self.to_frac(anchor, x + w, y + h)
        return x0, y0, x1, y1

    def card_dy(self, server: str = "cn") -> int:
        # FGA：国服宽屏的指令卡 / 宝具卡整体上移 42
        return -42 if server == "cn" and self.wide else 0

    def regions(self, server: str = "cn") -> dict[str, list]:
        """识别用的区域（窗口比例矩形）。来源：FGA AttackScreenLocations / MasterLocations。"""
        dy = self.card_dy(server)
        # 指令卡位置是在 iPhone（国服、宽屏）的真实选卡画面上量出来的；其他情况按 FGA 的 42 偏移平移
        sy = dy + 42
        cx = CARD_CENTERS
        r: dict[str, list] = {
            # 整张卡面：判断卡色（卡面背景红 / 蓝 / 绿）
            "card_type": [self.to_frac_rect("C", x - 150, 778 + sy, 300, 416) for x in cx],
            # 卡面上方的 克制 / 被克 标记（FGA affinityRegion）
            "card_affinity": [self.to_frac_rect("C", x, 590 + dy, 250, 260) for x in (-985, -470, 41, 554, 1068)],
            # 立绘脸部（模板）和允许错位的搜索范围：判断哪几张卡属于同一从者
            "card_art": [self.to_frac_rect("C", x - 93, 802 + sy, 186, 212) for x in cx],
            "card_art_search": [self.to_frac_rect("C", x - 146, 770 + sy, 292, 278) for x in cx],
            # 宝具卡：卡框（判断有没有出现）和卡名后面的颜色特效（判断红蓝绿），实测
            "np_card": [self.to_frac_rect("C", x - 150, 180 + sy, 300, 380) for x in NP_CENTERS],
            "np_splash": [self.to_frac_rect("C", x - 119, 519 + sy, 238, 106) for x in NP_CENTERS],
            # 指令卡右上角的「+助战」标签：区分助战和自己的同名从者
            "support_tag": [self.to_frac_rect("C", x, 744 + sy, 360, 111) for x in CARD_CENTERS],
        }
        # 指令阶段（实测）：技能冷却「剩余 N」、宝具槽、从者立绘上的「+助战」标签
        wx = 108 if self.wide else 0
        r["skill_cd"] = {}
        for i, x in enumerate([148, 324, 500, 784, 960, 1136, 1418, 1594, 1770]):
            cx, cy = x + wx, 1117 if self.wide else 1158
            r["skill_cd"][f"{i // 3 + 1}{i % 3 + 1}"] = self.to_frac_rect("L", cx - 85, cy + 13, 138, 72)
        r["np_bar"] = [self.to_frac_rect("L", 413 - 108 + wx + 635 * i, 1315, 275, 14) for i in range(3)]
        r["portrait_tag"] = [self.to_frac_rect("L", 212 - 108 + wx + 635 * i, 664, 635, 185) for i in range(3)]
        # 右上角当前波次数字（FGA stageCountRegion，master offset 默认右边 -298）
        r["stage"] = [self.to_frac_rect("R", -298 + (-571 if self.wide else -638), 23, 33, 53)]
        return r

    def to_script(self, fx: float, fy: float) -> tuple[float, float]:
        """窗口比例坐标 → 以中线为原点的脚本坐标（用于 where 显示）。"""
        px = (fx - self.gx) / self.scale - self.script_w / 2
        py = (fy * self._wh - self.gy) / self.scale
        return px, py

    # ---------------- 各个点 ----------------
    def points(self, server: str = "cn") -> dict[str, tuple[float, float]]:
        w = self.wide
        dy = self.card_dy(server)
        p: dict[str, tuple[str, float, float]] = {}

        # 战斗：从者技能（BattleScreenLocations.locate(Skill.Servant)）
        sx = [148, 324, 500, 784, 960, 1136, 1418, 1594, 1770]
        for i, x in enumerate(sx):
            p[f"skill{i // 3 + 1}{i % 3 + 1}"] = ("L", x + (108 if w else 0), 1117 if w else 1158)
        # 技能目标从者
        for i, x in enumerate([-580, 0, 660]):
            p[f"target{i + 1}"] = ("C", x, 880)
        # 敌人
        for i, x in enumerate([90, 570, 1050]):
            p[f"enemy{i + 1}"] = ("L", x + (183 if w else 0), 80)
        # Attack
        # 国服宽屏：点「攻击」按钮的左下部分。FGA 的点 (-460,-230) 紧贴第 5 张指令卡下沿，
        # 选卡界面弹出得快时，松手会落到第 5 张卡上把它选中
        if w and server == "cn":
            p["attack"] = ("RB", -540, -180)
        else:
            p["attack"] = ("RB", -460, -230) if w else ("RB", -260, -240)
        # 御主技能（默认 master offset = 右边 -298）
        p["master"] = ("R", -298, 640)
        for i, x in enumerate([-740, -560, -400]):
            p[f"master{i + 1}"] = ("R", -298 + x + 178, 620)
        # 指令卡 / 宝具卡（AttackScreenLocations）
        for i, x in enumerate(CARD_CENTERS):
            p[f"card{i + 1}"] = ("C", x, 1000 + dy + 42)
        # 宝具卡中心（实测）。FGA 的宝具1点击点 (-280,220) 偏到了宝具2那边
        for i, x in enumerate(NP_CENTERS):
            p[f"np{i + 1}"] = ("C", x, 357 + dy + 42)
        # 技能二选一 / 换人（BattleScreenLocations）
        p["option1"] = ("C", 0, 880)
        p["option2"] = ("C", 470, 880)
        for i, x in enumerate([-1000, -600, -200]):
            p[f"order_front{i + 1}"] = ("C", x, 700)
        for i, x in enumerate([200, 600, 1000]):
            p[f"order_back{i + 1}"] = ("C", x, 700)
        p["order_ok"] = ("C", 0, 1260)
        p["skill_ok"] = ("C", 400, 850)

        # 助战 / 结算 / 体力（Locations, SupportScreenLocations）
        p["support_first"] = ("C", 0, 500)
        p["result_click"] = ("C", 320, 1350)
        # 卡住时「点空白处」用：战场正中偏上，指令阶段 / 选卡阶段都没有按钮，结算画面点哪都能跳过。
        # （FGA 的 result_click 在战斗界面正好落在从者头像上，会打开从者详情窗口）
        # 不能点画面中间：战败时那里是「令咒 / 圣晶石续关」选项，行动力回复界面那里是黄金果实。
        # 用 FGO-py 跳动画的点（顶部信息栏，没有按钮）
        p["safe_tap"] = ("C", 472, 92)
        p["skill_cancel"] = ("C", -432, 850)  # 「技能使用」框的「取消」
        # 跳过剧情的确认框「是」（FGA menuStorySkipYesClick，实测落在「是」按钮上）
        p["story_skip_yes"] = ("C", 320, 1100)
        p["friend_reject"] = ("C", -680, 1200)
        p["stamina_ok"] = ("C", 370, 1120)
        p["stamina_close"] = ("C", 0, 1240)

        return {k: self.to_frac(*v) for k, v in p.items()}


def detect_game_rect(img, threshold: int = 12) -> tuple[float, float, float, float] | None:
    """在窗口截图里找游戏画面区域（去掉标题条、黑边、圆角外框）。

    用「超过一半像素不是黑色」的行/列来定边界，所以请在画面明亮的界面上做。
    返回窗口比例 (x0, y0, x1, y1)。
    """
    import numpy as np

    mask = img.max(axis=2) > threshold
    rows = np.where(mask.mean(axis=1) > 0.5)[0]
    cols = np.where(mask.mean(axis=0) > 0.5)[0]
    if len(rows) < 10 or len(cols) < 10:
        return None
    h, w = mask.shape
    return cols[0] / w, rows[0] / h, (cols[-1] + 1) / w, (rows[-1] + 1) / h
