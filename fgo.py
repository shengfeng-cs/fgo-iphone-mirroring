#!/usr/bin/env python3
"""通过 macOS「iPhone 镜像」自动刷 FGO 关卡。

用法见 README.md，或 `./fgo -h`。
紧急停止：Ctrl+C，或把鼠标甩到屏幕左上角。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import cards as cards_mod
from layout import Layout, detect_game_rect
from mirror import NORM_W, Aborted, Mirror, MirrorNotFound, check_abort, mouse_pos

ROOT = Path(__file__).resolve().parent
TPL_DIR = ROOT / "templates"
SHOT_DIR = ROOT / "shots"
CALIB = ROOT / "calibration.json"

# 模板名 → 说明。run 时按 SCREEN_ORDER 的顺序判断当前界面（越靠前优先级越高）。
TEMPLATES = {
    "mirror_resume": "[建议] iPhone 镜像「连接暂停」时的「继续」按钮（手机被动过后镜像会暂停）",
    "retry": "[可选] 网络错误弹窗的「重试」按钮",
    "detail_close": "[已附带] 从者详情窗口右上角的 ×（误触打开时自动关掉）",
    "story_skip": "[已附带] 剧情右上角的「跳过」按钮",
    "friend_request": "[已附带] 结算后「是否向提供支援的玩家发送好友申请？」：点左边的「结束」",
    "quest_start_confirm": "[已附带] 主线关卡的「是否开始关卡？」确认框：点「开始」",
    "popup_close": "[已附带] 新功能说明等弹窗右上角的圆形 ×（主线里第一次遇到新系统时会弹）",
    "story_skip_confirm": "[已附带] 「是否跳过该段剧情？」确认框（点「是」）",
    "menu": "[已附带] 主界面 / 关卡列表右下角的「菜单」按钮：看到它说明已经退出战斗，脚本会停止",
    "card_back": "[已附带] 选卡界面右下角的「返回」按钮，用来确认真的在选卡界面（攻击动画满屏同色时不会误判）",
    "defeat": "[已附带] 战败的「续关」画面：马上停止，绝不点续关（会消耗令咒 / 圣晶石）",
    "result_tap": "[已附带] 结算画面的「请点击游戏界面」",
    "card_stun": "[已附带] 指令卡上的「无法行动」，智能选卡会避开",
    "attack": "战斗中右下角的「攻击」两个字",
    "start_quest": "编队界面右下角「开始任务」按钮",
    "support": "助战选择界面的标志（比如顶部的「选择助战」标题）",
    "next": "结算界面「下一步」按钮",
    "repeat": "结算后「连续出击」按钮",
    "ap_low": "[已附带] AP 不足时弹出的「行动力回复」界面",
    "friend_no": "[可选] 结算后申请好友界面的「不申请」按钮",
    "skill_confirm": "[可选] 技能使用确认框的「决定」按钮（游戏设置里关掉确认就不需要）",
    "card_weak": "[可选] 指令卡上方的「克制」标记（截一个就行），智能选卡会优先克制卡",
    "card_resist": "[可选] 指令卡上方的「被克」标记，智能选卡会尽量不出",
    "support_pick": "[可选] 想选的助战（从者头像 / 礼装），找不到就选第一个",
}
REQUIRED = ["attack", "start_quest", "support", "next", "repeat"]
SCREEN_ORDER = ["mirror_resume", "defeat", "retry", "detail_close", "popup_close", "quest_start_confirm", "story_skip_confirm", "story_skip", "ap_low", "skill_confirm", "friend_request", "friend_no",
                "repeat", "next", "result_tap", "support", "start_quest", "attack", "menu"]
APPLES = {"gold": "黄金果实", "silver": "白银果实", "bronze": "青铜果实", "copper": "赤铜果实"}
MAX_SAME = 8  # 同一个画面连续处理这么多次还没变化，就当作卡住


LOG_HOOKS: list = []  # 网页控制台在这里挂钩子接收日志


def log(msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    for hook in LOG_HOOKS:
        try:
            hook(line)
        except Exception:
            pass


def notify(msg: str) -> None:
    msg = msg.replace('"', "'")
    subprocess.run(
        ["osascript", "-e", f'display notification "{msg}" with title "FGO 脚本" sound name "Glass"'],
        capture_output=True,
    )


def load_config() -> dict:
    if not (ROOT / "config.json").exists():  # 第一次用：从示例复制一份，之后的修改只存在自己的 config.json 里
        (ROOT / "config.json").write_bytes((ROOT / "config.example.json").read_bytes())
    with open(ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


def normalize(img: np.ndarray) -> np.ndarray:
    if img.shape[1] == NORM_W:
        return img
    return cv2.resize(img, (NORM_W, round(img.shape[0] * NORM_W / img.shape[1])), interpolation=cv2.INTER_AREA)


# ---------------- 坐标 ----------------
def save_calibration(rect, window_aspect: float) -> None:
    CALIB.write_text(json.dumps({"rect": [round(v, 5) for v in rect], "window_aspect": round(window_aspect, 5)}, indent=2))


def load_layout(mirror: Mirror | None = None) -> Layout:
    """读取 calibration.json；窗口比例变了（比如手机转了方向）就报错要求重新校准。"""
    if not CALIB.exists():
        raise RuntimeError("还没校准：在 FGO 横屏、画面明亮的界面上运行 `./fgo calibrate`")
    c = json.loads(CALIB.read_text())
    if mirror is not None:
        if not mirror.landscape:
            raise RuntimeError("手机画面是竖屏：请先在手机上打开 FGO（如果显示「连接暂停」，点一下「继续」）")
        cur = mirror.canon_aspect()
        if abs(cur - c["window_aspect"]) / c["window_aspect"] > 0.03:
            raise RuntimeError(
                f"手机屏幕比例变了（校准时 {c['window_aspect']:.3f}，现在 {cur:.3f}），"
                "可能换了手机：在 FGO 里重新运行 `./fgo calibrate`"
            )
    return Layout(*c["rect"], c["window_aspect"])


def all_points(layout: Layout, cfg: dict) -> dict[str, tuple[float, float]]:
    pts = layout.points(cfg.get("server", "cn"))
    for k, v in cfg.get("positions_override", {}).items():
        if not k.startswith("_"):
            pts[k] = (float(v[0]), float(v[1]))
    return pts


def draw_points(img: np.ndarray, pts: dict, layout: Layout) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (round(layout.x0 * w), round(layout.y0 * h)),
                  (round(layout.x1 * w) - 1, round(layout.y1 * h) - 1), (0, 255, 255), 2)
    groups = [("skill", (0, 200, 255)), ("card", (255, 120, 0)), ("np", (255, 0, 255)),
              ("target", (0, 255, 0)), ("enemy", (0, 0, 255)), ("master", (255, 255, 0)),
              ("apple", (0, 160, 0)), ("", (255, 255, 255))]
    for name, (fx, fy) in pts.items():
        color = next(c for g, c in groups if name.startswith(g))
        x, y = round(fx * w), round(fy * h)
        cv2.circle(out, (x, y), 7, (0, 0, 0), -1)
        cv2.circle(out, (x, y), 5, color, -1)
        cv2.putText(out, name, (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, name, (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return out


# ---------------- 识图 ----------------
# 带透明通道的模板用掩码匹配，阈值单独设置（menu 实测：是 ≥0.99，不是 ≤0.63）
# 注意：button_* 两个按钮模板挖掉了文字，只剩通用按钮形状，全屏搜会匹配任何对话框，只能限定区域使用（button_generic）
TEMPLATE_THRESHOLDS = {"menu": 0.8, "attack": 0.92, "card_weak": 0.55, "card_resist": 0.55}


class Vision:
    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.tpls: dict[str, np.ndarray] = {}
        self.masks: dict[str, np.ndarray] = {}
        for p in sorted(TPL_DIR.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 4:
                m = (img[..., 3] > 128).astype(np.uint8) * 255
                self.masks[p.stem] = cv2.merge([m, m, m])
                img = img[..., :3]
            elif img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            self.tpls[p.stem] = img

    def has(self, name: str) -> bool:
        return name in self.tpls

    def threshold_of(self, name: str) -> float:
        return TEMPLATE_THRESHOLDS.get(name, self.threshold)

    def box(self, img: np.ndarray, name: str) -> tuple[float, tuple[float, float, float, float]]:
        """返回 (相似度, 匹配框的比例坐标 x0,y0,x1,y1)。"""
        tpl = self.tpls[name]
        th, tw = tpl.shape[:2]
        if th > img.shape[0] or tw > img.shape[1]:
            return 0.0, (0.0, 0.0, 0.0, 0.0)
        res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED, mask=self.masks.get(name))
        if name in self.masks:
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
        _, best, _, loc = cv2.minMaxLoc(res)
        h, w = img.shape[:2]
        return float(best), (loc[0] / w, loc[1] / h, (loc[0] + tw) / w, (loc[1] + th) / h)

    def score(self, img: np.ndarray, name: str) -> tuple[float, tuple[float, float]]:
        """返回 (相似度, 中心点比例坐标)。"""
        s, (x0, y0, x1, y1) = self.box(img, name)
        return s, ((x0 + x1) / 2, (y0 + y1) / 2)

    def find(self, img: np.ndarray, name: str) -> tuple[float, float] | None:
        if name not in self.tpls:
            return None
        s, pt = self.score(img, name)
        return pt if s >= self.threshold_of(name) else None


def screen_changed(a: np.ndarray, b: np.ndarray, threshold: float = 6.0) -> bool:
    if a.shape != b.shape:
        return True
    return float(cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)).mean()) > threshold


# ---------------- 刷本主逻辑 ----------------
class Stop(Exception):
    """正常结束：局数到了 / AP 用完 / 手动停止 / 卡住。"""


class Bot:
    def __init__(self, runs: int = 0, apples: int = 0, dry_run: bool = False,
                 stop_event: threading.Event | None = None) -> None:
        self.cfg = load_config()
        self.battle = self.cfg["battle"]
        self.vision = Vision(self.cfg.get("match_threshold", 0.85))
        self.mirror = Mirror()
        self.layout = load_layout(self.mirror)
        self.pts = all_points(self.layout, self.cfg)
        self.regions = self.layout.regions(self.cfg.get("server", "cn"))
        self.stage = cards_mod.StageTracker(self.regions["stage"][0])
        self.wave_turn = 0
        self.dry = dry_run
        self.max_runs = runs
        self.max_apples = apples
        self.stop_event = stop_event or threading.Event()
        # 运行状态（网页控制台读取）
        self.status = "idle"          # idle / running / done / stopped / error
        self.result = ""
        self.runs = 0                 # 开始了几局
        self.completed = 0            # 打完了几局
        self.apples = 0
        self.turn = 0
        self.last_name = ""           # 同一画面重复次数（防止原地打转）
        self.same_count = 0
        self.portrait_since = 0.0
        self.last_story: np.ndarray | None = None
        self.screen = ""              # 当前认出的界面
        self.last_img: np.ndarray | None = None
        self.started_at = 0.0
        self.run_started = 0.0
        self.run_times: list[float] = []
        self.last_known = time.time()  # 用于“点空白处跳过”
        self.last_seen = time.time()   # 用于卡死检测
        self.blind_taps = 0
        self.battle_over = False       # 点过结算「下一步」之后才会处理申请好友
        self.nav_fail = 0
        self.quest_counted = False     # 当前这个关卡已经记过局数了
        self.dead_skills: set[str] = set()
        self.empty_slots: set[str] = set()  # 空技能槽（每局重新认：助战可能换人）
        from quest import QuestNavigator
        self.navigator = QuestNavigator(self)
        from support import SupportPicker
        self.supporter = SupportPicker(self)
        self.party_tried = False       # 这一关已经自动编过一次队
        self.loot_thread: threading.Thread | None = None

        missing = [n for n in REQUIRED if not self.vision.has(n)]
        if missing:
            log(f"⚠️ 缺少模板：{', '.join(missing)}（用 `./fgo crop 名字` 或网页控制台截取）。缺了的界面脚本认不出来")

    def stats(self) -> dict:
        now = time.time()
        return {
            "status": self.status, "result": self.result, "dry_run": self.dry,
            "runs": self.runs, "completed": self.completed, "max_runs": self.max_runs,
            "apples": self.apples, "max_apples": self.max_apples,
            "turn": self.turn, "screen": self.screen,
            "wave": self.stage.wave, "waves": self.stage.total, "wave_turn": self.wave_turn,
            "elapsed": now - self.started_at if self.started_at else 0,
            "run_times": [round(t, 1) for t in self.run_times[-50:]],
            "current_run": now - self.run_started if self.run_started and self.status == "running" else 0,
        }

    # -- 剧情 --
    @property
    def story_cfg(self) -> dict:
        return self.cfg.get("story", {})

    def tap_px(self, pt, label: str) -> None:
        """点画布（1200×603）上的像素坐标。"""
        self.tap((pt[0] / 1200, pt[1] / 603), label)

    def on_choice(self, choices: list) -> None:
        """剧情选项。"""
        how = self.story_cfg.get("choice", "first")
        if how == "stop":
            raise Stop("剧情出现选项，等你来选（设置里可以改成自动选）")
        k = len(choices) - 1 if how == "last" else 0
        self.tap_px(choices[k], f"剧情选项 {k + 1} / {len(choices)}")
        self.sleep(1.2)

    def on_story(self, img: np.ndarray, skip) -> None:
        """剧情画面：能跳过就跳过；没有「跳过」、点了没反应或设成不跳过时，选选项、点对话框往下看。"""
        import story
        choices = story.find_choices(img)
        if skip and self.story_cfg.get("skip", True) and self.same_count % 4 != 3:
            self.tap(skip, "跳过剧情")
            self.sleep(1.2)
        elif choices:
            self.on_choice(choices)
        else:
            self.tap_px((600, 500), "剧情对话")
            self.sleep(0.5)

    def on_party(self, img: np.ndarray, pt) -> None:
        """编队界面：有「编队限制」的空位就用游戏的「自动编队」补齐，再开始。"""
        import story
        if story.auto_dialog(img):  # 「自动编成」弹窗挡在前面（后面的「开始任务」点不到）
            self.tap_px(story.AUTO_NO, "关闭自动编成弹窗")
            self.sleep(1.2)
            return
        ok = story.decide_button(img)
        if ok:  # 编队画面右下角是「决定」而不是「开始任务」
            self.tap_px(ok, "决定（编队）")
            self.sleep(2.5)
            return
        empty = story.restricted_empty(img)
        if not empty:
            self.start_battle(pt, "开始任务")
            return
        self.save_unknown(img, "party")
        where = "、".join(map(str, empty))
        if self.story_cfg.get("forced_party", "auto") != "auto" or self.party_tried:
            raise Stop(f"这一关有编队限制，第 {where} 位要指定从者，请手动编队后再运行")
        self.party_tried = True
        log(f"  编队限制：第 {where} 位是空的，用游戏的「自动编队」补齐")
        self.tap_px(story.AUTO_BTN, "自动编队")
        self.sleep(1.8)
        img = self.shot()
        if not story.auto_dialog(img):
            self.save_unknown(img, "party")
            raise Stop("没认出「自动编成」弹窗，请手动编队")
        self.tap_px(story.AUTO_YES, "自动编成")
        self.sleep(2.5)
        ok = story.decide_button(self.shot())
        if ok:
            self.tap_px(ok, "决定（编队）")
            self.sleep(2.5)

    # -- 掉落 --
    def record_loot(self, img: np.ndarray) -> None:
        """识别放到后台线程：第一次加载文字识别要十几秒，不耽误点「下一步」。"""
        quest = self.navigator.describe() if self.cfg.get("quest", {}).get("auto") else "手动进的关卡"
        secs = time.time() - self.run_started if self.run_started else 0

        def work() -> None:
            try:
                import loot
                r = loot.record(img, quest, secs)
                log(f"  掉落：{r['text'] or '无'}，量子 +{r['qp']:,}")
            except Exception as e:
                log(f"  ⚠️ 掉落没记上：{e}")
        self.loot_thread = threading.Thread(target=work, name="loot")
        self.loot_thread.start()

    # -- 基础动作 --
    def shot(self) -> np.ndarray:
        """iPhone 镜像窗口暂时消失（手机被拿起来用、锁屏、断开）时等它回来，最多 2 分钟。"""
        deadline = None
        while True:
            try:
                img = self.mirror.screenshot()
                break
            except MirrorNotFound:
                if deadline is None:
                    deadline = time.time() + 120
                    log("⚠️ iPhone 镜像窗口不见了，等它恢复（最多 2 分钟）……")
                    notify("iPhone 镜像窗口不见了，脚本在等它恢复")
                elif time.time() > deadline:
                    raise
                self.sleep(3)
        if deadline is not None:
            log("iPhone 镜像窗口恢复了，继续")
            self.last_known = self.last_seen = time.time()
        self.last_img = img
        return img

    def tap(self, where, label: str = "") -> None:
        """where 可以是点名（如 'attack'）或比例坐标 (fx, fy)。"""
        if self.stop_event.is_set():
            raise Stop("手动停止")
        if isinstance(where, str):
            label = label or where
            where = self.pts[where]
        if label:
            log(f"  点击 {label}")
        try:
            self.mirror.tap(float(where[0]), float(where[1]), dry=self.dry)
        except MirrorNotFound:
            self.shot()  # 等窗口恢复；这一下不补点，下一轮重新看画面

    def sleep(self, sec: float) -> None:
        if self.stop_event.wait(sec):
            raise Stop("手动停止")

    # -- 战斗 --
    def use_skill(self, sk: list) -> None:
        """[从者, 技能] / [从者, 技能, 目标]；目标可以是 1~3、"o1"/"o2"（二选一）；
        御主换人：["M", 技能, "swap", 前排1~3, 后排1~3]。"""
        import skills as sk_mod
        if str(sk[0]).upper() != "M" and sk_mod.on_cooldown(self.shot(), self.regions, f"{sk[0]}{sk[1]}", self.vision):
            log(f"  作业里的 从者{sk[0]} 技能{sk[1]} 还在冷却，跳过")
            return
        if str(sk[0]).upper() == "M":
            self.tap("master", "御主技能栏")
            self.sleep(0.8)
            self.tap(f"master{int(sk[1])}", f"御主技能 {sk[1]}")
        else:
            s, k = int(sk[0]), int(sk[1])
            self.tap(f"skill{s}{k}", f"从者{s} 技能{k}")
        self.confirm_skill()
        target = sk[2] if len(sk) >= 3 else None
        if target == "swap" and len(sk) >= 5:
            self.sleep(1.0)
            self.tap(f"order_front{int(sk[3])}", f"换人：前排 {sk[3]}")
            self.sleep(0.5)
            self.tap(f"order_back{int(sk[4])}", f"换人：后排 {sk[4]}")
            self.sleep(0.5)
            self.tap("order_ok", "换人：确定")
            self.sleep(2.5)
            self.dead_skills.clear()
            self.empty_slots.clear()
        elif isinstance(target, str) and target.lower() in ("o1", "o2"):
            self.sleep(0.8)
            self.tap(f"option{target[1]}", f"选项 {target[1]}")
        elif target:
            self.sleep(0.8)
            self.tap(f"target{int(target)}", f"目标 从者{target}")
        self.sleep(0.8)
        if self.wait_idle(self.battle.get("skill_timeout", 12)) is None:
            log("  ⚠️ 放完技能没回到指令阶段，继续")

    def confirm_skill(self) -> np.ndarray:
        """游戏里开着「技能使用确认」时，点技能会先弹「技能使用」框：点「决定」。返回之后的画面。"""
        self.sleep(0.7)
        cur = self.shot()
        if self.vision.find(cur, "skill_confirm") or self.vision.find(cur, "skill_use_title"):
            self.tap("skill_ok", "决定")
            self.sleep(0.8)
            cur = self.shot()
        return cur

    def wait_idle(self, timeout: float = 12.0) -> np.ndarray | None:
        """等回到「干净」的指令阶段：Attack 在、技能框 / 选目标框都没了（选目标时 Attack 按钮还露在后面）。"""
        end = time.time() + timeout
        while time.time() < end:
            img = self.shot()
            pt = self.vision.find(img, "detail_close")
            if pt:
                self.tap(pt, "关闭从者详情窗口")
            elif self.vision.find(img, "attack") and not any(
                    self.vision.find(img, n) for n in ("skill_use_title", "skill_target_title", "skill_confirm")):
                return img
            self.sleep(0.5)
        if self.vision.find(self.shot(), "skill_use_title"):  # 技能用不了，框还开着
            self.tap("skill_cancel", "取消（技能用不了）")
            self.sleep(0.8)
        return None

    def auto_skills(self, plan: dict) -> None:
        """自动放技能：默认每一波第一回合，把没在冷却的技能都放掉（作业里写了的技能先放）。"""
        import skills as sk_mod
        cfg = self.battle.get("auto_skills", {})
        mode = cfg.get("mode", "wave_start")
        if mode == "off" or (mode == "wave_start" and self.wave_turn != 1):
            return
        exclude = {str(x) for x in cfg.get("exclude", [])}
        exclude |= {f"{k[0]}{k[1]}" for k in plan.get("skills", []) if str(k[0]).upper() != "M"}
        img = self.shot()
        for key in self.regions["skill_cd"]:
            if key in exclude or key in self.dead_skills or key in self.empty_slots:
                continue
            if sk_mod.on_cooldown(img, self.regions, key, self.vision):
                continue
            s, k = int(key[0]), int(key[1])
            self.tap(f"skill{s}{k}", f"自动技能：从者{s} 技能{k}")
            cur = self.confirm_skill()
            pt = self.vision.find(cur, "detail_close")
            if pt:  # 空技能槽：点到的是从者立绘
                self.tap(pt, "关闭从者详情（这里没有技能）")
                self.empty_slots.add(key)
                self.sleep(0.8)
                img = self.shot()
                continue
            if self.vision.find(cur, "skill_target_title"):
                t = sk_mod.pick_target(img, self.regions, self.vision, cfg.get("target", "auto"))
                self.tap(f"target{t}", f"目标 从者{t}")
            self.sleep(0.8)
            img = self.wait_idle(self.battle.get("skill_timeout", 12))
            if img is None:
                log("  ⚠️ 放完技能没等到 Attack 按钮，继续")
                img = self.shot()
            if not sk_mod.on_cooldown(img, self.regions, key, self.vision):
                self.sleep(1.2)  # 技能动画可能还没播完，再看一次
                img = self.shot()
            if not sk_mod.on_cooldown(img, self.regions, key, self.vision):
                self.dead_skills.add(key)  # 没进冷却：空技能槽 / 用不了，这一局不再点
                log(f"  （从者{s} 技能{k} 没有生效，这一局跳过它）")

    def current_plan(self, img: np.ndarray, command_phase: bool = True) -> tuple[dict, str]:
        """按波次（默认）或按回合取出这一回合的作业。只在指令阶段比较波次数字（选卡界面顶部被压暗）。"""
        if not command_phase:
            self.stage.skip()
        elif self.stage.update(img):
            self.wave_turn = 0
            log(f"进入第 {self.stage.wave} 波")
        self.wave_turn += 1
        turns = self.battle.get("turns", [])
        default = self.battle["default_turn"]
        if self.battle.get("plan_by", "wave") == "wave":
            w = self.stage.wave
            plan = turns[w - 1] if self.wave_turn == 1 and 1 <= w <= len(turns) else default
            return plan, f"第 {w} 波 · 回合 {self.wave_turn}"
        plan = turns[self.turn - 1] if self.turn <= len(turns) else default
        return plan, f"回合 {self.turn}"

    def on_card_screen(self, img: np.ndarray, parsed: list | None = None) -> bool:
        """选卡界面：右下角有「返回」按钮，且至少 4 张卡认出了颜色。"""
        if self.vision.has("card_back") and not self.vision.find(img, "card_back"):
            return False
        return cards_mod.is_card_screen(parsed if parsed is not None else self.parse(img))

    def parse(self, img: np.ndarray) -> list[cards_mod.Card]:
        strat = self.battle.get("card_strategy", {})
        return cards_mod.parse_cards(img, self.regions, self.vision, strat.get("group_threshold", 0.8))

    def save_card_debug(self, img, parsed, pick) -> None:
        if not self.battle.get("debug_cards", True):
            return
        d = SHOT_DIR / "cards"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{datetime.now():%m%d_%H%M%S}_r{self.runs}_w{self.stage.wave}_t{self.turn}.png"),
                    cards_mod.draw_cards(img, self.regions, parsed, pick))
        for old in sorted(d.glob("*.png"))[:-40]:  # 只留最近 40 张
            old.unlink(missing_ok=True)

    def do_turn(self, img: np.ndarray) -> None:
        self.turn += 1
        plan, label = self.current_plan(img)
        log(f"第 {self.runs} 局 · {label}")
        if plan.get("enemy"):
            self.tap(f"enemy{int(plan['enemy'])}", f"敌人 {plan['enemy']}")
            self.sleep(0.4)
        for sk in plan.get("skills", []):
            self.use_skill(sk)
        self.auto_skills(plan)
        if self.wait_idle(6) is None:
            log("  ⚠️ 没回到指令阶段，交给主循环处理")
            return
        for attempt in range(2):
            self.tap("attack", "Attack")
            self.sleep(self.battle.get("after_attack_delay", 1.8))
            card_img = self.shot()
            if not self.vision.has("card_back") or self.vision.find(card_img, "card_back"):
                self.select_cards(plan, card_img)
                return
            log("  ⚠️ 点了 Attack 还没进选卡界面" + ("，再点一次" if attempt == 0 else "，交给主循环处理"))

    def np_rule(self, slot: int) -> str:
        """宝具规则：always 充满就放 / last 留到最后一波 / never 不自动放。"""
        return str(self.battle.get("np_rules", {}).get(str(slot), "always"))

    def np_allowed(self, slot: int) -> bool:
        rule = self.np_rule(slot)
        if rule == "last":
            return self.stage.last is not False  # 读不出总波次就照常放，免得一直攒着
        return rule != "never"

    def select_cards(self, plan: dict, card_img: np.ndarray) -> None:
        parsed = self.parse(card_img)
        planned = [int(n) for n in plan.get("np", [])]
        ready = cards_mod.np_ready(card_img, self.regions)
        self.stage.total = self.stage.read_total(card_img) or self.stage.total
        nps, held = [], []
        for n in planned:
            if ready[n - 1]:
                (nps if self.np_allowed(n) else held).append(n)
        if held:
            log("  宝具 " + "、".join(f"{n}（{'留到最后一波' if self.np_rule(n) == 'last' else '设为不放'}）" for n in held) + " 已充满，先不放")
        skipped = [n for n in planned if not ready[n - 1]]
        if skipped:
            log(f"  宝具 {'、'.join(map(str, skipped))} 没充满，不放")
        d = self.battle.get("card_delay", 0.35)
        for n in nps:
            self.tap(f"np{n}", f"宝具 {n}（{cards_mod.COLOR_NAMES[ready[n - 1]]}）")
            self.sleep(d)

        fixed = plan.get("cards", "auto")
        pick = None
        if fixed == "auto" and self.on_card_screen(card_img, parsed):
            pick = cards_mod.pick_cards(parsed, len(nps), self.battle.get("card_strategy", {}),
                                        [ready[n - 1] if ready[n - 1] in ("B", "A", "Q") else None for n in nps],
                                        [cards_mod.np_owner(card_img, self.regions, parsed, n, self.vision) for n in nps])
            order, need = pick.order, pick.need
            chosen = [parsed[i - 1].label() for i in order[:need]]
            log(f"  选卡：{pick.reason} → {'、'.join(chosen) or '只放宝具'}")
        else:
            if fixed == "auto":
                log("  ⚠️ 没认出指令卡颜色，按 1→5 顺序出卡")
                fixed = [1, 2, 3, 4, 5]
            order = [int(c) for c in fixed] + [c for c in range(1, 6) if c not in fixed]
            need = max(0, min(len(fixed), 3 - len(nps)) if nps else min(len(fixed), 3))
        self.save_card_debug(card_img, parsed, pick)

        for c in order[:need]:
            self.tap(f"card{c}", f"指令卡 {c}")
            self.sleep(d)
        # 宝具没充满时点了不生效，选卡界面还在：继续按顺序补卡，直到出手
        for c in order[need:]:
            self.sleep(0.8)
            now = self.shot()
            if self.vision.has("card_back"):
                if not self.vision.find(now, "card_back"):
                    break
            elif not cards_mod.still_selecting(card_img, now, self.regions):
                break
            self.tap(f"card{c}", f"补卡 {c}")
        self.sleep(3.0)
        self.last_known = time.time()  # 出手后的攻击动画不算“卡住”，重新计时
        self.last_name = ""  # 出过手就不算原地打转

    def adopt_battle(self) -> None:
        """脚本启动时游戏已经在战斗中：把这一场算作一局，打完再按局数判断。"""
        if not self.quest_counted:
            log("接管进行中的战斗")
            self.count_quest()

    # -- 各界面处理 --
    def find_apple(self, img: np.ndarray, kind: str) -> tuple[tuple[float, float], bool] | None:
        """在「行动力回复」列表里按名字找苹果，返回 (要点的位置, 有没有库存)。库存为 0 的整行是暗的。"""
        tpl = cv2.imread(str(TPL_DIR / "apple" / f"{kind}.png"))
        if tpl is None:
            return None
        res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score < 0.8:
            return None
        h, w = img.shape[:2]
        row = img[y:y + 20, min(x + 100, w - 1):min(x + 240, w)]  # 名字右边的底色：有库存是浅色，没有是暗的
        return ((x + 200) / w, (y + 35) / h), bool(row.size and float(row.mean()) > 150)

    def on_ap_low(self) -> None:
        if self.apples >= self.max_apples:
            self.tap("stamina_close", "关闭行动力回复")
            raise Stop(f"AP 不足，已吃 {self.apples} 个苹果，达到上限")
        from mirror import drag
        for kind in self.cfg.get("apples", {}).get("order", ["gold", "silver", "bronze", "copper"]):
            name = APPLES.get(kind, kind)
            found = None
            for down in (None, True, False):  # 先看当前画面，再滑到底、滑到顶找
                if down is not None and not self.dry:
                    y0, y1 = (440 / 603, 190 / 603) if down else (190 / 603, 440 / 603)
                    drag(self.mirror, 660 / 1200, y0, 660 / 1200, y1, duration=0.5, hold=0.3)
                    self.sleep(1.0)
                found = self.find_apple(self.shot(), kind)
                if found:
                    break
            if not found or not found[1]:
                log(f"  {name}没有了，试下一种")
                continue
            self.tap(found[0], name)
            self.sleep(1.5)
            img = self.shot()
            if not self.has_button(img, "stamina_ok"):  # 没看到确认按钮就不乱点
                self.save_unknown(img, "apple")
                raise Stop(f"点了{name}但没认出确认框，已停止（没有点确定）")
            self.save_unknown(img, "apple")
            self.tap("stamina_ok", "决定")
            self.apples += 1
            log(f"  吃了{name}（第 {self.apples} 个）")
            self.sleep(2.5)
            return
        self.tap("stamina_close", "关闭行动力回复")
        raise Stop("AP 不足，且没有可用的苹果")

    def on_menu(self) -> None:
        """主界面 / 关卡列表：开了自动选关就自己进关卡，否则停止。"""
        self.finish_quest()
        if self.max_runs and self.runs >= self.max_runs:
            raise Stop("已回到主界面")
        if not self.cfg.get("quest", {}).get("auto"):
            if self.runs:
                raise Stop("已回到主界面")
            raise Stop("现在在主界面 / 关卡列表：请先进入关卡，或在「战斗配置」里打开自动选关")
        if self.nav_fail >= 2:
            raise Stop("自动选关连续两次没找到关卡，已停止")
        story = self.cfg.get("quest", {}).get("mode") == "story"
        if (self.navigator.navigate_story() if story else self.navigator.navigate()):
            self.nav_fail = 0
            self.battle_over = False
            self.wait_gone("menu", 8)
        else:
            self.nav_fail += 1

    def has_button(self, img: np.ndarray, point: str) -> bool:
        """某个点上是不是有对话框的白色圆角按钮（两种宽度，文字部分不比对；只在这个点附近找）。"""
        fx, fy = self.pts[point]
        h, w = img.shape[:2]
        for name in ("button_generic", "button_dialog"):
            if not self.vision.has(name):
                continue
            tpl = self.vision.tpls[name]
            th, tw = tpl.shape[:2]
            x0, x1 = max(0, round(fx * w - tw * 0.8)), min(w, round(fx * w + tw * 0.8))
            y0, y1 = max(0, round(fy * h - th * 1.2)), min(h, round(fy * h + th * 1.2))
            roi = img[y0:y1, x0:x1]
            if roi.shape[0] < th or roi.shape[1] < tw:
                continue
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED, mask=self.vision.masks.get(name))
            if float(np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0).max()) >= 0.9:
                return True
        return False

    def save_unknown(self, img: np.ndarray, prefix: str = "") -> Path:
        d = SHOT_DIR / "unknown"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{prefix + '_' if prefix else ''}{datetime.now():%m%d_%H%M%S}.png"
        cv2.imwrite(str(p), img)
        for old in sorted(d.glob("*.png"), key=lambda q: q.stat().st_mtime)[:-30]:
            old.unlink(missing_ok=True)
        return p

    def tap_quest_start(self, img: np.ndarray) -> None:
        """「是否开始关卡？」确认框：「开始」按钮在这行字的右下方（实测相对位置）。"""
        _, (x0, y0, x1, y1) = self.vision.box(img, "quest_start_confirm")
        h, w = img.shape[:2]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.tap((cx + 155 / w, cy + 144 / h), "开始关卡")
        self.sleep(2.0)

    def on_continue(self, pt) -> None:
        """「连续出击」对话框：还要继续就点连续出击；局数够了就点左边的「关闭」再停止。"""
        self.finish_quest()
        if self.max_runs and self.runs >= self.max_runs:
            # FGO-py：关闭按钮在连续出击按钮左边 413px（1280×720）= 826 脚本单位
            self.tap((pt[0] - 826 * self.layout.scale, pt[1]), "关闭（不再连续出击）")
            self.sleep(1.5)
            raise Stop("局数已到")
        self.tap(pt, "连续出击")
        self.wait_gone("repeat", 10)

    def check_runs_left(self) -> None:
        if not self.quest_counted and self.max_runs and self.runs >= self.max_runs:
            raise Stop("局数已到")

    def finish_quest(self) -> None:
        """这一局打完了（结算点「下一步」、回到主界面、或出现「连续出击」时调用，重复调用没关系）。"""
        if not self.quest_counted:
            return
        self.quest_counted = False
        self.completed += 1
        if self.run_started:
            self.run_times.append(time.time() - self.run_started)
            log(f"✔ 打完第 {self.completed} 局，用时 {self.run_times[-1]:.0f} 秒")
        self.run_started = 0.0

    def count_quest(self) -> None:
        """进入一个关卡记一局（每日、连续出击、主线都从助战选择进来；中途接管时在战斗里记）。"""
        if self.quest_counted:
            return
        self.quest_counted = True
        self.run_started = time.time()
        self.runs += 1
        self.battle_over = False
        self.dead_skills = set()
        self.empty_slots = set()
        self.turn = 0
        self.wave_turn = 0
        self.stage.reset()
        log(f"▶ 开始第 {self.runs} 局" + (f" / {self.max_runs}" if self.max_runs else ""))

    def start_battle(self, pt, label: str) -> None:
        """编队界面「开始任务」。"""
        self.check_runs_left()
        self.tap(pt, label)
        self.wait_gone("start_quest", 10)
        self.party_tried = False
        self.count_quest()

    def wait_gone(self, name: str, timeout: float = 12.0) -> bool:
        """点完按钮后等这个画面消失（加载时画面还在，别重复点）。"""
        end = time.time() + timeout
        while time.time() < end:
            self.sleep(0.8)
            if not self.vision.find(self.shot(), name):
                return True
        log(f"  ⚠️ 点了以后 {timeout:.0f} 秒还停在「{name}」画面")
        return False

    def on_support(self, img: np.ndarray) -> None:
        self.check_runs_left()
        pt = self.vision.find(img, "support_pick")
        if pt:
            self.tap(pt, "指定助战")
        elif not self.supporter.choose():
            if self.supporter.wanted():
                if self.cfg.get("support", {}).get("fallback", "first") == "stop":
                    raise Stop("没找到想要的助战，已停在助战选择界面（可以在设置里改成「选第一个」）")
                self.supporter.to_top()
            self.tap("support_first", "第一个助战")
        self.wait_gone("support")
        self.count_quest()

    def on_portrait(self, img: np.ndarray) -> None:
        """画面变成竖屏：镜像暂停，或者 FGO 退到了手机桌面。只会点「继续」，别的一律不点（免得在桌面上误开 App）。"""
        now = time.time()
        pt = self.vision.find(img, "mirror_resume")
        if pt:
            self.tap(pt, "继续镜像")
            self.sleep(3.0)
        elif not self.portrait_since:
            log("⚠️ 画面是竖屏（FGO 可能退到了桌面），先不点击，等它恢复")
        self.portrait_since = self.portrait_since or now
        if now - self.portrait_since > 90:
            raise Stop("画面一直是竖屏：FGO 可能闪退或被切走了")
        self.sleep(2.0)

    def step(self) -> None:
        img = self.shot()
        if img.shape[0] > img.shape[1]:
            self.on_portrait(img)
            return
        self.portrait_since = 0.0
        for name in SCREEN_ORDER:
            pt = self.vision.find(img, name)
            if not pt:
                continue
            self.blind_taps = 0
            self.screen = name
            self.last_known = self.last_seen = time.time()
            self.same_count = self.same_count + 1 if name == self.last_name else 1
            self.last_name = name
            if self.same_count > MAX_SAME:
                p = self.save_unknown(img, "stuck")
                raise Stop(f"在「{TEMPLATES.get(name, name)}」画面点了 {MAX_SAME} 次都没变化，已停止（截图 {p.name}）")
            if name == "defeat":
                self.save_unknown(img, "defeat")
                raise Stop("战败了，已停止（没有点续关，令咒和圣晶石都没动）")
            elif name == "result_tap":
                self.tap(pt, "结算")
                self.battle_over = True
                self.sleep(0.6)
            elif name == "mirror_resume":
                self.tap(pt, "继续镜像")
                self.sleep(3.0)
            elif name == "retry":
                self.tap(pt, "重试（网络错误）")
                self.sleep(3.0)
            elif name == "detail_close":
                self.tap(pt, "关闭从者详情窗口")
                self.sleep(1.0)
            elif name == "popup_close":
                self.tap(pt, "关闭说明弹窗")
                self.sleep(1.2)
            elif name == "quest_start_confirm":
                self.tap_quest_start(img)
            elif name == "story_skip_confirm":
                self.tap("story_skip_yes", "确认跳过剧情")
                self.sleep(2.0)
            elif name == "story_skip":
                if not self.story_cfg.get("skip", True) and self.last_story is not None and screen_changed(self.last_story, img):
                    self.same_count = 1  # 剧情在往下走，不算卡住
                self.last_story = img
                self.on_story(img, pt)
            elif name == "ap_low":
                self.on_ap_low()
            elif name == "skill_confirm":
                self.tap(pt, "技能确认")
            elif name == "friend_request":
                self.tap("friend_reject", "结束（不申请好友）")
                self.sleep(1.5)
            elif name == "friend_no":
                self.tap(pt, "不申请好友")
            elif name == "repeat":
                self.on_continue(pt)
            elif name == "menu":
                self.on_menu()
            elif name == "next":
                if self.quest_counted and self.cfg.get("loot", True):
                    self.sleep(0.5)
                    self.record_loot(self.shot())
                self.tap(pt, "下一步")
                self.battle_over = True
                self.finish_quest()
                self.sleep(1.0)
            elif name == "support":
                self.on_support(img)
            elif name == "start_quest":
                self.on_party(img, pt)
            elif name == "attack":
                self.adopt_battle()
                self.do_turn(img)
            return
        # 没有「跳过」按钮的剧情：选选项 / 点对话框；特殊关卡的「开始」确认框
        import story
        if story.is_talking(img) or story.find_choices(img):
            self.screen = "story"
            self.last_known = now = time.time()
            if self.last_story is None or screen_changed(self.last_story, img):
                self.last_seen = now  # 对话在往下走；一直不动就交给 stuck_timeout
            self.last_story, self.blind_taps = img, 0
            self.on_story(img, None)
            return
        start = story.start_button(img)
        decide = None if start else story.decide_button(img)
        if start or decide:
            self.screen = "quest_start_confirm" if start else "start_quest"
            self.last_known = time.time()
            self.tap_px(start or decide, "开始（特殊关卡）" if start else "决定（编队）")
            self.sleep(2.0)
            return
        # 打完结算后的申请好友界面（没截 friend_no 模板时）：在「不申请」的位置附近找一个对话框按钮
        if self.battle_over and self.has_button(img, "friend_reject"):
            self.save_unknown(img, "friend")  # 留档：确认真的是申请好友界面
            self.screen = "friend"
            self.last_known = self.last_seen = time.time()
            self.tap("friend_reject", "不申请好友")
            self.sleep(1.5)
            return
        # 停在选卡界面（比如脚本启动时已经点过 Attack）：直接选卡
        if self.on_card_screen(img):
            self.screen = "cards"
            self.last_known = self.last_seen = time.time()
            self.adopt_battle()
            self.turn += 1
            plan, label = self.current_plan(img, command_phase=False)
            log(f"第 {self.runs} 局 · {label}（已在选卡界面）")
            self.select_cards(plan, img)
            return
        self.screen = self.last_name = ""
        now = time.time()
        stuck = self.cfg.get("stuck_timeout", 300)
        if stuck and now - self.last_seen > stuck:
            raise Stop(f"超过 {stuck} 秒认不出任何界面，可能卡住了")
        # 没认出任何界面：战斗动画 / 结算动画。卡太久就点一下结算的空白处跳过
        wait = self.cfg.get("blind_tap_after", 8)
        if now - self.last_known > wait:
            self.blind_taps += 1
            if self.blind_taps % 3 == 0:  # 连续认不出：存一张图，方便补模板
                self.save_unknown(img)
                if self.blind_taps == 3:
                    log("  连续认不出画面（多半是动画或结算），截图存到 shots/unknown/；如果一直卡住再补模板")
            limit = self.cfg.get("max_blind_taps", 15)
            if self.turn and not self.battle_over:
                limit *= 2  # 战斗中连放宝具加敌方回合，动画可能超过一分钟
            if limit and self.blind_taps > limit:
                raise Stop(f"连续 {limit} 次认不出画面，已停止（截图在 shots/unknown/）")
            self.tap("safe_tap", "空白处（跳过动画/结算）")
            self.last_known = now - wait / 2

    def run(self) -> None:
        self.status = "running"
        self.started_at = time.time()
        self.last_known = self.last_seen = time.time()
        log(f"开始运行（游戏区 {self.layout.screen_aspect:.2f}:1，{'宽屏' if self.layout.wide else '16:9'}布局"
            f"{'，试运行不点击' if self.dry else ''}）。把鼠标甩到屏幕左上角可紧急停止")
        interval = self.cfg.get("poll_interval", 0.8)
        try:
            while True:
                check_abort()
                self.step()
                self.sleep(interval)
        except Stop as e:
            manual = str(e) == "手动停止"
            self.status = "stopped" if manual else "done"
            self.result = f"{e}（打完 {self.completed} 局，吃了 {self.apples} 个苹果）"
            log("■ " + self.result)
            if not manual:
                notify(self.result)
        except (Aborted, KeyboardInterrupt) as e:
            self.status = "stopped"
            self.result = f"手动停止：{e or 'Ctrl+C'}"
            log(f"■ {self.result}")
        except Exception as e:
            self.status = "error"
            self.result = f"出错：{e}"
            log(f"■ {self.result}")
            SHOT_DIR.mkdir(exist_ok=True)
            try:
                p = SHOT_DIR / f"error_{datetime.now():%m%d_%H%M%S}.png"
                cv2.imwrite(str(p), self.mirror.screenshot())
                log(f"出错时的截图：{p}")
            except Exception:
                pass
            notify(f"脚本出错：{e}")
            raise


# ---------------- 工具命令 ----------------
def cmd_check(_args) -> None:
    m = Mirror()
    log(f"找到窗口 #{m.wid}：位置 ({m.x:.0f}, {m.y:.0f})，大小 {m.w:.0f}×{m.h:.0f} pt，"
        f"{'横屏' if m.w > m.h else '竖屏'}，{'在前台' if m.is_front() else '不在前台'}")
    img = m.screenshot()
    SHOT_DIR.mkdir(exist_ok=True)
    p = SHOT_DIR / "check.png"
    cv2.imwrite(str(p), img)
    log(f"截图正常（{img.shape[1]}×{img.shape[0]}），已保存 {p}")
    try:
        lay = load_layout(m)
        log(f"校准：游戏区 {lay.screen_aspect:.3f}:1，{'宽屏' if lay.wide else '16:9'}布局 ✅")
    except RuntimeError as e:
        log(f"校准：{e}")
    have = set(Vision(0.85).tpls)
    log("模板：")
    for n, desc in TEMPLATES.items():
        log(f"  {'✅' if n in have else '  '} {n:<14} {desc}")


def cmd_calibrate(args) -> None:
    m = Mirror()
    if args.image:
        img = normalize(cv2.imread(args.image))
    else:
        img = m.screenshot()
    h, w = img.shape[:2]
    if args.rect:
        rect = tuple(args.rect)
    else:
        rect = detect_game_rect(img)
        if rect is None:
            sys.exit("❌ 没找到游戏画面区域：请在画面明亮的界面（比如主界面、战斗界面）再试，或用 --rect 手动指定")
    if w < h and not args.force:
        sys.exit("❌ 窗口是竖屏。FGO 是横屏游戏：请打开 FGO、等画面转成横屏后再校准（确实要校准竖屏加 --force）")
    save_calibration(rect, w / h)
    lay = Layout(*rect, w / h)
    log(f"游戏区（窗口比例）：x {rect[0]:.3f}~{rect[2]:.3f}，y {rect[1]:.3f}~{rect[3]:.3f}")
    log(f"游戏区宽高比 {lay.screen_aspect:.3f}:1 → {'宽屏' if lay.wide else '16:9'}布局（FGA 坐标）")
    SHOT_DIR.mkdir(exist_ok=True)
    p = SHOT_DIR / "calibrate.png"
    cv2.imwrite(str(p), draw_points(img, all_points(lay, load_config()), lay))
    log(f"已保存 {CALIB.name}，坐标预览图：{p}")
    log("在战斗界面校准，预览图上的点应该落在技能 / Attack 上；不对的点可以在 config.json 的 positions_override 里覆盖")
    if not args.no_open:
        subprocess.run(["open", str(p)])


def cmd_shot(_args) -> None:
    SHOT_DIR.mkdir(exist_ok=True)
    p = SHOT_DIR / f"shot_{datetime.now():%m%d_%H%M%S}.png"
    cv2.imwrite(str(p), Mirror().screenshot())
    log(f"已保存 {p}")


def cmd_crop(args) -> None:
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"读不到图片 {args.image}")
        img = normalize(img)
    else:
        img = Mirror().screenshot()
    print("在弹出的窗口里拖框选出模板区域，按 回车/空格 确认，按 c 取消")
    x, y, w, h = cv2.selectROI(f"crop: {args.name}", img, showCrosshair=True)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    if w < 4 or h < 4:
        sys.exit("已取消")
    TPL_DIR.mkdir(exist_ok=True)
    p = TPL_DIR / f"{args.name}.png"
    cv2.imwrite(str(p), img[y:y + h, x:x + w])
    log(f"已保存模板 {p}（{w}×{h}）")
    if args.name not in TEMPLATES:
        log(f"提示：{args.name} 不是脚本内置使用的模板名，可用的名字见 `./fgo check`")


def cmd_match(args) -> None:
    v = Vision(load_config().get("match_threshold", 0.85))
    img = normalize(cv2.imread(args.image)) if args.image else Mirror().screenshot()
    names = [args.name] if args.name else sorted(v.tpls)
    for n in names:
        if not v.has(n):
            log(f"  {n}: 没有这个模板")
            continue
        s, (fx, fy) = v.score(img, n)
        log(f"  {'✅' if s >= v.threshold_of(n) else '  '} {n:<14} 相似度 {s:.3f}  位置 ({fx:.3f}, {fy:.3f})")


def cmd_where(_args) -> None:
    m = Mirror()
    try:
        lay = load_layout(m)
    except RuntimeError:
        lay = None
    print("移动鼠标到 iPhone 镜像窗口里的目标位置。[x, y] 是 positions_override 用的窗口比例坐标。Ctrl+C 结束")
    try:
        while True:
            m.refresh()
            fx, fy = m.screen_to_frac(*mouse_pos())
            extra = ""
            if lay is not None:
                sx, sy = lay.to_script(fx, fy)
                extra = f"  脚本坐标(中线) ({sx:+.0f}, {sy:.0f})"
            inside = 0 <= fx <= 1 and 0 <= fy <= 1
            print(f"\r  [{fx:.3f}, {fy:.3f}]{extra} {'' if inside else '(窗口外)'}        ", end="", flush=True)
            time.sleep(0.15)
    except KeyboardInterrupt:
        print()


def resolve_target(m: Mirror, target: list[str]) -> list[tuple[str, tuple[float, float]]]:
    """把命令行参数解析成点：可以是两个数字（比例坐标），也可以是点名 / 点名前缀。"""
    if len(target) == 2:
        try:
            return [(f"({target[0]}, {target[1]})", (float(target[0]), float(target[1])))]
        except ValueError:
            pass
    pts = all_points(load_layout(m), load_config())
    out = []
    for t in target:
        hit = [(k, v) for k, v in pts.items() if k == t] or [(k, v) for k, v in pts.items() if k.startswith(t)]
        if not hit:
            sys.exit(f"没有叫 {t} 的点。可用：{', '.join(pts)}")
        out += hit
    return out


def cmd_tap(args) -> None:
    m = Mirror()
    for name, (fx, fy) in resolve_target(m, args.target):
        m.tap(fx, fy, jitter=0)
        log(f"已点击 {name} ({fx:.3f}, {fy:.3f})")
        time.sleep(0.6)


def cmd_hover(args) -> None:
    m = Mirror()
    targets = args.target or ["skill", "attack", "card", "np", "target", "enemy", "master"]
    print("只移动光标、不点击。看光标是否落在对应按钮上。Ctrl+C 结束")
    try:
        for name, (fx, fy) in resolve_target(m, targets):
            m.hover(fx, fy)
            log(f"  {name:<14} ({fx:.3f}, {fy:.3f})")
            time.sleep(args.delay)
    except KeyboardInterrupt:
        print()


def cmd_test(_args) -> None:
    """各组测试互不依赖，并行跑。"""
    import re
    path = ROOT / "tests" / "test_logic.py"
    if not (ROOT / "tests" / "shots").is_dir():
        print("没有 tests/shots/：测试用的是真实游戏截图，里面有其他玩家的昵称和游戏素材，没有放进仓库，所以这里跑不了。")
        sys.exit(1)
    groups = re.findall(r"^class (\w+)\(Base\)", path.read_text(encoding="utf-8"), re.M)
    procs = [(g, subprocess.Popen([sys.executable, str(path), g], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for g in groups]
    failed = 0
    for g, proc in procs:
        out = proc.communicate()[0]
        n = re.search(r"Ran (\d+) test", out)
        ok = proc.returncode == 0
        failed += not ok
        print(f"{'✅' if ok else '❌'} {g:<8} {n.group(1) if n else '?'} 项")
        if not ok:
            print(out)
    sys.exit(1 if failed else 0)


def cmd_web(args) -> None:
    import web
    web.serve(args.port, not args.no_open)


def cmd_run(args) -> None:
    Bot(args.runs, args.apples, args.dry_run).run()


def main() -> None:
    ap = argparse.ArgumentParser(description="iPhone 镜像 FGO 自动刷本")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="检查窗口、截图权限、校准和模板").set_defaults(fn=cmd_check)

    p = sub.add_parser("calibrate", help="识别游戏画面区域，按 FGA 坐标算出所有按钮位置并出预览图")
    p.add_argument("--image", help="用已有截图校准")
    p.add_argument("--rect", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="手动指定游戏区（窗口比例）")
    p.add_argument("--no-open", action="store_true", help="不自动打开预览图")
    p.add_argument("--force", action="store_true", help="竖屏也保存校准")
    p.set_defaults(fn=cmd_calibrate)

    sub.add_parser("shot", help="保存一张当前截图到 shots/").set_defaults(fn=cmd_shot)

    p = sub.add_parser("crop", help="截图并框选保存模板")
    p.add_argument("name", help="模板名，例如 attack")
    p.add_argument("--image", help="从已有截图裁剪，而不是现截")
    p.set_defaults(fn=cmd_crop)

    p = sub.add_parser("match", help="测试模板匹配相似度")
    p.add_argument("name", nargs="?", help="模板名，不写则测全部")
    p.add_argument("--image", help="用已有截图测试")
    p.set_defaults(fn=cmd_match)

    sub.add_parser("where", help="实时显示鼠标在窗口里的坐标").set_defaults(fn=cmd_where)

    p = sub.add_parser("hover", help="把光标依次移到各个点上（不点击），目测坐标")
    p.add_argument("target", nargs="*", help="点名或前缀，如 card / skill1 / attack；不写则全部战斗按钮")
    p.add_argument("--delay", type=float, default=0.8)
    p.set_defaults(fn=cmd_hover)

    p = sub.add_parser("tap", help="点击某个点：点名（如 attack）或比例坐标（如 0.5 0.5）")
    p.add_argument("target", nargs="+")
    p.set_defaults(fn=cmd_tap)

    p = sub.add_parser("test", help="用真实截图做回归测试（不碰手机）")
    p.set_defaults(fn=cmd_test)

    p = sub.add_parser("web", help="打开网页控制台（推荐）")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    p.set_defaults(fn=cmd_web)

    p = sub.add_parser("run", help="开始自动刷本")
    p.add_argument("-n", "--runs", type=int, default=0, help="刷几局后停止（0 = 不限，直到 AP 用完）")
    p.add_argument("-a", "--apples", type=int, default=0, help="最多吃几个苹果（默认 0）")
    p.add_argument("--dry-run", action="store_true", help="只识别和打印，不真正点击")
    p.set_defaults(fn=cmd_run)

    args = ap.parse_args()
    try:
        args.fn(args)
    except (MirrorNotFound, RuntimeError) as e:
        sys.exit(f"❌ {e}")


if __name__ == "__main__":
    main()
