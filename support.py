"""选助战：按名字找想要的从者（可要求同一张礼装），翻页、切职阶、刷新列表。

列表每一行都有「从者」标签，右边是从者名（白字，和等级、立绘、灵基无关），所以按名字认。
偏好存在 templates/support/：prefs.json + name_<id>.png（名字）+ ce_<id>.png（礼装）+ face_<id>.png（头像，网页显示用）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

DIR = Path(__file__).resolve().parent / "templates" / "support"
PREFS = DIR / "prefs.json"
CLASSES = {"all": "全部", "saber": "剑", "archer": "弓", "lancer": "枪", "rider": "骑", "caster": "术",
           "assassin": "杀", "berserker": "狂", "extra": "EXTRA", "mix": "混合"}
ROW_Y = (205, 578)          # 「从者」标签完整可见的范围（归一化图）
NAME_X = (400, 748)         # 名字一栏
REFRESH_BTN, REFRESH_YES, REFRESH_NO, REFRESH_CLOSE = (778, 147), (750, 475), (450, 475), (600, 474)
REFRESH_WAIT = 12           # 「列表更新」冷却约 10 秒


def _load(name: str) -> np.ndarray | None:
    p = DIR / f"{name}.png"
    return cv2.imread(str(p), cv2.IMREAD_COLOR) if p.exists() else None


def _match(img: np.ndarray, tpl: np.ndarray | None) -> tuple[float, tuple[int, int]]:
    if tpl is None or img.shape[0] < tpl.shape[0] or img.shape[1] < tpl.shape[1]:
        return 0.0, (0, 0)
    res = np.nan_to_num(cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED))
    _, s, _, loc = cv2.minMaxLoc(res)
    return float(s), loc


# ---------------- 偏好的读写 ----------------
def load_prefs() -> dict[str, dict]:
    data = json.loads(PREFS.read_text(encoding="utf-8")) if PREFS.exists() else {}
    return {k: v for k, v in data.items() if (DIR / f"name_{k}.png").exists()}


def save_prefs(data: dict) -> None:
    PREFS.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def delete_pref(pid: str) -> None:
    data = load_prefs()
    data.pop(pid, None)
    save_prefs(data)
    for k in ("name", "ce", "face"):
        (DIR / f"{k}_{pid}.png").unlink(missing_ok=True)


def add_pref(img: np.ndarray, y: float, pid: str, label: str) -> dict:
    """把画面上 y 所在的那一行存成偏好。"""
    row = min(rows(img), key=lambda r: abs(r - y), default=None)
    if row is None or abs(row - y) > 80:
        raise ValueError("这里不是助战列表里的一行，请点在从者那一行上")
    x0, x1 = name_span(img, row)
    if x1 - x0 < 12:
        raise ValueError("没认出这一行的从者名字，换一行完整显示的试试")
    DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DIR / f"name_{pid}.png"), img[row - 13:row + 13, x0 - 3:x1 + 14])  # 右边留白，避免「A」匹配到「A·B」
    if row <= 530:  # 最下面一行礼装露不全
        cv2.imwrite(str(DIR / f"ce_{pid}.png"), img[row + 28:row + 56, 176:250])
    cv2.imwrite(str(DIR / f"face_{pid}.png"), img[max(0, row - 70):row + 58, 172:292])
    data = load_prefs()
    data[pid] = {"label": label.strip() or "助战", "cls": selected_tab(img) or "all"}
    save_prefs(data)
    return data[pid]


def rename_pref(pid: str, label: str) -> None:
    data = load_prefs()
    if pid not in data or not label.strip():
        raise ValueError("没有这个助战，或者名字是空的")
    data[pid]["label"] = label.strip()
    save_prefs(data)


def scan(img: np.ndarray) -> list[dict]:
    """当前画面上每一行：位置、从者名（文字识别，可能有个别错字）、头像小图。"""
    import base64
    import ocr
    out = []
    for r in rows(img):
        x0, x1 = name_span(img, r)
        text = "".join(t for t, _, _ in ocr.read(img[r - 16:r + 16, x0 - 6:x1 + 8], 3)) if x1 > x0 else ""
        for a, b in (("。", "·"), ("・", "·"), ("•", "·"), (" ", "")):
            text = text.replace(a, b)
        ok, buf = cv2.imencode(".jpg", img[max(0, r - 70):r + 14, 172:292])
        out.append({"y": r, "name": text, "full": r <= 530, "face": "data:image/jpeg;base64," + base64.b64encode(buf).decode()})
    return out


# ---------------- 识别 ----------------
def rows(img: np.ndarray) -> list[int]:
    """每一行「从者」标签的中心 y（从上到下）。"""
    t = _load("row")
    res = np.nan_to_num(cv2.matchTemplate(img[:, 312:368], t, cv2.TM_CCOEFF_NORMED))
    out = []
    while True:
        _, s, _, (_, y) = cv2.minMaxLoc(res)
        if s < 0.8:
            return sorted(out)
        res[max(0, y - 40):y + 40] = 0
        c = y + t.shape[0] // 2
        if ROW_Y[0] <= c <= ROW_Y[1]:
            out.append(c)


def name_span(img: np.ndarray, row: int) -> tuple[int, int]:
    hsv = cv2.cvtColor(img[row - 11:row + 11, NAME_X[0]:NAME_X[1]], cv2.COLOR_BGR2HSV)
    xs = np.where(((hsv[..., 1] < 70) & (hsv[..., 2] > 200)).sum(axis=0) >= 1)[0]
    return (NAME_X[0] + int(xs[0]), NAME_X[0] + int(xs[-1]) + 1) if len(xs) else (0, 0)


def tab_pos(img: np.ndarray, cls: str) -> tuple[int, int] | None:
    """职阶标签的位置。用图标找，不用固定坐标：有的关卡最前面会多一个「推荐」标签。"""
    s, (x, y) = _match(img[122:178, 90:700], _load(f"tab_{cls}"))
    return (90 + x + 13, 122 + y + 13) if s >= 0.75 else None


def selected_tab(img: np.ndarray) -> str | None:
    """当前选中的职阶：菱形外圈是亮蓝色的那个。"""
    best = (0.0, None)
    for c in CLASSES:
        p = tab_pos(img, c)
        if p:
            box = cv2.cvtColor(img[p[1] - 27:p[1] + 27, p[0] - 27:p[0] + 27], cv2.COLOR_BGR2HSV)
            glow = float(((box[..., 0] >= 98) & (box[..., 0] <= 118) & (box[..., 1] > 120) & (box[..., 2] > 215)).mean())
            best = max(best, (glow, c), key=lambda t: t[0])
    return best[1] if best[0] >= 0.05 else None


def find_pref(img: np.ndarray, pid: str, need_ce: bool = False) -> int | None:
    """画面上有没有这个从者，返回那一行的 y。"""
    name, ce = _load(f"name_{pid}"), _load(f"ce_{pid}")
    for r in rows(img):
        x0, x1 = name_span(img, r)
        if name is None or abs((x1 - x0) - (name.shape[1] - 17)) > 8:  # 名字长短不一样，肯定不是同一位
            continue
        if _match(img[max(0, r - 18):r + 18, NAME_X[0] - 8:NAME_X[1] + 14], name)[0] < 0.76:  # 同名 ≥0.83，异名 ≤0.67
            continue
        if need_ce and ce is not None and _match(img[r + 20:min(r + 64, img.shape[0]), 168:262], ce)[0] < 0.8:
            continue
        return r
    return None


def at_edge(img: np.ndarray, bottom: bool) -> bool:
    """滚动条到顶 / 到底了没有（右侧浅色滑块）。"""
    y0, y1 = (555, 575) if bottom else (186, 206)
    return float(cv2.cvtColor(img[y0:y1, 1101:1111], cv2.COLOR_BGR2GRAY).mean()) > 170


# ---------------- 操作 ----------------
class SupportPicker:
    def __init__(self, bot) -> None:
        self.bot = bot
        self.last_refresh = 0.0

    @property
    def cfg(self) -> dict:
        return self.bot.cfg.get("support", {})

    def wanted(self) -> list[str]:
        have = load_prefs()
        return [p for p in self.cfg.get("prefs", []) if p in have]

    def _tap(self, p, label: str) -> None:
        self.bot.tap((p[0] / 1200, p[1] / 603), label)

    def _swipe(self, down: bool) -> None:
        from mirror import drag
        a, b = (500 / 603, 215 / 603) if down else (215 / 603, 500 / 603)
        if not self.bot.dry:
            drag(self.bot.mirror, 650 / 1200, a, 650 / 1200, b, duration=0.45, hold=0.25)
        self.bot.sleep(0.8)

    def _scan(self, cls: str, target: str, others: list[str], seen: set[str]) -> int | None:
        """在一个职阶里从头翻到底找 target，顺便记下看到了哪些别的偏好。找到就停在那一页，返回行 y。"""
        img = self.bot.shot()
        if selected_tab(img) != cls:
            p = tab_pos(img, cls)
            if p is None:
                return None
            self._tap(p, f"职阶：{CLASSES[cls]}")
            self.bot.sleep(1.3)
            img = self.bot.shot()
        if self.bot.dry:
            return find_pref(img, target, bool(self.cfg.get("same_ce")))  # 试运行：只看当前这一页
        for _ in range(12):
            if at_edge(img, bottom=False):
                break
            self._swipe(down=False)
            img = self.bot.shot()
        need_ce = bool(self.cfg.get("same_ce"))
        for _ in range(15):
            for o in others:
                if o not in seen and find_pref(img, o, need_ce) is not None:
                    seen.add(o)
            y = find_pref(img, target, need_ce)
            if y is not None:
                return y
            if at_edge(img, bottom=True):
                return None
            self._swipe(down=True)
            img = self.bot.shot()
        return None

    def _refresh(self) -> bool:
        wait = REFRESH_WAIT - (time.time() - self.last_refresh)
        if wait > 0:
            self.bot.sleep(wait)
        self._tap(REFRESH_BTN, "列表更新")
        self.bot.sleep(1.3)
        img = self.bot.shot()
        if _match(img, _load("refresh"))[0] >= 0.85:
            self._tap(REFRESH_YES, "确认更新")
            self.last_refresh = time.time()
            self.bot.sleep(3.0)
            return True
        if _match(img, _load("refresh_wait"))[0] >= 0.85:
            self._tap(REFRESH_CLOSE, "刷新太频繁，关闭提示")
            self.last_refresh = time.time()
            self.bot.sleep(1.0)
        return False

    def choose(self) -> bool:
        """按偏好顺序选助战，点中返回 True；没有偏好、或怎么都找不到返回 False。"""
        from fgo import log
        prefs, want = load_prefs(), self.wanted()
        if not want:
            return False
        img = self.bot.shot()
        if _match(img, _load("refresh"))[0] >= 0.85:  # 上次停在刷新确认框上
            self._tap(REFRESH_NO, "取消刷新")
            self.bot.sleep(1.0)
        elif _match(img, _load("refresh_wait"))[0] >= 0.85:
            self._tap(REFRESH_CLOSE, "关闭提示")
            self.bot.sleep(1.0)
        import story
        guest = story.has_guest(img)  # 剧情指定的客将：想要的助战不在就直接用客将，不刷新
        rounds = 1 if guest else 1 + max(0, int(self.cfg.get("refresh", 2)))
        for k in range(rounds):
            scanned: dict[str, set[str]] = {}
            for pid in want:
                cls = prefs[pid].get("cls", "all")
                if cls in scanned and pid not in scanned[cls]:
                    continue  # 这个职阶刚翻过一遍，没有这位
                seen: set[str] = set()
                y = self._scan(cls, pid, [o for o in want if prefs[o].get("cls", "all") == cls and o != pid], seen)
                if y is not None:
                    self._tap((520, min(y, 535)), f"助战：{prefs[pid]['label']}")
                    return True
                scanned.setdefault(cls, set()).update(seen)
            log(f"  没找到想要的助战（{'、'.join(prefs[p]['label'] for p in want)}）" + ("，刷新列表" if k < rounds - 1 else ""))
            if k < rounds - 1:
                self._refresh() or self._refresh()
        return False

    def to_top(self) -> None:
        """翻回列表顶端（之后点第一个助战）。"""
        for _ in range(0 if self.bot.dry else 12):
            if at_edge(self.bot.shot(), bottom=False):
                return
            self._swipe(down=False)
