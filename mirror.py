"""iPhone 镜像窗口的查找、截图与点击（macOS）。

坐标约定：
- 截图统一缩放到宽 NORM_W 像素（"归一化图"），模板也在这个尺度下裁剪，
  这样窗口大小 / Retina 倍率变化不影响识图。
- 对外的点击坐标一律用比例 (fx, fy)，范围 0~1，相对于窗口左上角。
"""
from __future__ import annotations

import os
import random
import subprocess
import tempfile
import time

import cv2
import numpy as np
import Quartz
from AppKit import NSRunningApplication

BUNDLE_ID = "com.apple.ScreenContinuity"
OWNER_NAMES = {"iPhone Mirroring", "iPhone镜像", "iPhone 镜像"}
NORM_W = 1200
# iPhone 镜像窗口的固定边框（点）：左右下 7.5、上 37.5（含标题条），不随窗口缩放。实测 813~915pt 宽都一样。
EDGE, TOP = 7.5, 37.5
# 横屏时把游戏画面统一贴到标准画布上：左右各留 10px、上 49px、下 10px。
# 这样窗口怎么缩放，模板、区域、坐标都不变。
CANON_X, CANON_TOP, CANON_BOTTOM = 10, 49, 10
CANON_W = NORM_W - 2 * CANON_X


def canon_height(win_w: float, win_h: float) -> int:
    """标准画布里游戏画面的高度（像素）。"""
    return round(CANON_W * (win_h - TOP - EDGE) / (win_w - 2 * EDGE))


def is_black(img: np.ndarray, threshold: float = 6.0) -> bool:
    """整屏接近全黑（波次切换 / 战斗结束的过场）。"""
    return float(img.mean()) < threshold


class MirrorNotFound(RuntimeError):
    pass


class Aborted(RuntimeError):
    """用户把鼠标甩到屏幕左上角，紧急停止。"""


def mouse_pos() -> tuple[float, float]:
    loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    return loc.x, loc.y


def check_abort() -> None:
    x, y = mouse_pos()
    if x <= 3 and y <= 3:
        raise Aborted("鼠标位于屏幕左上角，紧急停止")


class Mirror:
    def __init__(self) -> None:
        self.wid = 0
        self.x = self.y = self.w = self.h = 0.0
        self.pid = 0
        self.refresh()

    # ---------- 窗口 ----------
    def refresh(self) -> None:
        apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_(BUNDLE_ID)
        pids = {a.processIdentifier() for a in apps}
        infos = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        ) or []
        best = None
        for w in infos:
            if w.get("kCGWindowLayer", 0) != 0:
                continue
            if w.get("kCGWindowOwnerPID") not in pids and w.get("kCGWindowOwnerName") not in OWNER_NAMES:
                continue
            b = w["kCGWindowBounds"]
            area = b["Width"] * b["Height"]
            if area < 40_000:
                continue
            if best is None or area > best[1]:
                best = (w, area)
        if best is None:
            raise MirrorNotFound("没找到 iPhone 镜像窗口：请先打开「iPhone 镜像」并连上手机，窗口不要最小化")
        w = best[0]
        b = w["kCGWindowBounds"]
        self.wid = int(w["kCGWindowNumber"])
        self.pid = int(w["kCGWindowOwnerPID"])
        self.x, self.y, self.w, self.h = b["X"], b["Y"], b["Width"], b["Height"]

    def is_front(self) -> bool:
        """向窗口服务器查询最前面的普通窗口是不是 iPhone 镜像。

        不用 NSRunningApplication.isActive：没有事件循环的进程里它是过期值。
        """
        infos = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        ) or []
        for w in infos:  # 按从前到后排列
            if w.get("kCGWindowLayer", 0) != 0 or w.get("kCGWindowAlpha", 1) == 0:
                continue
            b = w["kCGWindowBounds"]
            if b["Width"] * b["Height"] < 2_500:
                continue
            return int(w.get("kCGWindowOwnerPID", -1)) == self.pid
        return False

    def activate(self) -> None:
        """把 iPhone 镜像切到前台。刚切过来时点击会被吞掉，所以切换后要等一下。"""
        if self.is_front():
            return
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(self.pid)
        if app is not None:
            app.activateWithOptions_(1 << 1)  # NSApplicationActivateIgnoringOtherApps
        for _ in range(10):
            time.sleep(0.1)
            if self.is_front():
                break
        else:
            # 兜底：System Events 能跨桌面空间切换（首次会请求「自动化」权限）
            subprocess.run(
                ["osascript", "-e",
                 f'tell application "System Events" to set frontmost of '
                 f'(first process whose unix id is {self.pid}) to true'],
                capture_output=True, timeout=5,
            )
            time.sleep(0.4)
            if not self.is_front():
                raise RuntimeError("没能把 iPhone 镜像切到前台（是否在别的桌面 / 被全屏应用挡住？）")
        time.sleep(0.3)

    # ---------- 截图 ----------
    def screenshot(self, retries: int = 3) -> np.ndarray:
        """返回归一化（宽 NORM_W）的 BGR 图。

        黑屏是正常画面（波次切换、战斗结束），不再当作权限问题。
        只有 screencapture 连续失败才报错；偶尔一次失败（窗口正在重绘/切换）会重试。
        用 BMP 格式：没有色彩配置文件，不会刷 libpng 警告，解码也更快。
        """
        last_err = ""
        for attempt in range(retries):
            self.refresh()
            fd, path = tempfile.mkstemp(suffix=".bmp")
            os.close(fd)
            try:
                r = subprocess.run(
                    ["screencapture", "-x", "-o", "-l", str(self.wid), "-t", "bmp", path],
                    capture_output=True, text=True, timeout=10,
                )
                img = cv2.imread(path, cv2.IMREAD_COLOR) if r.returncode == 0 else None
                last_err = r.stderr.strip() or f"exit {r.returncode}"
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
            if img is not None and img.size > 0:
                return self.to_canon(img)
            time.sleep(0.3 * (attempt + 1))
        raise RuntimeError(
            f"截图连续失败（{last_err}）：运行脚本的 App 可能没有「录屏与系统录音」权限。"
            "到 系统设置 › 隐私与安全性 › 录屏与系统录音 里打开它，然后重启这个 App"
        )

    # ---------- 点击 ----------
    @property
    def landscape(self) -> bool:
        return self.w > self.h

    def canon_aspect(self) -> float:
        """标准画布的宽高比（只取决于手机屏幕比例，不随窗口大小变）。"""
        if not self.landscape:
            return self.w / self.h
        return NORM_W / (CANON_TOP + canon_height(self.w, self.h) + CANON_BOTTOM)

    def to_canon(self, img: np.ndarray) -> np.ndarray:
        """窗口截图 → 标准画布（宽 NORM_W）。竖屏（桌面 / 连接暂停）不处理边框，只按宽缩放。"""
        h, w = img.shape[:2]
        if w <= h:
            return cv2.resize(img, (NORM_W, round(h * NORM_W / w)), interpolation=cv2.INTER_AREA)
        k = w / self.w  # Retina 倍率
        x0, x1 = round(EDGE * k), round(w - EDGE * k)
        y0, y1 = round(TOP * k), round(h - EDGE * k)
        ch = canon_height(self.w, self.h)
        out = np.zeros((CANON_TOP + ch + CANON_BOTTOM, NORM_W, 3), np.uint8)
        out[CANON_TOP:CANON_TOP + ch, CANON_X:CANON_X + CANON_W] = cv2.resize(
            img[y0:y1, x0:x1], (CANON_W, ch), interpolation=cv2.INTER_AREA)
        return out

    def frac_to_screen(self, fx: float, fy: float) -> tuple[float, float]:
        if not self.landscape:
            return self.x + fx * self.w, self.y + fy * self.h
        ch = canon_height(self.w, self.h)
        u = (fx * NORM_W - CANON_X) / CANON_W
        v = (fy * (CANON_TOP + ch + CANON_BOTTOM) - CANON_TOP) / ch
        return self.x + EDGE + u * (self.w - 2 * EDGE), self.y + TOP + v * (self.h - TOP - EDGE)

    def screen_to_frac(self, sx: float, sy: float) -> tuple[float, float]:
        if not self.landscape:
            return (sx - self.x) / self.w, (sy - self.y) / self.h
        ch = canon_height(self.w, self.h)
        u = (sx - self.x - EDGE) / (self.w - 2 * EDGE)
        v = (sy - self.y - TOP) / (self.h - TOP - EDGE)
        return (CANON_X + u * CANON_W) / NORM_W, (CANON_TOP + v * ch) / (CANON_TOP + ch + CANON_BOTTOM)

    @property
    def max_tap_y(self) -> float:
        """横屏时最低能点到哪：再往下是 iPhone「回主屏幕」的手势区，实测点 y=573 会退回桌面、点 535 没事。"""
        return 545 / 603 if self.landscape else 0.99

    def tap(self, fx: float, fy: float, jitter: float = 0.004, dry: bool = False) -> None:
        check_abort()
        self.refresh()
        fx += random.uniform(-jitter, jitter)
        fy += random.uniform(-jitter, jitter)
        fx = min(max(fx, 0.01), 0.99)
        fy = min(max(fy, 0.01), self.max_tap_y)
        sx, sy = self.frac_to_screen(fx, fy)
        if dry:
            print(f"    [dry-run] tap ({fx:.3f}, {fy:.3f})")
            return
        self.activate()
        pt = Quartz.CGPointMake(sx, sy)
        orig = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        # 点击期间断开实体鼠标并隐藏光标，你碰到鼠标也不会把点击带偏（mirroir-mcp 的做法）。
        # iPhone 镜像只认 HID 层事件，所以必须 post 到 kCGHIDEventTap。
        Quartz.CGAssociateMouseAndMouseCursorPosition(False)
        Quartz.CGDisplayHideCursor(Quartz.CGMainDisplayID())
        try:
            for kind, delay in (
                (Quartz.kCGEventLeftMouseDown, random.uniform(0.05, 0.09)),
                (Quartz.kCGEventLeftMouseUp, 0.03),
            ):
                ev = Quartz.CGEventCreateMouseEvent(None, kind, pt, Quartz.kCGMouseButtonLeft)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
                time.sleep(delay)
            Quartz.CGWarpMouseCursorPosition(orig)  # 光标放回原处
        finally:
            Quartz.CGAssociateMouseAndMouseCursorPosition(True)
            Quartz.CGDisplayShowCursor(Quartz.CGMainDisplayID())

    def hover(self, fx: float, fy: float) -> None:
        """只移动光标、不点击，用来目测坐标。"""
        self.refresh()
        Quartz.CGWarpMouseCursorPosition(Quartz.CGPointMake(*self.frac_to_screen(fx, fy)))


def _post_mouse(kind, pt) -> None:
    ev = Quartz.CGEventCreateMouseEvent(None, kind, pt, Quartz.kCGMouseButtonLeft)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def drag(mirror: "Mirror", fx0: float, fy0: float, fx1: float, fy1: float, duration: float = 0.5, hold: float = 0.15) -> None:
    """按住拖动（相当于手指滑动列表）。最后停顿一下再松手，避免列表惯性滚太远。"""
    check_abort()
    mirror.refresh()
    mirror.activate()
    x0, y0 = mirror.frac_to_screen(fx0, fy0)
    x1, y1 = mirror.frac_to_screen(fx1, fy1)
    orig = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    Quartz.CGAssociateMouseAndMouseCursorPosition(False)
    try:
        _post_mouse(Quartz.kCGEventLeftMouseDown, Quartz.CGPointMake(x0, y0))
        steps = max(8, int(duration / 0.016))
        for i in range(1, steps + 1):
            t = i / steps
            _post_mouse(Quartz.kCGEventLeftMouseDragged, Quartz.CGPointMake(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            time.sleep(duration / steps)
        time.sleep(hold)
        _post_mouse(Quartz.kCGEventLeftMouseUp, Quartz.CGPointMake(x1, y1))
        time.sleep(0.03)
        Quartz.CGWarpMouseCursorPosition(orig)
    finally:
        Quartz.CGAssociateMouseAndMouseCursorPosition(True)
