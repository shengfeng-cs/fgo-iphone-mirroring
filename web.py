"""网页控制台：`./fgo web` 启动，浏览器打开 http://127.0.0.1:8765

只监听本机 127.0.0.1；校验 Host 头，POST 必须是 JSON，避免被其他网页跨站调用。
"""
from __future__ import annotations

import json
import re
import threading
import time
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

import fgo
from layout import Layout, detect_game_rect
from mirror import Mirror, MirrorNotFound

WEB_DIR = Path(__file__).resolve().parent / "web"
NAME_RE = re.compile(r"^[a-z0-9_]{1,40}$")


class ApiError(Exception):
    pass


class Controller:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.shot_lock = threading.Lock()
        self.bot: fgo.Bot | None = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.logs: deque[tuple[int, str]] = deque(maxlen=1000)
        self.log_id = 0
        self.preview = None  # 最近一次发给网页的截图（裁剪模板、校准都基于它）
        self._env_cache: tuple[float, dict] | None = None
        fgo.LOG_HOOKS.append(self._on_log)

    # ---------- 日志 ----------
    def _on_log(self, line: str) -> None:
        with self.lock:
            self.log_id += 1
            self.logs.append((self.log_id, line))

    def logs_since(self, since: int) -> list:
        with self.lock:
            return [[i, s] for i, s in self.logs if i > since]

    # ---------- 状态 ----------
    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def env(self) -> dict:
        now = time.time()
        if self._env_cache and now - self._env_cache[0] < 2:
            return self._env_cache[1]
        e: dict = {"window": False}
        try:
            m = Mirror()
            e.update(window=True, size=[round(m.w), round(m.h)], portrait=m.h > m.w, front=m.is_front())
            try:
                lay = fgo.load_layout(m)
                e.update(calibrated=True, aspect=round(lay.screen_aspect, 3), wide=lay.wide)
            except RuntimeError as err:
                e.update(calibrated=False, calib_error=str(err))
        except MirrorNotFound as err:
            e["window_error"] = str(err)
        have = {p.stem for p in fgo.TPL_DIR.glob("*.png")}
        e["templates"] = [
            {"name": n, "desc": d, "required": n in fgo.REQUIRED, "has": n in have}
            for n, d in fgo.TEMPLATES.items()
        ]
        e["required_ok"] = all(n in have for n in fgo.REQUIRED)
        self._env_cache = (now, e)
        return e

    def status(self, since: int) -> dict:
        bot = self.bot
        return {
            "running": self.running,
            "bot": bot.stats() if bot else None,
            "env": self.env(),
            "logs": self.logs_since(since),
        }

    # ---------- 截图 ----------
    def screen_jpeg(self, fresh: bool) -> bytes:
        bot = self.bot
        if self.running and bot is not None and bot.last_img is not None:
            img = bot.last_img
        elif fresh or self.preview is None:
            with self.shot_lock:
                img = Mirror().screenshot()
        else:
            img = self.preview
        self.preview = img
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes()

    def need_preview(self):
        if self.preview is None:
            with self.shot_lock:
                self.preview = Mirror().screenshot()
        return self.preview

    # ---------- 运行控制 ----------
    def start(self, runs: int, apples: int, dry_run: bool) -> None:
        if self.running:
            raise ApiError("已经在运行了")
        self.stop_event = threading.Event()
        bot = fgo.Bot(runs=max(0, runs), apples=max(0, apples), dry_run=dry_run, stop_event=self.stop_event)
        self.bot = bot

        def target() -> None:
            try:
                bot.run()
            except Exception as e:  # run() 里已经记了日志、发了通知
                bot.status, bot.result = "error", f"出错：{e}"

        self.thread = threading.Thread(target=target, daemon=True, name="fgo-bot")
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def ensure_idle(self) -> None:
        if self.running:
            raise ApiError("脚本运行中，先停止再操作")

    # ---------- 坐标 ----------
    def points(self) -> dict:
        m = Mirror()
        lay = fgo.load_layout(m)
        cfg = fgo.load_config()
        defaults = lay.points(cfg.get("server", "cn"))
        pts = fgo.all_points(lay, cfg)
        overrides = [k for k in cfg.get("positions_override", {}) if not k.startswith("_")]
        return {
            "points": {k: [round(v[0], 4), round(v[1], 4)] for k, v in pts.items()},
            "defaults": {k: [round(v[0], 4), round(v[1], 4)] for k, v in defaults.items()},
            "overrides": overrides,
            "rect": [lay.x0, lay.y0, lay.x1, lay.y1],
            "aspect": round(lay.screen_aspect, 3),
            "wide": lay.wide,
        }

    def calibrate(self, rect, force: bool) -> dict:
        self.ensure_idle()
        img = self.need_preview()
        h, w = img.shape[:2]
        if rect is None:
            rect = detect_game_rect(img)
            if rect is None:
                raise ApiError("没找到游戏画面区域：请在画面明亮的界面（主界面、战斗界面）再试")
        if w < h and not force:
            raise ApiError("当前画面是竖屏。请打开 FGO、等画面转成横屏后再校准")
        fgo.save_calibration(rect, w / h)
        self._env_cache = None
        lay = Layout(*rect, w / h)
        fgo.log(f"校准完成：游戏区 {lay.screen_aspect:.3f}:1，{'宽屏' if lay.wide else '16:9'}布局")
        return self.points()

    def set_override(self, name: str, xy) -> None:
        cfg = fgo.load_config()
        ov = cfg.setdefault("positions_override", {})
        if xy is None:
            ov.pop(name, None)
        else:
            ov[name] = [round(float(xy[0]), 4), round(float(xy[1]), 4)]
        save_config(cfg)

    def resolve_point(self, body: dict) -> tuple[str, tuple[float, float]]:
        if "x" in body and "y" in body:
            return f"({body['x']:.3f}, {body['y']:.3f})", (float(body["x"]), float(body["y"]))
        name = str(body.get("name", ""))
        pts = fgo.all_points(fgo.load_layout(Mirror()), fgo.load_config())
        if name not in pts:
            raise ApiError(f"没有叫 {name} 的点")
        return name, pts[name]

    # ---------- 指令卡识别 ----------
    def cards(self) -> dict:
        import cards as cards_mod
        img = self.need_preview()
        cfg = fgo.load_config()
        lay = fgo.load_layout(Mirror())
        regions = lay.regions(cfg.get("server", "cn"))
        strat = cfg["battle"].get("card_strategy", {})
        vision = fgo.Vision(cfg.get("match_threshold", 0.85))
        parsed = cards_mod.parse_cards(img, regions, vision, strat.get("group_threshold", 0.8))
        on_screen = cards_mod.is_card_screen(parsed) and (not vision.has("card_back") or vision.find(img, "card_back") is not None)
        pick = cards_mod.pick_cards(parsed, 0, strat) if on_screen else None
        return {
            "on_card_screen": on_screen,
            "cards": [{"index": c.index, "color": c.color, "confidence": c.confidence, "affinity": c.affinity,
                       "group": c.group, "support": c.support, "crit": c.crit, "stunned": c.stunned, "scores": c.scores, "label": c.label()} for c in parsed],
            "pick": {"order": pick.order, "need": pick.need, "reason": pick.reason} if pick else None,
            "np": cards_mod.np_ready(img, regions),
            "regions": regions,
        }

    # ---------- 自动选关的关卡种类 ----------
    def quest_kinds(self) -> dict:
        import quest
        return {"kinds": quest.load_kinds(), "levels": {str(k): v for k, v in quest.LEVELS.items()}}

    def save_quest_kind(self, kind_id: str, label: str, rect) -> dict:
        import quest
        if not NAME_RE.match(kind_id):
            raise ApiError("种类代号只能用小写字母、数字和下划线")
        if not label.strip():
            raise ApiError("给这个种类起个名字")
        img = self.need_preview()
        h, w = img.shape[:2]
        x0, y0, x1, y1 = (float(v) for v in rect)
        px0, px1 = sorted((round(max(0, x0) * w), round(min(1, x1) * w)))
        py0, py1 = sorted((round(max(0, y0) * h), round(min(1, y1) * h)))
        if px1 - px0 < 12 or py1 - py0 < 8:
            raise ApiError("框太小了：框住关卡名里固定不变的几个字")
        quest.save_kind(kind_id, label.strip(), img[py0:py1, px0:px1])
        fgo.log(f"已添加关卡种类「{label.strip()}」（{px1 - px0}×{py1 - py0}）")
        return self.quest_kinds()

    # ---------- 助战 ----------
    def supports(self) -> dict:
        import support
        return {"prefs": {k: {**v, "cls_name": support.CLASSES.get(v.get("cls", "all"), "全部"), "ce": (support.DIR / f"ce_{k}.png").exists()}
                          for k, v in support.load_prefs().items()}}

    def support_scan(self) -> dict:
        import support
        self.ensure_idle()
        with self.shot_lock:
            img = self.preview = Mirror().screenshot()
        if not fgo.Vision(0.85).find(img, "support"):
            raise ApiError("手机上现在不是「助战选择」画面。先点进一个关卡，停在选助战的列表")
        found = support.scan(img)
        if not found:
            raise ApiError("没认出助战列表里的从者，滑动一下列表再试")
        return {"rows": found, "cls": support.CLASSES.get(support.selected_tab(img) or "all")}

    def support_add(self, y: float, label: str) -> dict:
        import support
        pid = "s" + format(int(time.time() * 1000), "x")
        p = support.add_pref(self.need_preview(), y, pid, label)
        fgo.log(f"已添加助战「{p['label']}」")
        return {**self.supports(), "id": pid}

    # ---------- 模板 ----------
    def crop(self, name: str, rect) -> None:
        if not NAME_RE.match(name):
            raise ApiError("模板名只能用小写字母、数字和下划线")
        img = self.need_preview()
        h, w = img.shape[:2]
        x0, y0, x1, y1 = (float(v) for v in rect)
        x0, x1 = sorted((max(0, x0), min(1, x1)))
        y0, y1 = sorted((max(0, y0), min(1, y1)))
        px0, py0, px1, py1 = round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)
        if px1 - px0 < 6 or py1 - py0 < 6:
            raise ApiError("框太小了")
        fgo.TPL_DIR.mkdir(exist_ok=True)
        cv2.imwrite(str(fgo.TPL_DIR / f"{name}.png"), img[py0:py1, px0:px1])
        self._env_cache = None
        fgo.log(f"已保存模板 {name}（{px1 - px0}×{py1 - py0}）")

    def delete_template(self, name: str) -> None:
        if not NAME_RE.match(name):
            raise ApiError("模板名不合法")
        p = fgo.TPL_DIR / f"{name}.png"
        if p.exists():
            p.unlink()
            fgo.log(f"已删除模板 {name}")
        self._env_cache = None

    def match(self) -> dict:
        img = self.need_preview()
        v = fgo.Vision(fgo.load_config().get("match_threshold", 0.85))
        out = {}
        for n in v.tpls:
            s, pt = v.score(img, n)
            out[n] = {"score": round(s, 3), "pt": [round(pt[0], 4), round(pt[1], 4)], "ok": s >= v.threshold_of(n)}
        return {"threshold": v.threshold, "scores": out}


def save_config(cfg: dict) -> None:
    text = json.dumps(cfg, ensure_ascii=False, indent=2)
    (fgo.ROOT / "config.json").write_text(text + "\n", encoding="utf-8")


def validate_config(cfg: dict) -> None:
    b = cfg.get("battle")
    if not isinstance(b, dict) or not isinstance(b.get("turns"), list) or not isinstance(b.get("default_turn"), dict):
        raise ApiError("配置格式不对：缺少 battle.turns / battle.default_turn")
    if b.get("plan_by", "wave") not in ("wave", "turn"):
        raise ApiError("plan_by 只能是 wave 或 turn")
    for t in b["turns"] + [b["default_turn"]]:
        for sk in t.get("skills", []):
            if not isinstance(sk, list) or len(sk) < 2:
                raise ApiError(f"技能格式不对：{sk}")
            if len(sk) >= 3 and sk[2] == "swap" and len(sk) < 5:
                raise ApiError(f"换人要写成 [\"M\", 技能, \"swap\", 前排, 后排]：{sk}")
        for n in t.get("np", []):
            if int(n) not in (1, 2, 3):
                raise ApiError(f"宝具卡只能是 1~3：{n}")
        cards = t.get("cards", "auto")
        if cards != "auto":
            for c in cards:
                if int(c) not in (1, 2, 3, 4, 5):
                    raise ApiError(f"指令卡只能是 1~5：{c}")
    if any(v not in ("always", "last", "never") for k, v in b.get("np_rules", {}).items() if not k.startswith("_")):
        raise ApiError("宝具规则只能是 always / last / never")
    prio = b.get("card_strategy", {}).get("priority", [])
    for k in prio:
        if k.upper().lstrip("WR") not in ("B", "A", "Q") or len(k) > 2:
            raise ApiError(f"卡牌优先级写法不对：{k}（例如 WB、A、RQ）")
    q = cfg.get("quest", {})
    if q and (q.get("mode", "daily") not in ("daily", "last", "story") or int(q.get("level", 3)) not in (0, 1, 2, 3, 4, 5)):
        raise ApiError("自动选关设置不对（mode: daily/last/story，level: 0 最低 / 1~5）")
    sp = cfg.get("support", {})
    if sp and (sp.get("fallback", "first") not in ("first", "stop") or not 0 <= int(sp.get("refresh", 2)) <= 20
               or any(not NAME_RE.match(str(p)) for p in sp.get("prefs", []))):
        raise ApiError("选助战设置不对（fallback: first/stop，refresh: 0~20）")
    st = cfg.get("story", {})
    if st and (st.get("choice", "first") not in ("first", "last", "stop") or st.get("forced_party", "auto") not in ("auto", "stop")):
        raise ApiError("剧情设置不对（choice: first/last/stop，forced_party: auto/stop）")
    a = b.get("auto_skills", {})
    if a and a.get("mode", "wave_start") not in ("wave_start", "always", "off"):
        raise ApiError("自动技能 mode 只能是 wave_start / always / off")
    order = cfg.get("apples", {}).get("order", [])
    if any(a not in fgo.APPLES for a in order):
        raise ApiError("苹果只能是 gold / silver / bronze / copper")


# ---------------- HTTP ----------------
class Handler(BaseHTTPRequestHandler):
    ctl: Controller
    allowed_hosts: set[str]

    def log_message(self, *args) -> None:  # 安静
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _guard(self) -> bool:
        if self.headers.get("Host", "") not in self.allowed_hosts:
            self._json({"error": "forbidden host"}, 403)
            return False
        return True

    def do_GET(self) -> None:
        if not self._guard():
            return
        url = urlparse(self.path)
        q = parse_qs(url.query)
        try:
            if url.path in ("/", "/index.html"):
                self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/status":
                self._json(self.ctl.status(int(q.get("since", ["0"])[0])))
            elif url.path == "/api/screen":
                self._send(200, self.ctl.screen_jpeg(q.get("fresh", ["1"])[0] == "1"), "image/jpeg")
            elif url.path == "/api/points":
                self._json(self.ctl.points())
            elif url.path == "/api/config":
                self._json(fgo.load_config())
            elif url.path == "/api/quest_kinds":
                self._json(self.ctl.quest_kinds())
            elif url.path.startswith("/api/quest_kind/") and url.path.endswith(".png"):
                name = url.path[len("/api/quest_kind/"):-4]
                import quest
                p = quest.QUEST_DIR / f"kind_{name}.png"
                if not NAME_RE.match(name) or not p.exists():
                    self._json({"error": "not found"}, 404)
                else:
                    self._send(200, p.read_bytes(), "image/png")
            elif url.path == "/api/support":
                self._json(self.ctl.supports())
            elif url.path == "/api/loot":
                import loot
                self._json(loot.summary(q.get("quest", [""])[0], int(q.get("days", ["0"])[0])))
            elif url.path.startswith(("/api/support/face/", "/api/loot/icon/")) and url.path.endswith(".png"):
                import loot
                import support
                name = url.path.rsplit("/", 1)[1][:-4]
                p = support.DIR / f"face_{name}.png" if "/face/" in url.path else loot.DATA / "icons" / f"{name}.png"
                if not NAME_RE.match(name) or not p.exists():
                    self._json({"error": "not found"}, 404)
                else:
                    self._send(200, p.read_bytes(), "image/png")
            elif url.path.startswith("/api/template/") and url.path.endswith(".png"):
                name = url.path[len("/api/template/"):-4]
                p = fgo.TPL_DIR / f"{name}.png"
                if not NAME_RE.match(name) or not p.exists():
                    self._json({"error": "not found"}, 404)
                else:
                    self._send(200, p.read_bytes(), "image/png")
            else:
                self._json({"error": "not found"}, 404)
        except (ApiError, RuntimeError, MirrorNotFound) as e:
            self._json({"error": str(e)}, 400)

    def do_POST(self) -> None:
        if not self._guard():
            return
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self._json({"error": "需要 JSON"}, 415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json({"error": "JSON 格式不对"}, 400)
            return
        ctl = self.ctl
        path = urlparse(self.path).path
        try:
            if path == "/api/start":
                ctl.start(int(body.get("runs", 0)), int(body.get("apples", 0)), bool(body.get("dry_run")))
                self._json({"ok": True})
            elif path == "/api/stop":
                ctl.stop()
                self._json({"ok": True})
            elif path == "/api/config":
                validate_config(body)
                save_config(body)
                fgo.log("已保存配置" + ("（下一局开始前生效需要重新开始运行）" if ctl.running else ""))
                self._json({"ok": True})
            elif path == "/api/calibrate":
                self._json(ctl.calibrate(body.get("rect"), bool(body.get("force"))))
            elif path == "/api/override":
                ctl.set_override(str(body["name"]), None if body.get("reset") else (body["x"], body["y"]))
                self._json(ctl.points())
            elif path == "/api/tap":
                ctl.ensure_idle()
                name, (x, y) = ctl.resolve_point(body)
                Mirror().tap(x, y, jitter=0)
                fgo.log(f"测试点击 {name}")
                self._json({"ok": True})
            elif path == "/api/hover":
                ctl.ensure_idle()
                name, (x, y) = ctl.resolve_point(body)
                Mirror().hover(x, y)
                self._json({"ok": True})
            elif path == "/api/template/crop":
                ctl.crop(str(body.get("name", "")), body["rect"])
                self._json({"ok": True})
            elif path == "/api/template/delete":
                ctl.delete_template(str(body.get("name", "")))
                self._json({"ok": True})
            elif path == "/api/quest_kind/save":
                self._json(ctl.save_quest_kind(str(body.get("id", "")), str(body.get("label", "")), body["rect"]))
            elif path == "/api/quest_kind/delete":
                import quest
                name = str(body.get("id", ""))
                if not NAME_RE.match(name):
                    raise ApiError("种类代号不合法")
                quest.delete_kind(name)
                self._json(ctl.quest_kinds())
            elif path == "/api/support/scan":
                self._json(ctl.support_scan())
            elif path == "/api/support/add":
                self._json(ctl.support_add(float(body["y"]), str(body.get("label", ""))))
            elif path in ("/api/support/delete", "/api/support/rename"):
                import support
                pid = str(body.get("id", ""))
                if not NAME_RE.match(pid):
                    raise ApiError("助战代号不合法")
                support.delete_pref(pid) if path.endswith("delete") else support.rename_pref(pid, str(body.get("label", "")))
                self._json(ctl.supports())
            elif path == "/api/loot/rename":
                import loot
                for iid in body.get("ids", []):
                    loot.rename(str(iid), str(body.get("name", "")))
                self._json({"ok": True})
            elif path == "/api/cards":
                self._json(ctl.cards())
            elif path == "/api/match":
                self._json(ctl.match())
            else:
                self._json({"error": "not found"}, 404)
        except (ApiError, RuntimeError, MirrorNotFound, KeyError, ValueError, TypeError) as e:
            self._json({"error": str(e)}, 400)


def serve(port: int = 8765, open_browser: bool = True) -> None:
    ctl = Controller()
    Handler.ctl = ctl
    import numpy as np
    import ocr
    threading.Thread(target=lambda: ocr.read(np.full((40, 120, 3), 255, np.uint8)), daemon=True).start()  # 文字识别第一次加载要十几秒，先热身
    Handler.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    fgo.log(f"网页控制台：{url}（Ctrl+C 退出）")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctl.stop()
        httpd.server_close()
        print()
