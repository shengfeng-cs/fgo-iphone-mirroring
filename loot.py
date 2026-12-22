"""掉落统计：结算的「获得的战利品」画面 → 认图标、读数量，记到 data/loot.jsonl。

没见过的物品自动存一张图标到 data/icons/，默认叫「未命名 N」，网页「统计」页可以改名；同名的会合并统计。
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
X0, DX, Y0, DY, W, H, COLS, ROWS = 234, 103.9, 116, 107, 88, 96, 7, 3
_lock = threading.Lock()


def _paths() -> tuple[Path, Path, Path]:
    return DATA / "loot.jsonl", DATA / "icons", DATA / "icons.json"


def names() -> dict[str, str]:
    p = _paths()[2]
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def rename(iid: str, name: str) -> None:
    with _lock:
        n = names()
        if iid not in n:
            raise ValueError("没有这个物品")
        n[iid] = name.strip() or n[iid]
        _paths()[2].write_text(json.dumps(n, ensure_ascii=False, indent=2), encoding="utf-8")


def cells(img: np.ndarray) -> list[np.ndarray]:
    """有物品的格子。空格子几乎全黑。"""
    out = []
    for r in range(ROWS):
        for c in range(COLS):
            x, y = round(X0 + DX * c), Y0 + DY * r
            cell = img[y:y + H, x:x + W]
            if cell.shape[:2] == (H, W) and cell.max(axis=2).mean() > 60:
                out.append(cell)
    return out


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """两个图标像不像：整体（不看下面的数量 / 星数）和左上角职阶标都要像。"""
    def m(x, y, p):
        s = np.nan_to_num(cv2.matchTemplate(cv2.copyMakeBorder(x, p, p, p, p, cv2.BORDER_REPLICATE), y, cv2.TM_CCOEFF_NORMED))
        return float(s.max())
    return min(m(a[4:66, 4:84], b[4:66, 4:84], 2), m(a[2:28, 2:28], b[2:28, 2:28], 2))


SAME = 0.8  # 实测：同一种 ≥0.94，不同种 ≤0.47


def _identify(cell: np.ndarray, lib: dict[str, np.ndarray], nm: dict[str, str]) -> str:
    best = max(((similarity(cell, v), k) for k, v in lib.items()), default=(0.0, ""))
    if best[0] >= SAME:
        return best[1]
    iid = f"i{int(time.time() * 1000):x}{len(lib)}"
    icons = _paths()[1]
    icons.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(icons / f"{iid}.png"), cell)
    lib[iid] = cell
    nm[iid] = f"未命名 {len(nm) + 1}"
    return iid


def _count(cell: np.ndarray) -> int | None:
    """图标右下角的数量（+2,900 / ×3）；没有数字返回 None。"""
    import ocr
    for text, _, _ in ocr.read(cell[62:92], 4):
        m = re.search(r"[+xX×*]\s*([\d,.]+)", text)
        if m and re.sub(r"\D", "", m[1]):
            return int(re.sub(r"\D", "", m[1]))
    return None


def total_qp(img: np.ndarray) -> int | None:
    import ocr
    for text, _, _ in ocr.read(img[425:463, 400:600]):
        d = re.sub(r"\D", "", text)
        if d:
            return int(d)
    return None


def record(img: np.ndarray, quest: str, seconds: float) -> dict:
    """认出这一局的掉落并追加到记录里。"""
    with _lock:
        nm = names()
        icons = _paths()[1]
        lib = {k: im for k in nm if (im := cv2.imread(str(icons / f"{k}.png"))) is not None}
        before = len(nm)
        items: Counter = Counter()
        qp = total_qp(img)
        for cell in cells(img):
            n = _count(cell)
            if n and n >= 100:  # 量子（QP）格子：合计那一行已经算了
                qp = qp if qp is not None else n
                continue
            items[_identify(cell, lib, nm)] += n or 1
        DATA.mkdir(exist_ok=True)
        if len(nm) != before:
            _paths()[2].write_text(json.dumps(nm, ensure_ascii=False, indent=2), encoding="utf-8")
        rec = {"time": round(time.time()), "quest": quest, "seconds": round(seconds), "qp": qp or 0, "items": dict(items)}
        with _paths()[0].open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        rec["text"] = "、".join(f"{k}×{v}" for k, v in _by_name(items, nm).items())
        return rec


def _by_name(items: dict, nm: dict) -> dict[str, int]:
    out: Counter = Counter()
    for k, v in items.items():
        out[nm.get(k, k)] += v
    return dict(out.most_common())


def records() -> list[dict]:
    p = _paths()[0]
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def summary(quest: str = "", days: int = 0) -> dict:
    """按关卡 / 最近几天汇总：每种物品的总数和每局平均。"""
    al = records()
    rs = [r for r in al if (not quest or r["quest"] == quest) and (not days or r["time"] >= time.time() - days * 86400)]
    nm = names()
    total: Counter = Counter()
    icon: dict[str, str] = {}
    for r in rs:
        for k, v in r["items"].items():
            total[nm.get(k, k)] += v
            icon.setdefault(nm.get(k, k), k)
    n = len(rs)
    return {
        "runs": n, "qp": sum(r["qp"] for r in rs), "seconds": sum(r["seconds"] for r in rs),
        "items": [{"name": k, "icon": icon[k], "ids": [i for i, x in nm.items() if x == k], "count": v, "avg": round(v / n, 2)} for k, v in total.most_common()],
        "quests": sorted({r["quest"] for r in al}),
        "recent": [{**r, "items": _by_name(r["items"], nm)} for r in rs[-20:][::-1]],
    }
