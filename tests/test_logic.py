"""回归测试：用真实截图核对识别和流程，不碰手机。运行：./fgo test"""
import copy, json, sys, tempfile, types, unittest
from pathlib import Path
from unittest import mock
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2, numpy as np
import cards as cm, fgo, loot, mirror, quest, skills, story, support
from layout import Layout

LAY = Layout(0.00833, 0.08126, 0.99167, 0.98342, 1.99005)
R = LAY.regions(); V = fgo.Vision(0.85); CFG = json.loads((ROOT / "config.example.json").read_text(encoding="utf-8"))  # 不受自己的设置影响
STRAT = {"priority": cm.DEFAULT_PRIORITY, "chains": cm.DEFAULT_CHAINS, "first_card": "auto"}
_cache = {}
def shot(n):
    if n not in _cache:
        _cache[n] = cv2.imread(str(ROOT / "tests" / "shots" / f"{n}.png")); assert _cache[n] is not None, n
    return _cache[n]

class FakeMirror:
    """按顺序回放画面；frames 用完后停在最后一张。记录每一次点击。"""
    landscape, x, y, w, h = True, 0, 0, 813, 413
    def __init__(self): self.frames, self.taps, self.i = [], [], 0
    def canon_aspect(self): return 1.99005
    def screenshot(self):
        f = self.frames[min(self.i, len(self.frames) - 1)]; self.i += 1
        return shot(f) if isinstance(f, str) else f
    def tap(self, fx, fy, dry=False, jitter=0): self.taps.append((round(fx * 1200), round(fy * 603)))

def make_bot(frames, runs=0, apples=0, **cfg):
    c = copy.deepcopy(CFG); c.update(quest={"auto": False}, positions_override={}, **cfg); c["battle"]["debug_cards"] = False
    m = FakeMirror(); m.frames = frames
    with mock.patch.object(fgo, "load_config", lambda: c), mock.patch.object(fgo, "Mirror", lambda: m), \
         mock.patch.object(fgo, "load_layout", lambda *_: LAY), mock.patch.object(fgo, "log", lambda *_: None):
        b = fgo.Bot(runs=runs, apples=apples)
    b.sleep = lambda s: None
    return b, m

class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        for p in (mock.patch.object(fgo, "log", lambda *_: None), mock.patch.object(fgo, "SHOT_DIR", Path(self.tmp.name)), mock.patch.object(loot, "DATA", Path(self.tmp.name) / "data"), mock.patch.object(mirror, "drag", lambda *a, **k: None)):
            p.start(); self.addCleanup(p.stop)

class Screens(Base):
    def test_each_screen(self):
        want = {"command_w1": "attack", "command_used": "attack", "command_old": "attack", "cards_np13": None, "cards_plain": None, "detail": "detail_close",
                "support": "support", "story": "story_skip", "story_dialog": "story_skip_confirm", "friend": "friend_request", "quest_confirm": "quest_start_confirm",
                "popup": "popup_close", "menu": "menu", "map": "menu", "node": "menu", "gate": "menu", "daily1": "menu", "ap_top": "ap_low", "ap_bottom": "ap_low",
                "result1": "result_tap", "result2": "result_tap", "anim_w3": None, "anim_w2": None, "black": None, "skill_dialog": "skill_confirm", "sup_c0": "support", "party": "start_quest", "loot1": "next", "choice2": "story_skip"}
        for n, w in want.items():
            with self.subTest(n): self.assertEqual(next((x for x in fgo.SCREEN_ORDER if V.find(shot(n), x)), None), w)
    def test_window_resize_keeps_canvas(self):
        m = mirror.Mirror.__new__(mirror.Mirror); m.x = m.y = 0
        for w, h in ((915, 460), (902, 454), (813, 413)):
            m.w, m.h = w, h; self.assertEqual(m.to_canon(np.zeros((h * 2, w * 2, 3), np.uint8)).shape, (603, 1200, 3))
            for f in ((.1, .2), (.9, .95)): np.testing.assert_allclose(m.screen_to_frac(*m.frac_to_screen(*f)), f)

    def test_never_taps_home_gesture_area(self):
        m = mirror.Mirror.__new__(mirror.Mirror); m.x = m.y = 0; m.w, m.h = 813, 413; m.refresh = lambda: None; got = []; real = m.frac_to_screen
        m.frac_to_screen = lambda x, y: got.append(y) or real(x, y)
        with mock.patch.object(mirror, "check_abort", lambda: None), mock.patch("builtins.print"): m.tap(.5, .97, dry=True)
        self.assertLessEqual(got[0] * 603, 545.01)

class Cards(Base):
    def parse(self, n): return cm.parse_cards(shot(n), R, V)
    def test_colors(self):
        for n, c in {"cards_plain": "BAAQA", "cards_np13": "BQAAQ", "stun345": "AAABA", "stun345b": "BAABA", "stun2": "AQBAB", "np23": "BAAAQ",
                     "lab_144357": "BBAAQ", "lab_144420": "AABAQ", "lab_144440": "BQABA", "lab_144455": "BBAQQ", "lab_144523": "BABAB", "lab_144541": "QQAQB", "lab_144601": "BQAAA", "lab_230953": "BAAQB", "lab_231102": "BABQB", "lab_235127": "BAAQA", "lab_234418": "AAAQA"}.items():
            with self.subTest(n): self.assertEqual("".join(x.color or "?" for x in self.parse(n)), c)
    def test_stunned(self):
        for n, s in {"stun345": [3, 4, 5], "stun345b": [3, 4, 5], "stun2": [2], "np23": [], "cards_plain": [], "cards_np13": []}.items():
            with self.subTest(n): self.assertEqual([x.index for x in self.parse(n) if x.stunned], s)
    def test_never_pick_stunned_if_avoidable(self):
        self.assertEqual(cm.pick_cards(self.parse("stun2"), 0, STRAT).order[-1], 2)
        self.assertEqual(set(cm.pick_cards(self.parse("stun345b"), 1, STRAT, ["B"]).order[:2]), {1, 2})
        self.assertEqual(set(cm.pick_cards(self.parse("stun345"), 0, STRAT).order[:2]), {1, 2})
    def test_np(self):
        for n, w in {"cards_plain": [None] * 3, "cards_np13": ["A", None, "A"]}.items():
            with self.subTest(n): self.assertEqual(cm.np_ready(shot(n), R), w)
        for n, w in (("lab_144357", ()), ("lab_144420", (2,)), ("lab_144440", (2,)), ("lab_144455", (2,)), ("lab_144523", (1,)), ("lab_144541", (1,)), ("lab_144601", (1,)), ("lab_234418", ())):  # 被增益图标 / 粉色头发挡住边框
            with self.subTest(n): self.assertEqual(tuple(i + 1 for i, c in enumerate(cm.np_ready(shot(n), R)) if c), w)
        for n, i, w in (("lab_144420", 1, "B"), ("lab_144523", 0, "B"), ("lab_144541", 0, "B"), ("np23", 1, "B"), ("np23", 2, "A"), ("stun345b", 1, "B"), ("stun2", 1, "B"), ("cards_np13", 0, "A"), ("cards_np13", 2, "A")):  # 调试图上有标注线，只核对颜色
            with self.subTest(f"{n}-{i}"): self.assertEqual(cm.np_color(shot(n), R["np_splash"][i]), w)
    def test_support_split(self):
        c = self.parse("cards_np13"); self.assertTrue(c[3].support); self.assertNotEqual(c[2].group, c[3].group); self.assertEqual(c[1].group, c[2].group)
    def test_chain(self):
        p = cm.pick_cards(self.parse("cards_plain"), 0, STRAT); self.assertEqual((set(p.order[:3]), p.chain, p.brave), ({1, 3, 4}, "mighty", True))
        self.assertEqual(p.order[2], 1)  # Mighty 连携首卡加成全员都有：红卡放最后倍率最高
    def test_crit(self):
        want = {"lab_144357": [10, 60, 70, 60, 40], "lab_144420": [70, 50, 70, 100, 30], "lab_144440": [70, 100, 20, 30, 100], "lab_144455": [20, 0, 0, 10, 10], "lab_144523": [20, 40, 20, 30, 20], "lab_144541": [20, 0, 0, 10, 0],
                "lab_144601": [20, 40, 70, 30, 20], "lab_230953": [40, 10, 40, 10, 10], "np23": [20, 20, 30, 20, 10], "stun345b": [60, 30, 40, 60, 30], "stun2": [20, 90, 80, 60, 10], "lab_235127": [20, 40, 60, 20, 0], "lab_234418": [10, 30, 40, 40, 30], "stun345": [0] * 5, "cards_plain": [0] * 5, "cards_np13": [0, 40, 0, 30, 20]}
        for n, w in want.items():
            with self.subTest(n): self.assertEqual([c.crit for c in self.parse(n)], w)
    def test_np_owner(self):
        for n, slot, idx in (("cards_np13", 1, 4), ("cards_np13", 3, 2), ("np23", 2, 1), ("np23", 3, None), ("lab_144420", 2, 3), ("lab_144440", 2, 3), ("lab_144455", 2, None), ("lab_144523", 1, 1), ("lab_144541", 1, 1), ("lab_144601", 1, None), ("stun345b", 2, 1), ("stun2", 2, 1), ("lab_230953", 2, 3)):
            with self.subTest(f"{n}-{slot}"):
                c = self.parse(n); self.assertEqual(cm.np_owner(shot(n), R, c, slot, V), c[idx - 1].group if idx else 0)
    def test_crit_changes_pick(self):
        mk = lambda s: [cm.Card(i + 1, k, 0.9, a, g, crit=r) for i, (k, a, g, r) in enumerate(s)]
        c = mk([("B", "", 1, 0), ("B", "", 2, 100), ("A", "", 1, 0), ("A", "", 3, 100), ("Q", "", 2, 0)])
        self.assertEqual(set(cm.pick_cards(c, 1, STRAT, [None]).order[:2]), {2, 4}); self.assertNotEqual(set(cm.pick_cards(c, 1, dict(STRAT, use_crit=False), [None]).order[:2]), {2, 4})
    def test_np_brave(self):
        c = self.parse("lab_144420"); g = cm.np_owner(shot("lab_144420"), R, c, 2, V); p = cm.pick_cards(c, 1, STRAT, ["B"], [g])
        self.assertEqual((set(p.order[:2]), p.chain, p.brave), ({4, 5}, "mighty", True)); self.assertFalse(cm.pick_cards(c, 1, STRAT, ["B"], [0]).brave)

class Waves(Base):
    def test_read_absolute(self):
        for n, w in {"command_w1": 1, "command_used": 1, "command_old": 1, "anim_w2": 2, "anim_w3": 3, "cards_np13": 3, "cards_plain": 1}.items():
            with self.subTest(n): self.assertEqual(cm.StageTracker(R["stage"][0]).read(shot(n)), w)
    def test_total(self):
        for n, w in {"command_w1": 3, "command_old": 3, "cards_np13": 3, "anim_w2": 3, "anim_w3": 3, "cards_plain": 3, "stun2": 2, "lab_235127": 2}.items():
            with self.subTest(n): self.assertEqual(cm.StageTracker(R["stage"][0]).read_total(shot(n)), w)
    def test_takeover_mid_battle(self):
        t = cm.StageTracker(R["stage"][0]); self.assertTrue(t.update(shot("cards_np13"))); self.assertEqual(t.wave, 3); self.assertFalse(t.update(shot("anim_w3")))

class Skills(Base):
    def test_cooldown_and_target(self):
        self.assertEqual([k for k in R["skill_cd"] if skills.on_cooldown(shot("command_used"), R, k, V)], ["13"])
        self.assertEqual([k for k in R["skill_cd"] if skills.on_cooldown(shot("command_w1"), R, k, V)], [])
        self.assertEqual(skills.pick_target(shot("command_w1"), R, V, "auto"), 2)

class Quest(Base):
    def nav(self, **q): return quest.QuestNavigator(types.SimpleNamespace(cfg={"quest": q}))
    def test_levels(self):
        for n, kind, rows in (("daily1", "ember", {1: 151, 2: 293, 3: 434}), ("daily2", "ember", {3: 154, 4: 295, 5: 437}), ("daily3", "training", {1: 295, 2: 436}), ("daily4", "training", {2: 154, 3: 295, 4: 437})):
            for lv in range(1, 6):
                with self.subTest(f"{n}-{kind}-{lv}"):
                    pt = self.nav(mode="daily", kind=kind, level=lv).find_target(shot(n))
                    if lv in rows: self.assertAlmostEqual(pt[1], rows[lv] + 40, delta=8)
                    else: self.assertIsNone(pt)
    def test_route(self):
        q = self.nav(); self.assertTrue(q.find(shot("menu"), "nav_chaldea_gate")); self.assertTrue(q.find(shot("gate_daily"), "nav_daily")); self.assertTrue(q.find(shot("map"), "nav_home")); self.assertIsNone(q.find(shot("menu"), "nav_home"))
    def test_story_marker(self):
        q = self.nav()
        for n in ("menu", "map", "node"): self.assertIsNotNone(q.find_story_next(shot(n)), n)
        for n in ("daily1", "gate", "support", "command_w1", "cards_np13", "ap_top"): self.assertIsNone(q.find_story_next(shot(n)), n)
    def test_daily_from_story_map_goes_home_first(self):
        b, m = make_bot(["map", "menu", "gate_daily", "daily1"]); b.cfg["quest"] = {"auto": True, "mode": "daily", "kind": "ember", "level": 2}
        self.assertTrue(b.navigator.navigate()); self.assertAlmostEqual(m.taps[0][0], 141, delta=3); self.assertAlmostEqual(m.taps[-1][1], 333, delta=8); self.assertEqual(len(m.taps), 4)

class Flow(Base):
    def test_defeat_stops_without_any_tap(self):
        img = shot("anim_w3").copy(); t = V.tpls["defeat"]; img[150:150 + t.shape[0], 570:570 + t.shape[1]] = t
        b, m = make_bot([img])
        with self.assertRaisesRegex(fgo.Stop, "战败"): b.step()
        self.assertEqual(m.taps, [])
    def test_safe_tap_never_hits_a_resource(self):
        x, y = (round(LAY.points()["safe_tap"][0] * 1200), round(LAY.points()["safe_tap"][1] * 603))
        self.assertLess(y, 137, "行动力列表从 y=137 开始"); self.assertLess(y, 253, "FGA 续关区域从 y=253 开始"); self.assertTrue(700 < x < 860)
    def test_ap_low_without_apples_closes(self):
        b, m = make_bot(["ap_top"], apples=0)
        with self.assertRaisesRegex(fgo.Stop, "AP 不足"): b.step()
        self.assertEqual(m.taps, [(600, 517)])
    def test_apple_picks_named_row_and_needs_confirm(self):
        b, m = make_bot(["ap_top", "story_dialog"], apples=1); b.on_ap_low(); b2, m2 = make_bot(["ap_top"], apples=1)
        self.assertTrue(247 < m.taps[0][1] < 346); self.assertEqual(m.taps[1], (740, 472)); self.assertEqual(b.apples, 1)
        with self.assertRaisesRegex(fgo.Stop, "没认出确认框"): b2.on_ap_low()
        self.assertEqual((len(m2.taps), b2.apples), (1, 0))
    def test_apple_stock(self):
        b, _ = make_bot(["menu"]); got = {(s, k): b.find_apple(shot(s), k) for s in ("ap_top", "ap_bottom") for k in fgo.APPLES}
        self.assertTrue(got["ap_top", "gold"][1] and got["ap_top", "silver"][1] and got["ap_bottom", "copper"][1]); self.assertFalse(got["ap_bottom", "bronze"][1]); self.assertIsNone(got["ap_bottom", "gold"]); self.assertIsNone(got["ap_top", "copper"])
    def test_stuck_on_same_screen(self):
        b, m = make_bot(["story"])
        with self.assertRaisesRegex(fgo.Stop, "没变化"):
            for _ in range(20): b.step()
        self.assertEqual(len(m.taps), fgo.MAX_SAME)
    def test_portrait_never_taps_home_screen(self):
        b, m = make_bot([np.full((2640, 1200, 3), 120, np.uint8)])
        for _ in range(3): b.step()
        self.assertEqual(m.taps, []); b.portrait_since -= 100
        with self.assertRaisesRegex(fgo.Stop, "竖屏"): b.step()
    def test_counting(self):
        b, m = make_bot(["black"], runs=2); b.count_quest(); b.count_quest(); self.assertEqual((b.runs, b.completed), (1, 0))
        b.finish_quest(); b.finish_quest(); self.assertEqual((b.runs, b.completed, len(b.run_times)), (1, 1, 1))
        b.count_quest()
        with self.assertRaisesRegex(fgo.Stop, "主界面"): b.on_menu()   # 没看到「下一步」就回了主界面，也要算打完
        self.assertEqual((b.runs, b.completed), (2, 2))
    def test_np_rules(self):
        for rule, wave, total, ok in (("always", 1, 3, True), ("never", 3, 3, False), ("last", 1, 3, False), ("last", 3, 3, True), ("last", 1, 0, True)):
            with self.subTest(f"{rule}-{wave}/{total}"):
                b, _ = make_bot(["black"]); b.battle["np_rules"] = {"2": rule}; b.stage.wave, b.stage.total = wave, total; self.assertEqual(b.np_allowed(2), ok)
    def test_np_held_back_is_not_tapped(self):
        y = round(LAY.points()["np1"][1] * 603)
        for rules, want in (({}, 2), ({"3": "never"}, 1), ({"1": "never", "3": "never"}, 0)):
            with self.subTest(str(rules)):
                b, m = make_bot(["black"]); b.battle["np_rules"] = rules; b.stage.wave = 3; b.select_cards({"np": [1, 2, 3], "cards": "auto"}, shot("cards_np13"))
                self.assertEqual(sum(t[1] == y for t in m.taps), want); self.assertEqual(len(m.taps), 3)
    def test_new_quest_forgets_empty_slots(self):
        b, _ = make_bot(["black"]); b.empty_slots.add("13"); b.count_quest(); self.assertEqual(b.empty_slots, set())
    def test_idle_ignores_dialogs(self):
        b, m = make_bot(["skill_dialog", "skill_target", "command_used"]); self.assertIsNotNone(b.wait_idle(5)); self.assertEqual(m.i, 3)
    def test_plan_skill_on_cooldown_is_skipped(self):
        b, m = make_bot(["command_used"]); b.use_skill([1, 3, 2]); self.assertEqual(m.taps, [])

class Support(Base):
    """助战库用临时目录，不碰真的偏好。"""
    def setUp(self):
        super().setUp(); d = Path(self.tmp.name) / "support"; d.mkdir()
        for f in support.DIR.glob("*.png"):
            if not f.stem.startswith(("name_", "ce_", "face_")): (d / f.name).write_bytes(f.read_bytes())
        for p in (mock.patch.object(support, "DIR", d), mock.patch.object(support, "PREFS", d / "prefs.json")): p.start(); self.addCleanup(p.stop)
        support.add_pref(shot("sup_p0"), 272, "eli", "伊丽莎白"); support.add_pref(shot("sup_c1"), 450, "cu", "库丘林"); support.add_pref(shot("sup_c0"), 573, "merlin", "梅林")
    def test_rows_and_tabs(self):
        for n, r, c in (("sup_p0", 3, "lancer"), ("sup_p1", 2, "lancer"), ("sup_p2", 2, "lancer"), ("sup_c0", 3, "caster"), ("sup_c3", 3, "caster"), ("sup_tab_extra", 3, "extra")):
            with self.subTest(n): self.assertEqual((len(support.rows(shot(n))), support.selected_tab(shot(n))), (r, c))
        self.assertEqual([support.at_edge(shot(n), b) for n, b in (("sup_p0", False), ("sup_p0", True), ("sup_p2", False), ("sup_p2", True))], [True, False, False, True])
    def test_find_only_the_right_one(self):
        want = {("sup_p0", "eli"), ("sup_c1", "cu"), ("sup_c2", "cu"), ("sup_c0", "merlin"), ("sup_c1", "merlin")}
        for n in ("sup_p0", "sup_p1", "sup_p2", "sup_c0", "sup_c1", "sup_c2", "sup_c3"):
            for k in ("eli", "cu", "merlin"):
                if (n, k) == ("sup_c2", "cu"): continue  # 这一页库丘林只露出半行，认不认都行
                with self.subTest(f"{n}-{k}"): self.assertEqual(support.find_pref(shot(n), k) is not None, (n, k) in want)
    def test_same_ce(self):  # 同一页两个 C 呆，礼装不同
        support.add_pref(shot("sup_c3"), 386, "cas", "C呆"); self.assertEqual(support.find_pref(shot("sup_c3"), "cas", True), 386); self.assertIsNotNone(support.find_pref(shot("sup_c0"), "cas")); self.assertIsNone(support.find_pref(shot("sup_c0"), "cas", True))
        self.assertEqual(support.find_pref(shot("sup_c0"), "merlin", True), 573)  # 礼装没截到的只按名字找
    def test_scroll_then_pick(self):
        b, m = make_bot(["sup_c0", "sup_c0", "sup_c1"], support={"prefs": ["cu"]}); self.assertTrue(b.supporter.choose()); self.assertEqual(m.taps, [(520, 450)])
    def test_priority_beats_list_order(self):
        b, m = make_bot(["sup_c0", "sup_c0", "sup_c1"], support={"prefs": ["cu", "merlin"]}); b.supporter.choose(); self.assertEqual(m.taps[-1][1], 450)
    def test_fallbacks(self):
        b, _ = make_bot(["sup_p2"], support={"prefs": ["eli"], "refresh": 0, "fallback": "stop"})
        with self.assertRaisesRegex(fgo.Stop, "没找到想要的助战"): b.on_support(shot("sup_p2"))
        b, m = make_bot(["sup_p0", "black"], support={"prefs": []}); b.on_support(shot("sup_p0")); self.assertEqual(len(m.taps), 1)
    def test_refresh_dialogs(self):
        b, m = make_bot(["sup_refresh_dialog"]); self.assertTrue(b.supporter._refresh()); self.assertEqual(m.taps[-1], support.REFRESH_YES)
        b, m = make_bot(["sup_refresh_again"]); self.assertFalse(b.supporter._refresh()); self.assertEqual(m.taps[-1], support.REFRESH_CLOSE)

class Story(Base):
    def test_choices(self):
        for n in ("choice2", "choice2b"): self.assertEqual([round(y) for _, y in story.find_choices(shot(n))], [208, 302], n)
        for f in (ROOT / "tests" / "shots").glob("*.png"):
            if not f.stem.startswith("choice"): self.assertEqual(story.find_choices(shot(f.stem)), [], f.stem)
    def test_skip_first_then_choose(self):
        b, m = make_bot(["choice2"]); [b.step() for _ in range(3)]
        self.assertTrue(all(t[1] < 110 for t in m.taps[:2])); self.assertEqual(m.taps[2], (600, 208))  # 「跳过」点了两次没反应 → 选选项
        b, m = make_bot(["choice2"], story={"skip": False, "choice": "last"}); b.step(); self.assertEqual(m.taps, [(600, 302)])
        b, m = make_bot(["choice2"], story={"skip": False, "choice": "stop"})
        with self.assertRaisesRegex(fgo.Stop, "等你来选"): b.step()
    def test_no_skip_button(self):
        img = shot("choice2").copy(); img[50:110, 960:1085] = 0; b, m = make_bot([img]); b.step(); self.assertEqual(m.taps, [(600, 208)])
    def test_restricted_party(self):  # *_synth 是把参考项目的标签贴到真实编队页上合成的
        self.assertEqual(story.restricted_empty(shot("party")), []); self.assertEqual(story.restricted_empty(shot("party_restricted_synth")), [5, 6])
        b, m = make_bot(["auto_party", "party_decide_synth"]); b.on_party(shot("party_restricted_synth"), (.88, .88)); self.assertEqual(m.taps[:2], [story.AUTO_BTN, story.AUTO_YES]); self.assertEqual(len(m.taps), 3)
        with self.assertRaisesRegex(fgo.Stop, "手动编队"): b.on_party(shot("party_restricted_synth"), (.88, .88))
        b, m = make_bot(["party"], story={"forced_party": "stop"})
        with self.assertRaisesRegex(fgo.Stop, "手动编队"): b.on_party(shot("party_restricted_synth"), (.88, .88))
        self.assertEqual(m.taps, [])
    def test_normal_party_is_left_alone(self):
        b, m = make_bot(["black"]); b.on_party(shot("party"), (.885, .884)); self.assertEqual((len(m.taps), b.runs), (1, 1))
    def test_no_false_special_buttons(self):
        for f in (ROOT / "tests" / "shots").glob("*.png"):
            i = shot(f.stem)
            if i.shape[:2] == (603, 1200):
                with self.subTest(f.stem): self.assertEqual((story.start_button(i), story.has_guest(i), story.decide_button(i) is not None), (None, False, f.stem == "party_decide_synth"))
    def test_guest_list(self): self.assertTrue(story.has_guest(shot("support")))

class Loot(Base):
    def test_record(self):
        with mock.patch.object(loot, "_count", lambda c: None), mock.patch.object(loot, "total_qp", lambda i: 2900):
            for _ in range(2): r = loot.record(shot("loot1"), "测试", 100)
        self.assertEqual(sorted(r["items"].values()), [1, 1, 1, 2, 2, 3]); s = loot.summary(); self.assertEqual((s["runs"], s["qp"], len(loot.names())), (2, 5800, 6))
        a, b = list(loot.names())[:2]; loot.rename(a, "同名"); loot.rename(b, "同名"); self.assertEqual(len(loot.summary()["items"]), 5)
    def test_ocr_numbers(self):
        import ocr
        if not ocr._load(): self.skipTest("没有系统文字识别")
        self.assertEqual(loot.total_qp(shot("loot1")), 2900); self.assertEqual([loot._count(c) for c in loot.cells(shot("loot1"))], [2900] + [None] * 9)
    def test_recorded_once_per_quest(self):
        b, m = make_bot(["loot1"]); n = []; b.record_loot = lambda i: n.append(1); b.count_quest(); b.step(); b.step(); self.assertEqual((len(n), b.completed), (1, 1))

if __name__ == "__main__": unittest.main(verbosity=1)
