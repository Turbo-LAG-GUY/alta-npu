#!/usr/bin/env python3
"""test_autotune.py (2026-12-02): Auto generation settings (kinds, room, learning, loop cut) and the window
preferences (file, time-of-day theme), plus the agent's use of them against a fake engine (no model, no NPU).
Run: python3 -m unittest chat/test_autotune.py"""
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import autotune as T  # noqa: E402

TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")


class Kinds(unittest.TestCase):
    def test_classify(self):
        c = T.classify
        self.assertEqual(c("hi", False, A.SMALLTALK.match("hi")), "smalltalk")
        self.assertEqual(c("thanks", True, A.SMALLTALK.match("thanks")), "grounded")   # sources win over "thanks"
        q = "make this more formal: gonna be late"
        self.assertEqual(c(q, False, None, A.TRANSFORM.match(q)), "transform")
        self.assertEqual(c("write a short poem about the NPU", False), "creative")
        self.assertEqual(c("what is a poem?", False), "chat")                  # names a poem, doesn't ask for one
        self.assertEqual(c("write a python function that reverses a list", False), "code")
        self.assertEqual(c("what does JB_HEAD8 do?", True), "grounded")
        self.assertEqual(c("what is the capital of France?", False), "chat")

    def test_pick_room_and_length_words(self):
        tu = T.Tuner("1p7b")
        kind, s, why = tu.pick("what does JB_HEAD8 do?", True, room=300)
        self.assertEqual(kind, "grounded")
        self.assertEqual(s["rep_pen"], 1.0)              # no penalty on the notes' own words
        self.assertLessEqual(s["temp"], 0.3)
        self.assertEqual(s["max_new"], 300)              # the context room, not a small cap
        _k, s, why = tu.pick("briefly, what is an NPU?", False, room=2000)
        self.assertEqual(s["max_new"], T.BASE["chat"]["max_new"] // 2)
        self.assertIn("brief", why)
        _k, s, _w = tu.pick("explain step by step how the NPU runs a prompt", False, room=2000)
        self.assertEqual(s["max_new"], int(T.BASE["chat"]["max_new"] * 1.5))
        _k, s, _w = tu.pick("hi", False, room=5, smalltalk=True)
        self.assertEqual(s["max_new"], 16)               # never below 16 (the agent clamps to the room itself)

    def test_model_adjustment(self):
        _k, big, _w = T.Tuner("1p7b").pick("what is the moon made of?", False, 900)
        _k, small, _w = T.Tuner("135M").pick("what is the moon made of?", False, 900)
        self.assertLess(small["temp"], big["temp"])
        self.assertGreater(small["rep_pen"], big["rep_pen"])


class Loops(unittest.TestCase):
    def test_no_loop_in_plain_text(self):
        self.assertIsNone(T.find_loop(list(range(300))))
        self.assertIsNone(T.find_loop([5, 6] * 8))       # a 2-token pattern (table rules, "- -") a few times
        self.assertEqual(T.find_loop(list(range(10, 20)) + [5, 6] * 40), 14)   # ... 12+ times: a loop
        self.assertIsNone(T.find_loop(list(range(20)) + [7, 8, 9] * 5))    # a short span 5 times: not yet

    def test_long_span_three_times(self):
        span = list(range(100, 112))
        toks = list(range(30)) + span * 3
        self.assertEqual(T.find_loop(toks), 30 + 12)    # keep one copy
        toks = list(range(30)) + span * 4
        self.assertEqual(T.find_loop(toks), 30 + 12)    # still the first copy of the run

    def test_short_span_six_times(self):
        toks = list(range(40)) + [7, 8, 9] * 6
        self.assertEqual(T.find_loop(toks), 43)

    def test_span_of_eight_after_short_history(self):
        # 24 tokens = an 8-token span 3 times: the short-span rule (needs 42+) must not stop the search early
        self.assertEqual(T.find_loop(list(range(200, 208)) * 3), 8)


class LineLoops(unittest.TestCase):
    """autotune.LineLoop (2026-12-10): runs of near-copy lines that keep growing, or that go on and on"""
    NL = 10

    def feed_all(self, toks):
        ll = T.LineLoop(lambda t: t == self.NL)
        for n in range(1, len(toks) + 1):
            k = ll.feed(toks[:n])
            if k is not None:
                return n, k
        return None

    def test_growing_copies_are_a_loop(self):
        head = [1, 2, 3, 4, 5, 6, 7, self.NL]                       # a normal line
        lines = [[20, 21, 22, 23, 24, 25 + (i % 2)] + [30, 31] * (i // 2) + [40, self.NL] for i in range(12)]
        toks = head + [t for line in lines for t in line]
        n, k = self.feed_all(toks)
        self.assertEqual(k, len(head) + len(lines[0]))             # keeps the line the run copies, cuts the rest
        ends = [len(head) + sum(map(len, lines[:i + 1])) for i in range(12)]
        self.assertIn(n, ends)
        self.assertLess(ends.index(n), 11)                          # caught before the end

    def test_bounded_growth_is_not(self):
        # unrolled code: a0 / b0 / a1 / b1 / a2 / b2 / a3 / b3 grow a little and stop growing
        lines = [[50 + i, 60, 61, 62, 63, 64] + [70] * min(i // 2, 2) + [71, 72, self.NL] for i in range(8)]
        self.assertIsNone(self.feed_all([t for line in lines for t in line]))

    def test_table_rows_are_not(self):
        rows = [[80, 81, 100 + i, 82, 200 + i, 201 + i, 83, 84, self.NL] for i in range(20)]   # one cell differs
        self.assertIsNone(self.feed_all([t for r in rows for t in r]))

    def test_very_long_run_of_copies_is(self):
        rows = [[80, 81, 82, 83, 84, 85, 86, 87, 88, 300 + i, self.NL] for i in range(30)]
        n, k = self.feed_all([t for r in rows for t in r])
        self.assertEqual(k, len(rows[0]))
        self.assertEqual(n, 25 * len(rows[0]))                      # the 24th copy of the first row

    def test_short_lines_and_trimming(self):
        short = [[90 + i, 91, self.NL] for i in range(40)]           # under 6 tokens: never counted
        self.assertIsNone(self.feed_all([t for r in short for t in r]))
        ll = T.LineLoop(lambda t: t == self.NL)
        ll.feed([1, 2, 3, 4, 5, 6, 7, self.NL] * 3)
        self.assertIsNone(ll.feed([1, 2]))                          # the caller cut the reply: starts over


class Learning(unittest.TestCase):
    def test_loop_raises_penalty_then_decays(self):
        changed = []
        tu = T.Tuner("1p7b", {}, on_change=lambda: changed.append(1))
        _k, s, _w = tu.pick("what is the moon made of?", False, 900)
        for _ in range(5):
            tu.observe("chat", 120, "user", True, s)
        self.assertEqual(tu.state["chat"]["rep"], T.REP_MAX)
        _k, s2, why = tu.pick("what is the moon made of?", False, 900)
        self.assertAlmostEqual(s2["rep_pen"], round(s["rep_pen"] + T.REP_MAX, 2))
        self.assertIn("loops seen", why)
        tu.observe("chat", 80, "stop", False, s2)
        self.assertAlmostEqual(tu.state["chat"]["rep"], T.REP_MAX - T.REP_DECAY)
        self.assertTrue(changed)

    def test_length_grows_only_when_the_ceiling_cut(self):
        tu = T.Tuner("1p7b", {})
        _k, s, _w = tu.pick("what is the moon made of?", False, room=200)   # the room binds, not the ceiling
        tu.observe("chat", 200, "length", False, s)
        self.assertNotIn("chat", tu.state)
        _k, s, _w = tu.pick("what is the moon made of?", False, room=5000)
        tu.observe("chat", s["max_new"], "length", False, s)
        self.assertEqual(tu.state["chat"]["len"], T.LEN_GROW)
        _k, s2, _w = tu.pick("what is the moon made of?", False, room=5000)
        self.assertEqual(s2["max_new"], int(T.BASE["chat"]["max_new"] * T.LEN_GROW))
        for _ in range(200):                             # short replies: back toward the base ceiling
            tu.observe("chat", 20, "stop", False, s2)
        self.assertNotIn("chat", tu.state)


class Prefs(unittest.TestCase):
    def test_defaults_bad_values_roundtrip(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "sub", "ui.json")
        self.assertEqual(T.load_prefs(p)["gen_mode"], "auto")
        os.makedirs(os.path.dirname(p))
        open(p, "w").write('{"gen_mode": "x", "theme": "dark", "dark_from": "25:00", "manual": {"temp": 0.3, '
                           '"bogus": 1}, "autotune": {"1p7b": {"chat": {"rep": 0.05}}}}')
        q = T.load_prefs(p)
        self.assertEqual((q["gen_mode"], q["theme"], q["dark_from"]), ("auto", "dark", "19:00"))
        self.assertEqual(q["manual"]["temp"], 0.3)
        self.assertNotIn("bogus", q["manual"])
        q["gen_mode"] = "manual"
        T.save_prefs(q, p)
        self.assertEqual(T.load_prefs(p), q)
        open(p, "w").write("not json")
        self.assertEqual(T.load_prefs(p)["theme"], "auto")

    def test_time_of_day(self):
        def at(h, m=0):
            return time.mktime((2026, 12, 2, h, m, 0, 0, 0, -1))
        p = dict(T.DEFAULT_PREFS)
        self.assertTrue(T.is_dark(p, at(23)))
        self.assertTrue(T.is_dark(p, at(3)))
        self.assertTrue(T.is_dark(p, at(19)))
        self.assertFalse(T.is_dark(p, at(7)))
        self.assertFalse(T.is_dark(p, at(12)))
        p.update(dark_from="06:00", light_from="18:30")  # a schedule that doesn't wrap past midnight
        self.assertTrue(T.is_dark(p, at(12)))
        self.assertFalse(T.is_dark(p, at(18, 30)))
        p.update(theme="light")
        self.assertFalse(T.is_dark(p, at(23)))
        p.update(theme="dark")
        self.assertTrue(T.is_dark(p, at(12)))


class FakeBE:
    """streams a fixed reply through on_event; STOP ends it two tokens later with reason "user" """

    def __init__(self):
        self.slots, self.kv_files, self.held = [1024, 640], False, {}
        self.reply, self.kw, self.stops = [], [], 0

    def ctx(self, slot):
        return self.slots[min(slot, 1)]

    def holds(self, slot, prefix):
        return False

    def stop(self):
        self.stops += 1

    def gen(self, slot, ids, max_new, on_event=None, **kw):
        self.kw.append(dict(kw, max_new=max_new))
        toks, after = [], None
        for t in self.reply[:max_new]:
            toks.append(t)
            if on_event:
                on_event("TOK", t)
            if self.stops and after is None:
                after = 2
            elif after is not None:
                after -= 1
                if after == 0:
                    return toks, {"end": ("END", "user", len(toks), 1.0, 1.0)}
        return toks, {"end": ("END", "stop", len(toks), 1.0, 1.0)}


def make(sources):
    be = FakeBE()
    ag = A.Agent(be, TOK, settings=dict(A.load_settings(), packs="off", web="off"), store=False, planner="rules")
    ag.release_models = lambda: None
    src = [dict(kind="file", title="~/notes/a.md:1", ref="/tmp/a.md", line=1, text="JB_HEAD8 keeps an 8-bit head.")]
    ag.run_tools = lambda calls, q, emit: ([dict(x) for x in src] if sources else [], [])
    ag._searcher = lambda: None
    ag._unseen_names = lambda q: []
    return ag, be


class AgentAuto(unittest.TestCase):
    def test_manual_passes_through(self):
        ag, be = make(True)
        be.reply = ag.enc("It keeps an 8-bit copy.") + [A.IM_END]
        ag.turn("what does JB_HEAD8 do?", gen_args=dict(temp=0.9, rep_pen=1.3, max_new=50))
        self.assertEqual((be.kw[-1]["temp"], be.kw[-1]["rep_pen"], be.kw[-1]["max_new"]), (0.9, 1.3, 50))

    def test_auto_grounded_picks(self):
        ag, be = make(True)
        ag.tuner = T.Tuner("1p7b", {})
        ev = []
        be.reply = ag.enc("It keeps an 8-bit copy.") + [A.IM_END]
        ag.turn("what does JB_HEAD8 do?", lambda *a: ev.append(a))
        kw = be.kw[-1]
        self.assertEqual((kw["temp"], kw["rep_pen"]), (T.BASE["grounded"]["temp"], 1.0))
        self.assertIn("seed", kw)
        self.assertEqual([e[1] for e in ev if e[0] == "autotune"], ["grounded"])
        self.assertEqual(ag.turns[-1]["auto"], "grounded")

    def test_loop_is_cut_and_learned(self):
        ag, be = make(False)
        ag.tuner = T.Tuner("1p7b", {})
        head = ag.enc("The capital of France is Paris.")
        span = ag.enc(" Paris is the capital of France and its largest city.")
        be.reply = head + span * 8 + [A.IM_END]
        ev = []
        out = ag.turn("what is the capital of France?", lambda *a: ev.append(a))
        self.assertEqual(be.stops, 1)
        self.assertEqual(ag.turns[-1]["reply_ids"], head + span)       # one copy kept
        self.assertEqual(out.count("largest city"), 1)
        end = [e for e in ev if e[0] == "end"][0]
        self.assertTrue(end[1].get("loop_cut"))
        self.assertEqual(ag.tuner.state["chat"]["rep"], T.REP_STEP)
        streamed = [e[1] for e in ev if e[0] == "token"][-1]
        self.assertEqual(streamed.count("largest city"), 1)            # the window never shows the repeats

    def test_growing_line_loop_is_cut(self):
        # 2026-12-10: the 1.7B's "small neural net in C++" reply (2048 mode, NPU) ran 400+ tokens of growing
        # #include lines until Jordan pressed Stop; find_loop saw no exact repeat
        ag, be = make(False)
        ag.tuner = T.Tuner("1p7b", {})
        head = "Here's a small neural network in C++.\n\n```cpp\n#include <iostream>\n#include <vector>\n"
        loop = "".join("#include <tensorflow/core/platform/logging_tensorflow_%s_shared%s.inc>\n"
                       % ("cpu" if i % 2 == 0 else "gpu", "_exclusive" * (i // 2)) for i in range(16))
        be.reply = ag.enc(head + loop) + [A.IM_END]
        ev = []
        out = ag.turn("Write a small neural net C/C++ program", lambda *a: ev.append(a))
        self.assertEqual(ag.turns[-1]["auto"], "code")
        self.assertEqual(be.stops, 1)
        self.assertIn("logging_tensorflow_cpu_shared.inc>", out)    # the line the run copies is kept
        self.assertNotIn("_exclusive_exclusive", out)
        self.assertTrue([e for e in ev if e[0] == "end"][0][1].get("loop_cut"))
        self.assertEqual(ag.tuner.state["code"]["rep"], T.REP_STEP)

    def test_unrolled_code_and_tables_are_not_cut(self):
        ag, be = make(False)
        ag.tuner = T.Tuner("1p7b", {})
        code = "".join("    %s%d = vfmaq_f32(%s%d, q%s, kv_ld4(kb, k0 + %si%s, f16));\n"
                       % ("ab"[i % 2], i // 2, "ab"[i % 2], i // 2, "ab"[i % 2], ("%d * hd + " % (i // 2)) if i > 1 else "",
                          " + 4" if i % 2 else "") for i in range(8))
        table = "| Step | Input | Output |\n|---|---|---|\n" + "".join(
            "| %d | x = %d, y = %d | %d |\n" % (i, i, i * 3, i * 4) for i in range(12))
        be.reply = ag.enc("```c\n" + code + "```\n\n" + table) + [A.IM_END]
        ag.turn("Write the C code for the inner loop", lambda *a: None)
        self.assertEqual(be.stops, 0)
        self.assertNotIn("code", ag.tuner.state)


if __name__ == "__main__":
    unittest.main()
