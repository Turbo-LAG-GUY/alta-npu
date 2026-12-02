#!/usr/bin/env python3
"""test_cag.py (2026-11-29): the cache-augmented answers and exact prefix reuse, against a fake engine that records
every request (no model, no NPU, no search servers). Run: python3 -m unittest chat/test_cag.py"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import cag  # noqa: E402

TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")


class FakeBE:
    """jb_prefill --serve as JbBackend sees it: slots, held prefixes, SAVE / LOAD into a folder"""

    def __init__(self, kvdir, answer_words=40):
        self.slots, self.kv_files, self.held, self.dir = [1024, 640], True, {}, kvdir
        self.calls, self.loads, self.saves = [], [], []
        self.answer = None
        self.words = answer_words

    def ctx(self, slot):
        return self.slots[min(slot, 1)]

    def holds(self, slot, prefix):
        h = self.held.get(slot)
        return h is not None and h[:len(prefix)] == list(prefix)

    def load(self, slot, name, prefix):
        self.loads.append((slot, name))
        self.held[slot] = list(prefix)
        return len(prefix), 5.0

    def save(self, slot, n, name):
        self.saves.append((slot, n, name))
        open(os.path.join(self.dir, name), "wb").write(b"x" * 16)
        return n, 16, 1.0

    def gen(self, slot, ids, max_new, **kw):
        self.calls.append((slot, list(ids)))
        toks = self.answer(slot, ids) if self.answer else []
        self.held[slot] = list(ids) + toks
        return toks, {"end": ("END", "stop", len(toks), 1.0, 1.0)}


def make(packs_on=True, answer_words=40):
    d = tempfile.mkdtemp()
    be = FakeBE(d, answer_words)
    ag = A.Agent(be, TOK, settings=dict(A.load_settings(), packs="on" if packs_on else "off", web="off"),
                 store=False, planner="rules")
    ag.cache.dir = d
    filler = " ".join("word%d" % i for i in range(answer_words))
    be.answer = lambda slot, ids: ag.enc("The answer is here. " + filler) + [A.IM_END]
    ag.release_models = lambda: None
    P = ag._packs()
    P.load()
    board, chat = P.get("board"), P.get("alta-chat")

    def scores(q):                                    # no embedder: keyword scores
        ql = q.lower()
        b = 0.8 if ("board" in ql or "cpu" in ql) else 0.3
        c = 0.8 if "chat" in ql else 0.3
        return sorted([(b, board), (c, chat)], key=lambda x: -x[0])
    P.scores = scores
    src = [dict(kind="file", title="~/notes/a.md:1", ref="/tmp/a.md", line=1, text="Fact one about the topic. " * 20)]
    ag.run_tools = lambda calls, q, emit: ([dict(x) for x in src], [])
    ag._searcher = lambda: None
    ag._unseen_names = lambda q: []
    return ag, be


def chat_ids(be):
    return [ids for slot, ids in be.calls if slot == 0]


class CAG(unittest.TestCase):
    def test_pack_prefix_saved_held_loaded(self):
        ag, be = make()
        prefix = ag._msg("system", ag._packs().get("board").system(ag.system))
        ag.turn("What CPU cores does the board have?", gen_args=dict(temp=0))
        self.assertEqual(chat_ids(be)[-1][:len(prefix)], prefix)
        self.assertEqual(len(be.saves), 1)                         # first use: computed + saved
        self.assertEqual(be.saves[0][1], len(prefix))
        ag.turn("Which board GPU?", gen_args=dict(temp=0))         # the same pack, slot still holds it
        self.assertEqual(be.loads, [])
        self.assertIn((0, "held", None), ag.cache_log)
        ag.turn("Tell me about compaction research", gen_args=dict(temp=0))   # no pack: RAG, slot 0 overwritten
        self.assertFalse(be.holds(0, prefix))
        ag.turn("What CPU is on the board again?", gen_args=dict(temp=0))
        self.assertEqual(len(be.loads), 1)                         # swapped back in from the file
        self.assertEqual(chat_ids(be)[-1][:len(prefix)], prefix)
        self.assertEqual(len(be.saves), 1)

    def test_pack_not_rendered_twice_and_shown_as_source(self):
        ag, be = make()
        got = []
        ag.turn("What CPU cores does the board have?", lambda k, *a: got.append((k, a)), dict(temp=0))
        text = ag.dec(chat_ids(be)[-1])
        self.assertEqual(text.count("Notes on the Alta board"), 1)
        self.assertNotIn("Use these notes", text)
        src = [a[0] for k, a in got if k == "sources"][0]
        self.assertEqual(src[0]["kind"], "pack")

    def test_packs_off(self):
        ag, be = make(packs_on=False)
        ag.turn("What CPU cores does the board have?", gen_args=dict(temp=0))
        self.assertNotIn("Notes on", ag.dec(chat_ids(be)[-1]))
        self.assertEqual(be.saves, [])

    def test_followup_reuses_whole_last_exchange(self):
        ag, be = make(packs_on=False)
        ag.turn("Tell me about the research notes", gen_args=dict(temp=0))
        first = chat_ids(be)[-1]
        reply = ag.turns[-1]["reply_ids"]
        ag.turn("Why does that matter?", gen_args=dict(temp=0))
        second = chat_ids(be)[-1]
        held = first + [x for x in reply if x != A.IM_END]
        self.assertEqual(second[:len(held)], held)                 # the engine reuses the whole earlier exchange
        self.assertNotIn("Fact one", ag.dec(second[len(held):]))   # the same sources are not sent twice
        self.assertTrue(ag.turns[-1].get("above"))

    def test_followup_dedupe_undone_when_last_turn_out_of_view(self):
        ag, be = make(packs_on=False, answer_words=400)            # a huge reply: the last turn can't stay in view
        ag.turn("Tell me about the research notes", gen_args=dict(temp=0))
        ag.turn("Why does that matter?", gen_args=dict(temp=0))
        last = ag.dec(chat_ids(be)[-1])
        self.assertIn("Fact one", last)                            # sources back in: they were not in view
        self.assertIn("(This follows my earlier question: Tell me about the research notes)\nWhy does that matter?",
                      last)                                        # and "that" is named

    def test_compaction_keeps_pack_prefix_and_budget(self):
        ag, be = make(answer_words=90)
        prefix = ag._msg("system", ag._packs().get("board").system(ag.system))
        qs = ["What CPU cores does the board have?", "And what about them?", "Which board GPU?",
              "Tell me more about it", "What board OS?", "Why is that?", "Board RAM?", "How come?",
              "Board kernel?", "Then what?", "Board NPU clock?", "More on that?"]
        for q in qs:
            ag.turn(q, gen_args=dict(temp=0))
        reply_room = min(ag.max_new, max(160, 1024 // 4))
        for ids in chat_ids(be):
            self.assertEqual(ids[:len(prefix)], prefix)            # every prompt starts with the pack's prefix
            self.assertLessEqual(len(ids), 1024 - reply_room + 8)
        self.assertTrue(ag.last_compaction.compacted)
        self.assertEqual(len(be.saves), 1)                         # one prefix, saved once
        self.assertGreater(len(ag.memory.archive.windows), 0)      # older pack turns archived, recallable

    def test_planner_prefix_cached_across_engine_restart(self):
        ag, be = make(packs_on=False)
        ag.planner = "model"
        ag.be.answer = lambda slot, ids: (ag.enc("<tool_call>[]</tool_call>") if slot == 1 else ag.enc("ok")) + [
            A.IM_END]
        ag.turn("Tell me about the research notes", gen_args=dict(temp=0))
        self.assertEqual([s for s in be.saves if s[0] == 1][0][1], len(ag.planner_prefix))
        be.held = {}                                               # a new engine: nothing cached
        ag.turn("Something else entirely about notes", gen_args=dict(temp=0))
        self.assertIn(1, [s for s, _ in be.loads])

    def test_cache_name_and_trim(self):
        d = tempfile.mkdtemp()
        pc = cag.PrefixCache(FakeBE(d), "SmolLM2-1.7B-Instruct", d, cap_bytes=40)
        n1, n2 = pc.name([1, 2, 3]), pc.name([1, 2, 4])
        self.assertNotEqual(n1, n2)
        self.assertRegex(n1, r"^[A-Za-z0-9]+-[0-9a-f]{20}\.kv$")
        for i, n in enumerate((n1, n2, pc.name([9]))):
            open(os.path.join(d, n), "wb").write(b"y" * 20)
            os.utime(os.path.join(d, n), (1000 + i, 1000 + i))
        pc.trim()
        self.assertEqual(sorted(os.listdir(d)), sorted([n2, pc.name([9])]))   # the oldest went

    def test_short_prefix_not_cached(self):
        d = tempfile.mkdtemp()
        pc = cag.PrefixCache(FakeBE(d), "m", d)
        self.assertEqual(pc.prepare(0, list(range(10))), (None, None))


class Coverage(unittest.TestCase):
    """Pack.missing (2026-12-02): a pack that matched by topic but never mentions what is asked gives way to search"""

    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        md = os.path.join(d, "notes.md")
        open(md, "w").write("# Board\n- Amlogic A311D: 4x Cortex-A73 at 2.2 GHz, Mali-G52 GPU, 4 GB LPDDR4.\n"
                            "- The board freezes at the first NPU job; the fix keeps it powered.\n")
        spec = dict(id="t", title="the test board", desc="", parts=[(md, "# Board", 1.0)], also="cpu ram")
        cls.p = cag.Pack(spec, lambda t: len(t.split()), 200)

    def test_names_must_appear(self):
        self.assertEqual(self.p.missing("What does GOMP_SPINCOUNT do on the board?"), ["GOMP_SPINCOUNT"])
        self.assertEqual(self.p.missing("What GPU does the A311D have?"), [])
        self.assertEqual(self.p.missing("Is the Mali-G52 fast?"), [])
        self.assertEqual(self.p.missing("How much RAM? Which CPU?"), [])          # the pack's "also" words

    def test_content_words_by_stem(self):
        self.assertEqual(self.p.missing("Why was it freezing?"), [])              # freezes / freezing: "freez"
        self.assertEqual(self.p.missing("Why does the board keep freezing?"), [])
        self.assertEqual(self.p.missing("How was the freeze fixed?"), [])
        self.assertEqual(self.p.missing("How big is the on-chip SRAM?"), ["on-chip", "SRAM"])
        self.assertEqual(self.p.missing("What upscaler runs on the board?"), ["upscaler"])

    def test_follow_ups_check_names_only(self):
        self.assertEqual(self.p.missing("Why does that save memory?", names_only=True), [])
        self.assertEqual(self.p.missing("And GOMP_SPINCOUNT?", names_only=True), ["GOMP_SPINCOUNT"])

    def test_agent_searches_instead(self):
        ag, be = make()
        got = []
        ag.turn("What does GOMP_SPINCOUNT do on the board?", lambda k, *a: got.append((k, a)), dict(temp=0))
        self.assertNotIn("pack", ag.turns[-1])                                    # the board pack matched (0.8)
        self.assertTrue(ag.turns[-1]["sources"])                                  # ... and the tools ran instead
        self.assertTrue(any(k == "tool_done" and a[0] == "notes" and "GOMP_SPINCOUNT" in a[2] for k, a in got))
        ag.turn("What CPU cores does the board have?", gen_args=dict(temp=0))
        self.assertEqual(ag.turns[-1].get("pack"), "board")                        # covered: the pack as before


if __name__ == "__main__":
    unittest.main()
